#include "RTSPClientSrc.h"
#include "FrameMetadataFactory.h"
#include "FrameMetadata.h"
#include "H264Metadata.h"

using namespace std;


#include <iostream>
#include <string>

#include <thread>
#include <mutex>
#include <chrono>
#include <algorithm>
#include <future>
#include <memory>
#include <boost/asio.hpp>
#include "H264Utils.h"
#include "APErrorObject.h"

extern "C"
{
#include <libavutil/mathematics.h>
#include <libavutil/imgutils.h>
#include <libswscale/swscale.h>
#include <libavutil/pixdesc.h>
#include <libavdevice/avdevice.h>
}

FrameMetadata::FrameType getFrameType_fromFFMPEG(AVMediaType avMediaType, AVCodecID avCodecID)
{
    if (avMediaType == AVMEDIA_TYPE_VIDEO)
    {
        switch (avCodecID)
        {
        case AV_CODEC_ID_H264:
            return FrameMetadata::H264_DATA;
        case AV_CODEC_ID_HEVC:
            return FrameMetadata::HEVC_DATA;
        case AV_CODEC_ID_MJPEG:
            return FrameMetadata::ENCODED_IMAGE;
        case AV_CODEC_ID_BMP:
            return FrameMetadata::BMP_IMAGE;
        default:
            return  FrameMetadata::GENERAL;
        }
    }
    return  FrameMetadata::GENERAL; //for everything else we may not have a match
}


namespace
{
    using steady_clock = std::chrono::steady_clock;
    using std::chrono::milliseconds;

    const int RTSP_CONNECTION_LOST = 2001; // APErrorObject code
    const milliseconds CLOSE_TIMEOUT(1000); // for the TEARDOWN request
    const milliseconds FIRST_RETRY_DELAY(500); // doubles up to maxRetryDelayMs
    const milliseconds DISCONNECTED_YIELD(10);
}

// Everything here runs on one thread at a time: the caller of init(), then the module thread.
// Only stopRequested is set by other threads.
class RTSPClientSrc::Detail
{
public:
    Detail(RTSPClientSrc* m, const RTSPClientSrcProps& props, const std::atomic<bool>& stopRequested) :
        path(props.rtspURL), bConnected(false), bUseTCP(props.useTCP), myModule(m), stopRequested(stopRequested),
        silenceTimeout(props.silenceTimeoutMs), connectTimeout(props.connectTimeoutMs), maxRetryDelay(props.maxRetryDelayMs)
    {
        avformat_network_init();
        av_register_all();
    }
    ~Detail() { disconnect(); }

    void disconnect()
    {
        if (nullptr != pFormatCtx)
        {
            // The close sends TEARDOWN. It needs its own time limit, and must go out during a stop too.
            closing = true;
            deadline = steady_clock::now() + CLOSE_TIMEOUT;
            avformat_close_input(&pFormatCtx);
            closing = false;
        }
        bConnected = false;
        videoStream = -1;
        streamsMap.clear();
        initDone = false;
        frameCount = 0;
        currentCameraFps = 0;
    }

    // Makes one connection attempt, which takes no longer than connectTimeout. A failed attempt leaves nothing open.
    bool connect()
    {
        deadline = steady_clock::now() + connectTimeout;
        if (!openStreams())
        {
            disconnect();
            return false;
        }
        pinsServed = streamsMap.size();
        bConnected = true;
        return true;
    }

    bool produce()
    {
        if (stopRequested)
        {
            return true; // the queued EoP ends the module
        }
        if (bConnected)
        {
            return readBuffer();
        }
        if (steady_clock::now() < nextAttempt)
        {
            // The module's pacer does not sleep while it is behind, so without this the wait would use a full core.
            std::this_thread::sleep_for(DISCONNECTED_YIELD);
            return true;
        }
        if (connect())
        {
            LOG_INFO << "RTSP connection restored";
        }
        else
        {
            nextAttempt = steady_clock::now() + retryDelay;
            retryDelay = std::min(retryDelay * 2, maxRetryDelay);
        }
        return true;
    }

    int frameCount = 0;
    int currentCameraFps = 0;
private:
    // FFmpeg polls this during blocking network calls; nonzero aborts the call.
    static int interruptCallback(void* detail)
    {
        return static_cast<Detail*>(detail)->interrupted() ? 1 : 0;
    }

    bool interrupted() const
    {
        return (stopRequested && !closing) || steady_clock::now() >= deadline;
    }

    void connectionLost(const std::string& reason)
    {
        LOG_ERROR << "RTSP connection lost: " << reason;
        // connect() is the only way back to bConnected, so this runs once per outage
        myModule->executeErrorCallback(APErrorObject(RTSP_CONNECTION_LOST, "RTSP connection lost: " + reason));
        disconnect();
        retryDelay = std::min(FIRST_RETRY_DELAY, maxRetryDelay);
        nextAttempt = steady_clock::now();
    }

    // FFmpeg cannot interrupt a host name lookup, and one can block for long when the DNS server is
    // unreachable. So look the name up on another thread first, and open the URL only once that works.
    bool hostResolves()
    {
        char host[1024] = {0};
        av_url_split(NULL, 0, NULL, 0, host, sizeof(host), NULL, NULL, 0, path.c_str());
        boost::system::error_code notAnAddress;
        boost::asio::ip::make_address(host, notAnAddress);
        if (host[0] == 0 || !notAnAddress)
        {
            return true;
        }

        if (!lookup.valid()) // else an earlier attempt gave up on a lookup that is still running
        {
            auto result = std::make_shared<std::promise<bool>>();
            lookup = result->get_future();
            std::thread([result, name = std::string(host)] {
                bool found = false;
                try
                {
                    boost::asio::io_context io;
                    boost::asio::ip::tcp::resolver(io).resolve(name, "");
                    found = true;
                }
                catch (const std::exception&)
                {
                    // no logging here: this thread may outlive the logger when the process exits
                }
                result->set_value(found);
            }).detach();
        }
        while (lookup.wait_for(milliseconds(20)) != std::future_status::ready)
        {
            if (interrupted())
            {
                return false;
            }
        }
        return lookup.get();
    }

    bool openStreams()
    {
        if (!hostResolves())
        {
            LOG_ERROR << "can't resolve the host of the URL." << path << std::endl;
            return false;
        }

        pFormatCtx = avformat_alloc_context();
        pFormatCtx->interrupt_callback = {interruptCallback, this};
        // Leave part of the time limit unused by the probe, so a camera with a low frame rate still connects.
        pFormatCtx->max_analyze_duration = std::min<int64_t>(5 * AV_TIME_BASE,
            std::chrono::duration_cast<std::chrono::microseconds>(connectTimeout).count() * 3 / 4);

        AVDictionary* avdic = NULL;

        av_dict_set(&avdic, "rtsp_transport", (bUseTCP)?"tcp":"udp", 0);
        av_dict_set(&avdic, "max_delay", "100", 0);

        auto openResult = avformat_open_input(&pFormatCtx, path.c_str(), NULL, &avdic);
        av_dict_free(&avdic); // only used by open; holds the options it did not consume
        if (openResult != 0)
        {
            LOG_ERROR << "can't open the URL." << path <<std::endl;
            return false;
        }

        // an interrupted probe can still report success, with incomplete stream information
        if (avformat_find_stream_info(pFormatCtx, NULL) < 0 || interrupted())
        {
            LOG_ERROR << "can't find stream infomation" << std::endl;
            return false;
        }

        //this loop should check that each output pin is satisfied
        for (unsigned int i = 0; i < pFormatCtx->nb_streams; i++)
        {
            auto pCodecCtx = pFormatCtx->streams[i]->codec;
            LOG_INFO << av_get_media_type_string (pCodecCtx->codec_type)<<" Codec: " << avcodec_get_name(pCodecCtx->codec_id);
            auto fType=getFrameType_fromFFMPEG(pCodecCtx->codec_type,pCodecCtx->codec_id);
            string outPin=myModule->getOutputPinIdByType(fType);
            if (!outPin.empty())
            {
                streamsMap[i] = outPin;
                if (pCodecCtx->codec_type == AVMEDIA_TYPE_VIDEO)
                {
                    videoStream = i;
                    auto meta= FrameMetadataFactory::downcast<H264Metadata>(myModule->getOutputMetadata(outPin));
                    H264Metadata tmp(pCodecCtx->width, pCodecCtx->height, pCodecCtx->gop_size, pCodecCtx->max_b_frames);
                    // After a reconnect other modules may be reading this, so write only what changed,
                    // and keep the known size if the probe did not find one.
                    bool changed = meta->getWidth() != tmp.getWidth() || meta->getHeight() != tmp.getHeight();
                    if (!meta->isSet() || (changed && tmp.getWidth() > 0))
                    {
                        meta->setData(tmp);
                    }
                }
            }
        }

        //by this time all the output pins should be satisfied if not we have a problem
        if (streamsMap.size() < myModule->getNumberOfOutputPins())
        {
            LOG_ERROR << "some output pins can not be satsified" << std::endl;
        }
        // a camera that is still starting may not offer all its streams yet; try again later
        return streamsMap.size() >= pinsServed;
    }

    frame_sp prependSpsPpsToFrame(std::string id)
    {
        auto codec = pFormatCtx->streams[packet.stream_index]->codec;
        auto spsPpsData = codec->extradata;
        auto spsPpsSize = codec->extradata_size;
        size_t totalFrameSize = packet.size + spsPpsSize;

        auto frm = myModule->makeFrame(totalFrameSize, id);
        uint8_t* frameData = static_cast<uint8_t*>(frm->data());
        memcpy(frameData, spsPpsData, spsPpsSize);
        frameData += spsPpsSize;
        memcpy(frameData, packet.data, packet.size);
        return frm;
    }

    bool readBuffer()
    {
        if(!initDone)
        {
            std::chrono::time_point<std::chrono::system_clock> t = std::chrono::system_clock::now();
            beginTs = std::chrono::duration_cast<std::chrono::milliseconds>(t.time_since_epoch());
            initDone = true;
        }
        frame_container outFrames;
        bool got_something = false;
        deadline = steady_clock::now() + silenceTimeout;
        while(!got_something)
        {
            auto readResult = av_read_frame(pFormatCtx, &packet);
            if (interrupted() || (readResult < 0 && readResult != AVERROR(EAGAIN) && readResult != AVERROR(ETIMEDOUT)))
            {
                if (readResult >= 0)
                {
                    av_packet_unref(&packet);
                }
                if (!stopRequested)
                {
                    connectionLost(steady_clock::now() >= deadline ? "no data from the camera" : "read failed");
                }
                return true;
            }
            if (readResult >= 0)
            {
                if (videoStream >= 0) //source has video
                {
                    if (packet.stream_index == videoStream) //got video
                    {
                        got_something = true;
                    }
                }
                else
                {
                    got_something = true; //does not need video and got something
                }
                auto it = streamsMap.find(packet.stream_index);
                if (it != streamsMap.end()) { // so we have an interest in sending this
                    frame_sp frm;
                    auto naluType = H264Utils::getNALUType((const char*)packet.data);
                    if (naluType == H264Utils::H264_NAL_TYPE_SEI)
                    {
                        size_t offset = 0;
                        packet.data += 4;
                        packet.size -= 4;
                        H264Utils::getNALUnit((const char*)packet.data, packet.size, offset);
                        packet.data += offset - 4;
                        packet.size -= offset - 4;
                        frm = prependSpsPpsToFrame(it->second);
                    }
                    else if (naluType == H264Utils::H264_NAL_TYPE_IDR_SLICE)
                    {
                        frm = prependSpsPpsToFrame(it->second);
                    }
                    else
                    {
                        frm = myModule->makeFrame(packet.size, it->second);
                        memcpy(frm->data(), packet.data, packet.size);
                    }

                    std::chrono::time_point<std::chrono::system_clock> t = std::chrono::system_clock::now();
                	auto dur = std::chrono::duration_cast<std::chrono::milliseconds>(t.time_since_epoch());
                    frm->timestamp = dur.count();
                    if (!outFrames.insert(make_pair(it->second, frm)).second)
                    {
                        LOG_WARNING << "oops! there is already another packet for pin " << it->second;
                    }
                    auto diff = dur - beginTs;
                    if(diff.count() > 1000)
                    {
                        currentCameraFps = frameCount;
                        frameCount = 0;
                        beginTs = dur;
                    }
                    frameCount++;
                }
                av_packet_unref(&packet);
            }
        }

        if(outFrames.size()>0)
           myModule->send(outFrames);
        return true;
    }

    AVPacket packet = {};
    AVFormatContext* pFormatCtx = nullptr;
    std::string path;
    bool bConnected;
    int videoStream=-1;
    bool bUseTCP;
    std::map<unsigned int, std::string> streamsMap;
    size_t pinsServed = 0; // by the last connection
    RTSPClientSrc* myModule;
	std::chrono::milliseconds beginTs;
	bool initDone = false;

    const std::atomic<bool>& stopRequested;
    bool closing = false;
    steady_clock::time_point deadline; // of the current network call
    std::future<bool> lookup;
    const milliseconds silenceTimeout;
    const milliseconds connectTimeout;
    const milliseconds maxRetryDelay;
    milliseconds retryDelay{0};
    steady_clock::time_point nextAttempt;
};

RTSPClientSrc::RTSPClientSrc(RTSPClientSrcProps _props) : Module(SOURCE, "RTSPClientSrc", _props), mProps(_props)
{
    mDetail.reset(new Detail(this, mProps, mStopRequested));
}
RTSPClientSrc::~RTSPClientSrc() {
}
bool RTSPClientSrc::init() {
    mStopRequested = false;
    if (mDetail->connect())
    {
        return Module::init();
    }
    return false;
}
bool RTSPClientSrc::stop() {
    mStopRequested = true; // first, so a blocked produce() returns and sees the EoP frame
    return Module::stop();
}
bool RTSPClientSrc::term() {
    mDetail.reset();
    return true;
}
void RTSPClientSrc::setProps(RTSPClientSrcProps& props)
{
    mProps = props;
    //TBD need to also reset the whole connection
}
RTSPClientSrcProps RTSPClientSrc::getProps() {
    return mProps;
}

bool RTSPClientSrc::produce() { 
    return mDetail->produce();
}
bool RTSPClientSrc::validateOutputPins() { 
    //smallest check at least one output pin should be there
    return this->getNumberOfOutputPins() > 0;
}
void RTSPClientSrc::notifyPlay(bool play) {}
bool RTSPClientSrc::handleCommand(Command::CommandType type, frame_sp& frame) 
{
    if (type == Command::CommandType::Relay)
	{
        return Module::handleCommand(type, frame);
    }
    return true; 
}

int RTSPClientSrc::getCurrentFps()
{
    return mDetail->currentCameraFps;
}

bool RTSPClientSrc::handlePropsChange(frame_sp& frame) { return true; }
