#include <algorithm>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <thread>
#include <boost/asio.hpp>

extern "C"
{
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavformat/avio.h>
}

#include "RTSPPusher.h"
#include "H264FrameDemuxer.h"
#include "H264Utils.h"
#include "H264ParserUtils.h"
#include "Frame.h"

namespace
{
	using steady_clock = std::chrono::steady_clock;
	using std::chrono::milliseconds;

	const milliseconds CLOSE_TIMEOUT(1000);	   // for the TEARDOWN request
	const milliseconds FIRST_RETRY_DELAY(500); // doubles up to maxRetryDelayMs
}

// Everything here runs on the module thread. Stop reaches this module only as an EoP frame behind the
// queued frames, so every network call has a deadline, and frames are dropped at once while disconnected.
class RTSPPusher::Detail
{
	/* video output */
	AVFrame *frame;
	AVPicture src_picture, dst_picture;
	AVFormatContext *outContext;
	AVStream *video_st;
	AVCodec *video_codec;
	string mURL;
	string mTitle;
	int64_t totalDuration;
	AVRational in_time_base{0, 1};
	bool isTCP;
	uint32_t encoderTargetKbps;

	AVStream *add_stream(AVFormatContext *oc, AVCodec **codec, enum AVCodecID codec_id, int num, int den)
	{
		LOG_TRACE << "add_stream enter";
		AVStream *st = 0;

		/* find the encoder */
		*codec = avcodec_find_encoder(codec_id);
		if (!(*codec))
		{
			// av_log(NULL, AV_LOG_ERROR, "Could not find encoder for '%s'.\n", avcodec_get_name(codec_id));
			LOG_ERROR << "Could not find encoder for ^" << avcodec_get_name(codec_id) << "^"
					  << "\n";
		}
		else
		{
			st = avformat_new_stream(oc, *codec);
			if (!st)
			{
				// av_log(NULL, AV_LOG_ERROR, "Could not allocate stream.\n");
				LOG_ERROR << "Could not allocate stream."
						  << "\n";
			}
			else
			{
				st->id = oc->nb_streams - 1;
				st->time_base.den = /*st->pts.den = */ 90000;
				st->time_base.num = /*st->pts.num = */ 1;

				in_time_base.den = den;
				in_time_base.num = num;
				auto c = st->codecpar;
				c->codec_id = codec_id;
				c->codec_type = AVMEDIA_TYPE_VIDEO;
				c->bit_rate = static_cast<int64_t>(encoderTargetKbps*1024);
				c->width = (int)width;
				c->height = (int)height;
				c->format = AV_PIX_FMT_YUV420P;
			}
		}
		LOG_TRACE << "add_stream exit";
		return st;
	}

	int open_video_precoded()
	{
		AVCodecParameters *c = video_st->codecpar;

		// the context owns this copy and frees it with avformat_free_context
		const std::string sps_pps = sps + pps;
		c->extradata = (uint8_t *)av_mallocz(sps_pps.size() + AV_INPUT_BUFFER_PADDING_SIZE);
		if (!c->extradata)
		{
			return AVERROR(ENOMEM);
		}
		memcpy(c->extradata, sps_pps.data(), sps_pps.size());
		c->extradata_size = (int)sps_pps.size();
		lastDiff = pts_adder = lastPTS = 0;
		return 0;
	}

	bool init_stream_params()
	{
		LOG_TRACE << "init_stream_params";
		sps_pps_properties p;
		// skips the start code and the NAL unit header
		H264ParserUtils::parse_sps(sps.data() + 5, sps.size() - 5, &p);
		width = p.width;
		height = p.height;
		bitrate = 2000000;
		fps_den = 1;
		fps_num = 30;

		return true;
	}

	// FFmpeg polls this during blocking network calls; nonzero aborts the call.
	static int interruptCallback(void *detail)
	{
		return steady_clock::now() >= static_cast<Detail *>(detail)->deadline ? 1 : 0;
	}

	// FFmpeg cannot interrupt a host name lookup, and one can block for long when the DNS server is
	// unreachable. So look the name up on another thread first, and connect only once that works.
	bool hostResolves()
	{
		char host[1024] = {0};
		av_url_split(NULL, 0, NULL, 0, host, sizeof(host), NULL, NULL, 0, mURL.c_str());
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
				catch (const std::exception &)
				{
					// no logging here: this thread may outlive the logger when the process exits
				}
				result->set_value(found);
			}).detach();
		}
		return lookup.wait_until(deadline) == std::future_status::ready && lookup.get();
	}

	// Keeps a copy of the SPS and PPS in front of the first slice. Returns true if that slice is an IDR.
	bool scanNALUnits(const const_buffer &data)
	{
		const std::string startCode("\0\0\0\1", 4);
		const char *p = static_cast<const char *>(data.data());
		size_t left = data.size();
		size_t offset = 0;
		while (H264Utils::getNALUnit(p, left, offset))
		{
			p += offset;
			left -= offset;
			const int type = *p & 0x1F;
			if (type >= H264Utils::H264_NAL_TYPE_NON_IDR_SLICE && type <= H264Utils::H264_NAL_TYPE_IDR_SLICE)
			{
				return type == H264Utils::H264_NAL_TYPE_IDR_SLICE;
			}
			if (type != H264Utils::H264_NAL_TYPE_SEQ_PARAM && type != H264Utils::H264_NAL_TYPE_PIC_PARAM)
			{
				continue;
			}

			size_t size = H264Utils::getNALUnit(p, left, offset) ? offset - 3 : left;
			while (size > 1 && p[size - 1] == 0) // zeros here belong to the next start code
			{
				size--;
			}
			const std::string nalu = startCode + std::string(p, size);
			if (type == H264Utils::H264_NAL_TYPE_SEQ_PARAM)
			{
				sps = nalu;
				pps.clear();
			}
			else if (pps.find(nalu) == std::string::npos)
			{
				pps += nalu;
			}
		}
		return false;
	}

	void connectionLost()
	{
		LOG_ERROR << "RTSP output connection lost for ^" << mURL << "^";
		if (steady_clock::now() - connectedAt > maxRetryDelay)
		{
			retryDelay = std::min(FIRST_RETRY_DELAY, maxRetryDelay);
		}
		// else the server keeps dropping new sessions, so go on backing off
		connectionFailed(WRITE_FAILED);
	}

	void connectionFailed(EventType status)
	{
		close(milliseconds(0)); // the connection is unusable, so do not wait for it
		connectionStatus = status;
		nextAttempt = steady_clock::now() + retryDelay;
		retryDelay = std::min(retryDelay * 2, maxRetryDelay);
	}

public:
	// Also refreshes the kept SPS and PPS. Must see every frame, see below.
	bool isKeyFrame(const frame_sp &frame)
	{
		if (sps.empty())
		{
			// The demuxer cuts SPS and PPS off the first frame that has them, and points into that
			// frame's memory. That is the current frame, so the pointers are still good now.
			scanNALUnits(demuxer->getSPS_PPS());
		}
		return scanNALUnits(const_buffer(frame->data(), frame->size()));
	}

	// Makes one connection attempt if one is due, and sends the key frame. Both together take no longer
	// than connectWriteTimeout. Every attempt starts with a new context.
	void tryConnect(const frame_sp &keyFrame)
	{
		if (sps.empty() || pps.empty() || steady_clock::now() < nextAttempt)
		{
			return;
		}
		deadline = steady_clock::now() + connectWriteTimeout;
		if (!hostResolves() || !init() || !write_header(1, 30))
		{
			LOG_ERROR << "Could not connect to ^" << mURL << "^, next attempt in " << retryDelay.count() << " ms or later";
			connectionFailed(CONNECTION_FAILED);
			return;
		}
		headerWritten = true;
		connectedAt = steady_clock::now();
		if (!write_precoded_video_frame(keyFrame, true))
		{
			connectionLost();
			return;
		}
		connectionStatus = CONNECTION_READY;
		LOG_INFO << "RTSP output connected to ^" << mURL << "^";
	}

	void sendFrame(const frame_sp &frame)
	{
		deadline = steady_clock::now() + connectWriteTimeout;
		if (!write_precoded_video_frame(frame, isKeyFrame(frame)))
		{
			connectionLost();
		}
	}

	// Ends the session, if there is one, and frees the context.
	void close(milliseconds timeout)
	{
		if (headerWritten)
		{
			deadline = steady_clock::now() + timeout;
			av_write_trailer(outContext); // sends TEARDOWN and closes the sockets
			headerWritten = false;
		}
		avformat_free_context(outContext); // also frees video_st and its extradata
		outContext = nullptr;
		video_st = nullptr;
	}

	// Forgets an earlier run, so that the first key frame connects at once.
	void reset()
	{
		connectionStatus = CONNECTION_FAILED;
		retryDelay = std::min(FIRST_RETRY_DELAY, maxRetryDelay);
		nextAttempt = steady_clock::time_point();
	}

	EventType connectionStatus;
	boost::shared_ptr<H264FrameDemuxer> demuxer;

private:
	bool write_precoded_video_frame(const frame_sp &f, bool isKeyFrame)
	{
		mutable_buffer &codedFrame = *(f.get());
		totalDuration += duration;

		pkt->stream_index = video_st->index;
		pkt->pts = totalDuration;
		pkt->dts = pkt->pts;

		pkt->data = (uint8_t *)codedFrame.data();
		pkt->size = (int)codedFrame.size();
		pkt->flags = isKeyFrame ? AV_PKT_FLAG_KEY : 0; // pkt is reused for every frame

		int ret = av_write_frame(outContext, pkt);
		if (ret >= 0 && interruptCallback(this))
		{
			// The RTSP muxer ignores errors of the socket, so an aborted write looks like a good one.
			ret = AVERROR(ETIMEDOUT);
		}

		bool bRC=true;
		if (ret < 0)
		{
			bRC=false;
			// av_log(NULL, AV_LOG_ERROR, "Error while writing video frame.ret = %d\n", ret);

			char avErrorBuf[500] = {'\0'};
			av_strerror(ret, avErrorBuf, 500);

			LOG_ERROR << "Error while writing video frame : " << ret << ":" << avErrorBuf << ":" << pkt->pts << "\n";
		}
		return bRC;
	}
	size_t width, height, bitrate, fps_den, fps_num;
	int64_t lastPTS, lastDiff, pts_adder, duration;
	AVPacket *pkt;

	std::string sps, pps; // each with a start code in front
	bool headerWritten = false;
	const milliseconds connectWriteTimeout;
	const milliseconds maxRetryDelay;
	milliseconds retryDelay{0};
	steady_clock::time_point deadline; // of the current network call
	steady_clock::time_point nextAttempt;
	steady_clock::time_point connectedAt;
	std::future<bool> lookup;

public:
	Detail(RTSPPusherProps props) : frame(nullptr), src_picture(), dst_picture(), outContext(nullptr), video_st(nullptr), video_codec(nullptr),
		mURL(props.URL), mTitle(props.title), totalDuration(0), isTCP(props.isTCP), encoderTargetKbps(props.encoderTargetKbps),
		connectionStatus(CONNECTION_FAILED), width(0), height(0), bitrate(0), fps_den(0), fps_num(0), lastPTS(0), lastDiff(0), pts_adder(0), duration(0),
		pkt(nullptr), connectWriteTimeout(props.connectWriteTimeoutMs), maxRetryDelay(props.maxRetryDelayMs)
	{
		reset();
		demuxer = boost::shared_ptr<H264FrameDemuxer>(new H264FrameDemuxer());
		pkt = av_packet_alloc();
	}
	~Detail()
	{
		close(CLOSE_TIMEOUT);
		av_packet_free(&pkt);
	}

private:
	bool init()
	{
		const char *url = mURL.c_str();

		int ret = 0;
		totalDuration = 0;

		av_log_set_level(AV_LOG_INFO);

		avformat_network_init();

		int rc = avformat_alloc_output_context2(&outContext, NULL, "rtsp", url);

		if (rc < 0)
		{
			// av_log(NULL, AV_LOG_FATAL, "Alloc failure in avformat %d\n", rc);
			LOG_FATAL << "Alloc failure in avformat : " << rc << "<>" << url;
			{
				char errBuf[AV_ERROR_MAX_STRING_SIZE];
				size_t errBufSize = AV_ERROR_MAX_STRING_SIZE;
				av_strerror(rc, errBuf, errBufSize);

				LOG_ERROR << errBuf;
			}
			return false;
		}

		if (!outContext)
		{
			// av_log(NULL, AV_LOG_FATAL, "Could not allocate an output context for '%s'.\n", url);
			LOG_FATAL << "Could not allocate an output context for : "
					  << "^" << url << "^"
					  << "\n";
			return false;
		}

		if (!outContext->oformat)
		{
			// av_log(NULL, AV_LOG_FATAL, "Could not create the output format for '%s'.\n", url);
			LOG_FATAL << "Could not create the output format for : "
					  << "^" << url << "^"
					  << "\n";
			return false;
		}
		outContext->interrupt_callback = {interruptCallback, this};
		return true;
	}

	bool write_header(int num, int den)
	{
		init_stream_params();
		int ret = 0;
		video_st = add_stream(outContext, &video_codec, AV_CODEC_ID_H264, num, den);

		/* Now that all the parameters are set, we can open the video codec and allocate the necessary encode buffers. */
		if (video_st)
		{
			LOG_INFO << "Video stream codec : ^" << avcodec_get_name(video_st->codecpar->codec_id) << "^"
					 << "\n";

			ret = open_video_precoded();
			if (ret < 0)
			{
				// av_log(NULL, AV_LOG_FATAL, "Open video stream failed.\n");
				LOG_FATAL << "Open video stream failed."
						  << "\n";
				return false;
			}
		}
		else
		{
			LOG_FATAL << "Add video stream for the codec : ^" << avcodec_get_name(AV_CODEC_ID_H264) << "^ "
					  << "failed"
					  << "\n";
			return false;
		}

		AVDictionary *options = NULL;

		av_dict_set(&outContext->metadata, "title", mTitle.c_str(), 0);
		av_dict_set(&options, "rtsp_transport", isTCP ? "tcp" : "udp", 0);

		av_dump_format(outContext, 0, mURL.c_str(), 1);

		AVFormatContext *ac[] = {outContext};
		char buf[1024];
		av_sdp_create(ac, 1, buf, 1024);

		ret = avformat_write_header(outContext, &options);
		av_dict_free(&options); // holds the options the muxer did not consume

		if (ret != 0)
		{
			// av_log(NULL, AV_LOG_ERROR, "Failed to connect to RTSP server for '%s'.\n", mURL.c_str());

			LOG_ERROR << "Failed to connect to RTSP server for ^" << mURL.c_str() << "^"
					  << "\n";
			return false;
		}

		duration = av_rescale_q_rnd(1, in_time_base, video_st->time_base, AVRounding(AV_ROUND_NEAR_INF | AV_ROUND_PASS_MINMAX));

		return true;
	}
};

RTSPPusher::RTSPPusher(RTSPPusherProps props) : Module(SINK, "RTSPPusher", props)
{
	mDetail.reset(new RTSPPusher::Detail(props));

	//handles the frame drops and initial parsing
	adaptQueue(mDetail->demuxer);
}

RTSPPusher::~RTSPPusher()
{
	mDetail.reset();
}

bool RTSPPusher::init()
{
	if (!Module::init())
	{
		return false;
	}

	mDetail->reset();
	return true;
}

bool RTSPPusher::term()
{
	mDetail->close(CLOSE_TIMEOUT);
	return Module::term();
}

bool RTSPPusher::validateInputPins()
{
	if (getNumberOfInputPins() != 1)
	{
		LOG_ERROR << "<" << getId() << ">::validateInputPins size is expected to be 1. Actual<" << getNumberOfInputPins() << ">";
		return false;
	}

	framemetadata_sp metadata = getFirstInputMetadata();
	FrameMetadata::FrameType frameType = metadata->getFrameType();
	if (frameType != FrameMetadata::H264_DATA)
	{
		LOG_ERROR << "<" << getId() << ">::validateInputPins input frameType is expected to be H264_DATA. Actual<" << frameType << ">";
		return false;
	}

	if (metadata->getMemType() != FrameMetadata::HOST)
	{
		LOG_ERROR << "<" << getId() << ">::validateInputPins input MemType is expected to be HOST. Actual<" << metadata->getMemType() << ">";
		return false;
	}

	return true;
}

bool RTSPPusher::process(frame_container &frames)
{
	// An outage must not stop the module, so a failed write is not a failure here. processSOS reconnects.
	if (mDetail->connectionStatus == CONNECTION_READY)
	{
		mDetail->sendFrame(frames.begin()->second);
	}
	return true;
}

// Sees every frame while there is no connection.
bool RTSPPusher::processSOS(frame_sp &frame)
{
	if (mDetail->isKeyFrame(frame))
	{
		mDetail->tryConnect(frame);
	}
	return false; // the frame is either sent already or dropped, so process() must not get it
}

bool RTSPPusher::shouldTriggerSOS()
{
	return mDetail->connectionStatus != CONNECTION_READY;
}

bool RTSPPusher::processEOS(string &pinId)
{
	// the next key frame starts a new session
	mDetail->close(CLOSE_TIMEOUT);
	mDetail->connectionStatus = STREAM_ENDED;

	return true;
}
