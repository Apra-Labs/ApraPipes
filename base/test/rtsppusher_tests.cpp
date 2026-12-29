#include "stdafx.h"
#include <boost/test/unit_test.hpp>

#include "FileReaderModule.h"
#include "FrameMetadata.h"
#include "RTSPPusher.h"
#include "Logger.h"
#include "test_utils.h"
#include "PipeLine.h"
#include "H264Metadata.h"
#include "ExternalSourceModule.h"
#include <boost/asio.hpp>
#include <boost/filesystem.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

extern "C"
{
#include <libavutil/log.h>
}

BOOST_AUTO_TEST_SUITE(rtsppusher_tests)

// A port on 127.0.0.1 that refuses connections: taken from the system and closed again.
static std::string refusedURL()
{
	boost::asio::io_context io;
	boost::asio::ip::tcp::acceptor acceptor(io, {boost::asio::ip::address_v4::loopback(), 0});
	auto port = acceptor.local_endpoint().port();
	acceptor.close();
	return "rtsp://127.0.0.1:" + std::to_string(port) + "/stream";
}

struct PusherUnderTest
{
	boost::shared_ptr<ExternalSourceModule> source;
	boost::shared_ptr<RTSPPusher> pusher;
	std::string pinId;

	PusherUnderTest() : PusherUnderTest(RTSPPusherProps(refusedURL(), "test")) {}

	explicit PusherUnderTest(const RTSPPusherProps& props)
	{
		source = boost::shared_ptr<ExternalSourceModule>(new ExternalSourceModule());
		auto metadata = framemetadata_sp(new H264Metadata(704, 576));
		pinId = source->addOutputPin(metadata);
		pusher = boost::shared_ptr<RTSPPusher>(new RTSPPusher(props));
		source->setNext(pusher);
	}

	bool init()
	{
		return source->init() && pusher->init();
	}

	// Hands one frame to the pusher and returns the result of its step.
	bool push(const std::vector<uint8_t>& data)
	{
		auto frame = source->makeFrame(data.size(), pinId);
		memcpy(frame->data(), data.data(), data.size());
		frame_container frames;
		frames.insert(make_pair(pinId, frame));
		source->send(frames);
		return pusher->step();
	}

	// Pushes the same frame every 5 ms until the condition holds. Returns false on a failed step or after limitMs.
	bool pushUntil(const std::vector<uint8_t>& data, std::function<bool()> condition, int limitMs);
};

BOOST_AUTO_TEST_CASE(props_retry_defaults)
{
	RTSPPusherProps fromDefault;
	RTSPPusherProps fromURL("rtsp://127.0.0.1/stream", "test");
	for (auto props : {fromDefault, fromURL})
	{
		BOOST_TEST(props.connectWriteTimeoutMs == 2000u);
		BOOST_TEST(props.maxRetryDelayMs == 5000u);
	}
}

BOOST_AUTO_TEST_CASE(props_apply_and_get)
{
	std::map<std::string, apra::ScalarPropertyValue> values = {
		{"url", std::string("rtsp://127.0.0.1/stream")},
		{"connectWriteTimeoutMs", int64_t(1234)},
		{"maxRetryDelayMs", int64_t(2345)}};
	std::vector<std::string> missingRequired;
	RTSPPusherProps props;
	RTSPPusherProps::applyProperties(props, values, missingRequired);

	BOOST_TEST(missingRequired.empty());
	BOOST_TEST(std::get<int64_t>(props.getProperty("connectWriteTimeoutMs")) == 1234);
	BOOST_TEST(std::get<int64_t>(props.getProperty("maxRetryDelayMs")) == 2345);
}

BOOST_AUTO_TEST_CASE(term_without_connection)
{
	{
		PusherUnderTest neverInitialised;
		neverInitialised.pusher->term();
	}

	PusherUnderTest initialised;
	BOOST_TEST(initialised.source->init());
	BOOST_TEST(initialised.pusher->init());
	BOOST_TEST(initialised.pusher->term());
	initialised.source->term();
}

BOOST_AUTO_TEST_CASE(refused_connection_then_term)
{
	std::ifstream file("./data/h264_data/FVDO_Freeway_4cif_000.H264", std::ios::binary);
	std::vector<char> data{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
	BOOST_TEST_REQUIRE(!data.empty()); // starts with SPS and PPS

	PusherUnderTest test;
	BOOST_TEST_REQUIRE(test.source->init());
	BOOST_TEST_REQUIRE(test.pusher->init());

	auto frame = test.source->makeFrame(data.size(), test.pinId);
	memcpy(frame->data(), data.data(), data.size());
	frame_container frames;
	frames.insert(make_pair(test.pinId, frame));
	test.source->send(frames);
	test.pusher->step();

	BOOST_TEST(test.pusher->term());
	test.source->term();
}

using boost::asio::ip::tcp;
using test_clock = std::chrono::steady_clock;

static int64_t msSince(test_clock::time_point start)
{
	return std::chrono::duration_cast<std::chrono::milliseconds>(test_clock::now() - start).count();
}

static bool waitUntil(std::function<bool()> condition, int limitMs)
{
	auto start = test_clock::now();
	while (!condition())
	{
		if (msSince(start) > limitMs)
		{
			return false;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
	}
	return true;
}

bool PusherUnderTest::pushUntil(const std::vector<uint8_t>& data, std::function<bool()> condition, int limitMs)
{
	auto start = test_clock::now();
	while (!condition())
	{
		if (msSince(start) > limitMs || !push(data))
		{
			return false;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
	}
	return true;
}

using Bytes = std::vector<uint8_t>;

static Bytes operator+(Bytes a, const Bytes& b)
{
	a.insert(a.end(), b.begin(), b.end());
	return a;
}

static const Bytes SPS = {0, 0, 0, 1, 0x67, 0x42, 0xc0, 0x0a, 0xda, 0x10, 0x9b, 0x01, 0x10, 0, 0, 0x03, 0, 0x10, 0, 0, 0x03, 0x03, 0x28, 0xf1, 0x22, 0x6a};
static const Bytes PPS = {0, 0, 0, 1, 0x68, 0xce, 0x0f, 0xc8};
static const Bytes OTHER_PPS = {0, 0, 0, 1, 0x68, 0xce, 0x3c, 0x80};
static const Bytes IDR = {0, 0, 0, 1, 0x65, 0x88, 0x84, 0x3a, 0x26, 0x28, 0x10, 0x09, 0x03, 0xc9};
static const Bytes P_SLICE = {0, 0, 0, 1, 0x41, 0x9a, 0x24, 0x6c, 0x41, 0x4f, 0xfe, 0xd6};
static const Bytes KEY_FRAME = SPS + PPS + IDR;
// how the session description carries them
static const std::string SPS_PPS_SDP = "sprop-parameter-sets=Z0LACtoQmwEQAAADABAAAAMDKPEiag==,aM4PyA==";
static const std::string OTHER_SPS_PPS_SDP = "sprop-parameter-sets=Z0LACtoQmwEQAAADABAAAAMDKPEiag==,aM48gA==";

// A small RTSP server on an ephemeral 127.0.0.1 port that accepts published streams over TCP.
// All its work happens on its own thread.
class LocalServer
{
public:
	enum Mode
	{
		SERVE,
		CLOSE_AT_ONCE, // accept and close again
		NEVER_REPLY,
		STOP_READING // complete the RTSP requests, then read nothing more
	};

	// What one published session has sent.
	struct Published
	{
		std::string description;
		std::vector<int> firstFrame; // NAL unit types of the first video frame
		bool firstFrameDone = false;
		int videoPackets = 0;
	};

	explicit LocalServer(Mode mode) : acceptor(io, {boost::asio::ip::address_v4::loopback(), 0}), mode(mode)
	{
		accept();
		worker = std::thread([this] { io.run(); });
	}
	~LocalServer()
	{
		io.stop();
		worker.join();
	}

	std::string url(const std::string& host = "127.0.0.1")
	{
		return "rtsp://" + host + ":" + std::to_string(port) + "/stream";
	}

	// Ends the sessions from the server side only: the connection stays open until the client closes it.
	void endSessions()
	{
		boost::asio::post(io, [this] {
			for (auto& session : sessions)
			{
				boost::system::error_code ignored;
				session->socket.shutdown(tcp::socket::shutdown_send, ignored);
			}
		});
	}

	std::vector<Published> published()
	{
		std::lock_guard<std::mutex> lock(mutex);
		return publishedSessions;
	}

	// True once that many sessions exist and the last one has received a whole video frame.
	bool receivesVideo(size_t session)
	{
		std::lock_guard<std::mutex> lock(mutex);
		return publishedSessions.size() == session && publishedSessions.back().firstFrameDone;
	}

	std::vector<test_clock::time_point> acceptTimes()
	{
		std::lock_guard<std::mutex> lock(mutex);
		return accepts;
	}

	std::atomic<int> accepted{0};
	std::atomic<int> open{0};
	std::atomic<int> mostOpen{0};
	std::atomic<int> teardowns{0};
	std::atomic<int> recording{0}; // sessions that got as far as RECORD

private:
	struct Session
	{
		Session(boost::asio::io_context& io) : socket(io) {}
		tcp::socket socket;
		std::string received;
		std::array<char, 65536> chunk;
		size_t index = 0; // in publishedSessions, valid after ANNOUNCE
		bool announced = false;
		bool stalled = false;
	};
	using session_sp = std::shared_ptr<Session>;

	void accept()
	{
		auto session = std::make_shared<Session>(io);
		acceptor.async_accept(session->socket, [this, session](boost::system::error_code failed) {
			if (failed)
			{
				return;
			}
			{
				std::lock_guard<std::mutex> lock(mutex);
				accepts.push_back(test_clock::now());
			}
			if (mode != CLOSE_AT_ONCE)
			{
				sessions.insert(session);
				open++;
				// The client closes the old connection before it opens the next one, but this thread can
				// see the two events in either order. So count shortly after.
				auto settle = std::make_shared<boost::asio::steady_timer>(io, std::chrono::milliseconds(20));
				settle->async_wait([this, settle](boost::system::error_code) {
					mostOpen = std::max(mostOpen.load(), open.load());
				});
				read(session);
			}
			accepted++;
			accept();
		});
	}

	void read(session_sp session)
	{
		session->socket.async_read_some(boost::asio::buffer(session->chunk), [this, session](boost::system::error_code failed, size_t size) {
			if (failed)
			{
				sessions.erase(session);
				open--;
				return;
			}
			session->received.append(session->chunk.data(), size);
			if (mode != NEVER_REPLY)
			{
				while (consume(session))
				{
				}
			}
			if (!session->stalled) // else keep the connection open but leave its data in the socket
			{
				read(session);
			}
		});
	}

	// Takes one request or one interleaved packet out of the received data, if a whole one is there.
	bool consume(session_sp session)
	{
		auto& data = session->received;
		if (data.size() >= 4 && data[0] == '$')
		{
			size_t size = 4 + (uint8_t(data[2]) << 8 | uint8_t(data[3]));
			if (data.size() < size)
			{
				return false;
			}
			if (data[1] == 0 && session->announced)
			{
				std::lock_guard<std::mutex> lock(mutex);
				videoPacket(publishedSessions[session->index], reinterpret_cast<const uint8_t*>(data.data()) + 4, size - 4);
			}
			data.erase(0, size);
			return true;
		}

		auto headerEnd = data.find("\r\n\r\n");
		if (headerEnd == std::string::npos)
		{
			return false;
		}
		auto header = data.substr(0, headerEnd);
		auto lengthAt = header.find("Content-Length: ");
		size_t bodySize = lengthAt == std::string::npos ? 0 : std::stoul(header.substr(lengthAt + 16));
		if (data.size() < headerEnd + 4 + bodySize)
		{
			return false;
		}
		auto body = data.substr(headerEnd + 4, bodySize);
		data.erase(0, headerEnd + 4 + bodySize);
		reply(session, header, body);
		return true;
	}

	void reply(session_sp session, const std::string& request, const std::string& body)
	{
		if (request.find("TEARDOWN") == 0)
		{
			teardowns++;
			return;
		}
		auto sequence = std::stoi(request.substr(request.find("CSeq: ") + 6));
		std::string response = "RTSP/1.0 200 OK\r\nCSeq: " + std::to_string(sequence) + "\r\nSession: 1\r\n";
		if (request.find("ANNOUNCE") == 0)
		{
			std::lock_guard<std::mutex> lock(mutex);
			session->index = publishedSessions.size();
			session->announced = true;
			publishedSessions.emplace_back();
			publishedSessions.back().description = body;
		}
		else if (request.find("SETUP") == 0)
		{
			response += "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n";
		}
		else if (request.find("RECORD") == 0)
		{
			session->stalled = mode == STOP_READING;
			recording++;
		}
		response += "\r\n";
		boost::system::error_code ignored;
		boost::asio::write(session->socket, boost::asio::buffer(response), ignored);
	}

	static void videoPacket(Published& session, const uint8_t* rtp, size_t size)
	{
		session.videoPackets++;
		if (session.firstFrameDone || size < 14)
		{
			return;
		}
		const uint8_t* payload = rtp + 12;
		size -= 12;
		int type = payload[0] & 0x1F;
		if (type == 24) // STAP-A: several NAL units, each with its size in front
		{
			for (size_t at = 1; at + 2 < size; at += 2 + (payload[at] << 8 | payload[at + 1]))
			{
				session.firstFrame.push_back(payload[at + 2] & 0x1F);
			}
		}
		else if (type != 28) // a whole NAL unit
		{
			session.firstFrame.push_back(type);
		}
		else if (payload[1] & 0x80) // FU-A: the first fragment of one
		{
			session.firstFrame.push_back(payload[1] & 0x1F);
		}
		session.firstFrameDone = (rtp[1] & 0x80) != 0; // the marker ends a frame
	}

	boost::asio::io_context io;
	tcp::acceptor acceptor;
	const Mode mode;
	const int port = acceptor.local_endpoint().port();
	std::set<session_sp> sessions;
	std::mutex mutex; // guards the next two
	std::vector<Published> publishedSessions;
	std::vector<test_clock::time_point> accepts;
	std::thread worker;
};

// Counts connection attempts to a port nobody listens on: FFmpeg logs the output once for each.
static std::atomic<int> attemptsLogged{0};
static void countAttempts(void*, int, const char* format, va_list)
{
	if (strncmp(format, "%s #%d, %s, %s", 14) == 0) // av_dump_format
	{
		attemptsLogged++;
	}
}

BOOST_AUTO_TEST_CASE(refused_connection_keeps_the_module_running, *boost::unit_test::timeout(60))
{
	PusherUnderTest test;
	BOOST_TEST_REQUIRE(test.init());

	attemptsLogged = 0;
	av_log_set_callback(countAttempts);
	int frames = 0, failedSteps = 0;
	for (auto start = test_clock::now(); msSince(start) < 2000; frames++)
	{
		failedSteps += test.push(KEY_FRAME) ? 0 : 1;
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
	}
	av_log_set_callback(av_log_default_callback);

	BOOST_TEST_MESSAGE(attemptsLogged << " attempts for " << frames << " frames");
	BOOST_TEST(failedSteps == 0);
	BOOST_TEST(frames > 20);
	// due at 0, 500 and 1500 ms
	BOOST_TEST(attemptsLogged >= 2);
	BOOST_TEST(attemptsLogged <= 3);
	BOOST_TEST(test.pusher->term());
	test.source->term();
}

BOOST_AUTO_TEST_CASE(reconnects_with_a_key_frame_after_the_server_ends_the_session, *boost::unit_test::timeout(60))
{
	LocalServer server(LocalServer::SERVE);
	PusherUnderTest test(RTSPPusherProps(server.url("localhost"), "test"));
	BOOST_TEST_REQUIRE(test.init());

	BOOST_TEST(test.push(KEY_FRAME));
	BOOST_TEST_REQUIRE(test.pushUntil(P_SLICE, [&] { return server.receivesVideo(1); }, 3000));
	BOOST_TEST(test.push(SPS + OTHER_PPS + IDR)); // new parameters, to be used from the next session on

	// without a key frame there is nothing to restart from
	server.endSessions();
	auto start = test_clock::now();
	BOOST_TEST(test.pushUntil(P_SLICE, [&] { return msSince(start) > 1000; }, 3000));
	BOOST_TEST(server.open == 0);
	BOOST_TEST(server.accepted == 1);
	BOOST_TEST_REQUIRE(test.pushUntil(SPS + OTHER_PPS + IDR, [&] { return server.receivesVideo(2); }, 5000));

	// a key frame that comes without SPS and PPS is good enough as well
	server.endSessions();
	BOOST_TEST_REQUIRE(test.pushUntil(P_SLICE, [&] { return server.open == 0; }, 3000));
	BOOST_TEST_REQUIRE(test.pushUntil(IDR, [&] { return server.receivesVideo(3); }, 5000));

	auto sessions = server.published();
	BOOST_TEST_REQUIRE(sessions.size() == 3u);
	BOOST_TEST(sessions[0].description.find(SPS_PPS_SDP) != std::string::npos);
	BOOST_TEST(sessions[1].description.find(OTHER_SPS_PPS_SDP) != std::string::npos);
	BOOST_TEST(sessions[2].description.find(OTHER_SPS_PPS_SDP) != std::string::npos);
	const std::vector<int> onlyIDR = {5}, withParameters = {7, 8, 5};
	BOOST_TEST(sessions[0].firstFrame == onlyIDR, boost::test_tools::per_element());
	BOOST_TEST(sessions[1].firstFrame == withParameters, boost::test_tools::per_element());
	BOOST_TEST(sessions[2].firstFrame == onlyIDR, boost::test_tools::per_element());
	BOOST_TEST(server.mostOpen == 1);

	BOOST_TEST(server.teardowns == 0);
	BOOST_TEST(test.pusher->term());
	test.source->term();
	BOOST_TEST(waitUntil([&] { return server.open == 0; }, 2000));
	BOOST_TEST(server.teardowns == 1);
}

BOOST_AUTO_TEST_CASE(retry_delay_grows_up_to_the_limit, *boost::unit_test::timeout(60))
{
	LocalServer server(LocalServer::CLOSE_AT_ONCE);
	RTSPPusherProps props(server.url(), "test");
	props.maxRetryDelayMs = 2000;
	PusherUnderTest test(props);
	BOOST_TEST_REQUIRE(test.init());
	BOOST_TEST_REQUIRE(test.pushUntil(KEY_FRAME, [&] { return server.accepted == 5; }, 20000));

	auto times = server.acceptTimes();
	std::vector<int64_t> gaps;
	for (size_t i = 1; i < times.size(); i++)
	{
		gaps.push_back(std::chrono::duration_cast<std::chrono::milliseconds>(times[i] - times[i - 1]).count());
		BOOST_TEST_MESSAGE("gap " << i << ": " << gaps.back() << " ms");
	}
	BOOST_TEST_REQUIRE(gaps.size() == 4u);
	// 50 ms less than the delays, because the server may notice a connection late
	BOOST_TEST(gaps[0] >= 450);
	BOOST_TEST(gaps[1] >= 950);
	BOOST_TEST(gaps[2] >= 1950);
	BOOST_TEST(gaps[3] >= 1950);
	BOOST_TEST(gaps[3] < 3500); // 4000 without the limit
	test.pusher->term();
	test.source->term();
}

// Sends one key frame again and again. A sink that is busy makes its queue drop frames, as in a live pipeline.
class KeyFrameSource : public Module
{
public:
	explicit KeyFrameSource(size_t frameSize) : Module(SOURCE, "KeyFrameSource", ModuleProps(100)), data(KEY_FRAME)
	{
		data.resize(std::max(frameSize, data.size()), 0x55);
		auto metadata = framemetadata_sp(new H264Metadata(704, 576));
		pinId = addOutputPin(metadata);
	}
protected:
	bool validateOutputPins() { return true; }
	bool produce()
	{
		auto frame = makeFrame(data.size(), pinId);
		memcpy(frame->data(), data.data(), data.size());
		frame_container frames;
		frames.insert(make_pair(pinId, frame));
		return send(frames);
	}
private:
	Bytes data;
	std::string pinId;
};

// Stops a running pipeline, with default limits, at the moment the condition becomes true.
static void stopWhile(LocalServer& server, size_t frameSize, std::function<bool()> blocked)
{
	auto source = boost::shared_ptr<KeyFrameSource>(new KeyFrameSource(frameSize));
	auto pusher = boost::shared_ptr<RTSPPusher>(new RTSPPusher(RTSPPusherProps(server.url(), "test")));
	source->setNext(pusher);
	PipeLine pipeline("test");
	pipeline.appendModule(source);
	BOOST_TEST_REQUIRE(pipeline.init());
	pipeline.run_all_threaded();
	BOOST_TEST(waitUntil(blocked, 15000));
	BOOST_TEST(pusher->isModuleRunning());

	auto start = test_clock::now();
	pipeline.stop();
	pipeline.term();
	pipeline.wait_for_all();
	auto elapsed = msSince(start);
	BOOST_TEST_MESSAGE("stop and join took " << elapsed << " ms");
	BOOST_TEST(elapsed < 6000);
}

BOOST_AUTO_TEST_CASE(stop_is_bounded_while_connecting_to_a_silent_server, *boost::unit_test::timeout(60))
{
	LocalServer server(LocalServer::NEVER_REPLY);
	stopWhile(server, 0, [&] { return server.accepted == 2; });
	BOOST_TEST(waitUntil([&] { return server.open == 0; }, 2000));
}

BOOST_AUTO_TEST_CASE(stop_is_bounded_while_a_write_is_blocked, *boost::unit_test::timeout(60))
{
	LocalServer server(LocalServer::STOP_READING);
	test_clock::time_point recordingSince;
	stopWhile(server, 500000, [&] {
		if (server.recording == 0)
		{
			recordingSince = test_clock::now();
		}
		return msSince(recordingSince) > 1000; // 50 MB have filled the socket buffers by now
	});
}

#ifdef __linux__
static int openFileDescriptors()
{
	boost::filesystem::directory_iterator first("/proc/self/fd"), last;
	return static_cast<int>(std::distance(first, last));
}
#endif

BOOST_AUTO_TEST_CASE(twenty_reconnects_leave_no_connection_open, *boost::unit_test::timeout(180))
{
	const int reconnects = 20;
	LocalServer server(LocalServer::SERVE);
	RTSPPusherProps props(server.url(), "test");
	props.maxRetryDelayMs = 50;
	PusherUnderTest test(props);
	BOOST_TEST_REQUIRE(test.init());
	BOOST_TEST_REQUIRE(test.pushUntil(KEY_FRAME, [&] { return server.receivesVideo(1); }, 5000));

#ifdef __linux__
	int fdsAfterFirst = 0;
#endif
	for (int i = 1; i <= reconnects; i++)
	{
		// The server keeps its side open, so only the pusher can close the old connection.
		server.endSessions();
		BOOST_TEST_REQUIRE(test.pushUntil(KEY_FRAME, [&] { return server.receivesVideo(i + 1); }, 10000));
		BOOST_TEST_REQUIRE(waitUntil([&] { return server.open == 1; }, 2000));
		BOOST_TEST(server.accepted == i + 1);
#ifdef __linux__
		if (i == 1)
		{
			fdsAfterFirst = openFileDescriptors();
		}
#endif
	}
	BOOST_TEST(server.mostOpen == 1);
#ifdef __linux__
	auto fdsAtEnd = openFileDescriptors();
	BOOST_TEST_MESSAGE("open file descriptors: " << fdsAfterFirst << " after the first reconnect, " << fdsAtEnd << " at the end");
	BOOST_TEST(fdsAtEnd <= fdsAfterFirst);
#endif

	BOOST_TEST(test.pusher->term());
	test.source->term();
	BOOST_TEST(waitUntil([&] { return server.open == 0; }, 2000));
}

BOOST_AUTO_TEST_CASE(basic, *boost::unit_test::disabled())
{
	std::string dataPath = Test_Utils::getArgValue("data", "./data/h264data/frame.bin"); //works
	//std::string dataPath = Test_Utils::getArgValue("data", "./data/h264data/9bfe"); //works
	//std::string dataPath = Test_Utils::getArgValue("data", "./data/h264data/84e9");  //works
	//std::string dataPath = Test_Utils::getArgValue("data", "./data/h264data/769d-1");  //works
	//std::string dataPath = Test_Utils::getArgValue("data", "./data/h264data/769d-rec");  //works
	
	std::string rtspServer = Test_Utils::getArgValue("rtspserver", "rtsp://10.102.10.81:5544");
	
	auto encoderTargetKbpsStr = Test_Utils::getArgValue("bitrate", "4096");
	uint32_t encoderTargetKbps = atoi(encoderTargetKbpsStr.c_str());

	FileReaderModuleProps fileReaderProps(dataPath);
	fileReaderProps.fps = 30;
	auto fileReader = boost::shared_ptr<FileReaderModule>(new FileReaderModule(fileReaderProps));
	auto metadata = framemetadata_sp(new FrameMetadata(FrameMetadata::H264_DATA));
	fileReader->addOutputPin(metadata);

	RTSPPusherProps sinkProps(rtspServer, "hola");
	sinkProps.encoderTargetKbps = encoderTargetKbps;
	auto sink = boost::shared_ptr<Module>(new RTSPPusher(sinkProps));
	fileReader->setNext(sink);

	PipeLine p("test");
	p.appendModule(fileReader);
	BOOST_TEST(p.init());
	p.run_all_threaded();

	std::this_thread::sleep_for(std::chrono::seconds(500000000000000));

	LOG_INFO << "STOPPING";

	p.stop();
	p.term();
	LOG_INFO << "WAITING";
	p.wait_for_all();
	LOG_INFO << "TEST DONE";
}

BOOST_AUTO_TEST_SUITE_END()
