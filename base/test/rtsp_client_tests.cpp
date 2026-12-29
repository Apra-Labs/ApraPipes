#include "stdafx.h"
#include <boost/test/unit_test.hpp>

#include "RTSPClientSrc.h"
#include "Logger.h"
#include "test_utils.h"
#include "PipeLine.h"
#include "H264Metadata.h"
#include "FileWriterModule.h"
#include "Utils.h"
#include "ExternalSinkModule.h"
#include "APErrorObject.h"
#include <boost/asio.hpp>
#include <boost/filesystem.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <iterator>
#include <memory>
#include <set>
#include <thread>
using namespace std;

BOOST_AUTO_TEST_SUITE(rtsp_client_tests)

struct rtsp_client_tests_data {
	rtsp_client_tests_data()
	{
		outFile = string("./data/testOutput/bunny_????.h264");
		Test_Utils::FileCleaner fc;
		fc.pathsOfFiles.push_back(outFile); //clear any occurance before starting the tests
	}
	string outFile;
	string empty;
};

BOOST_AUTO_TEST_CASE(props_serialize_size)
{
	RTSPClientSrcProps props("rtsp://127.0.0.1/stream", "user", "password");
	auto expected = props.ModuleProps::getSerializeSize() + sizeof(props.rtspURL) + sizeof(props.userName) +
		sizeof(props.password) + sizeof(props.useTCP) + sizeof(props.silenceTimeoutMs) +
		sizeof(props.connectTimeoutMs) + sizeof(props.maxRetryDelayMs);
	BOOST_TEST(props.getSerializeSize() >= expected);
}

BOOST_AUTO_TEST_CASE(props_timeout_defaults)
{
	RTSPClientSrcProps fromDefault;
	RTSPClientSrcProps fromURL("rtsp://127.0.0.1/stream", "user", "password");
	for (auto props : {fromDefault, fromURL})
	{
		BOOST_TEST(props.useTCP);
		BOOST_TEST(props.silenceTimeoutMs == 10000u);
		BOOST_TEST(props.connectTimeoutMs == 5000u);
		BOOST_TEST(props.maxRetryDelayMs == 5000u);
	}
}

BOOST_AUTO_TEST_CASE(props_apply_and_get)
{
	std::map<std::string, apra::ScalarPropertyValue> values = {
		{"rtspURL", std::string("rtsp://127.0.0.1/stream")},
		{"silenceTimeoutMs", int64_t(1234)},
		{"connectTimeoutMs", int64_t(2345)},
		{"maxRetryDelayMs", int64_t(3456)}};
	std::vector<std::string> missingRequired;
	RTSPClientSrcProps props;
	RTSPClientSrcProps::applyProperties(props, values, missingRequired);

	BOOST_TEST(missingRequired.empty());
	BOOST_TEST(std::get<int64_t>(props.getProperty("silenceTimeoutMs")) == 1234);
	BOOST_TEST(std::get<int64_t>(props.getProperty("connectTimeoutMs")) == 2345);
	BOOST_TEST(std::get<int64_t>(props.getProperty("maxRetryDelayMs")) == 3456);
}

BOOST_AUTO_TEST_CASE(props_serialize_round_trip)
{
	RTSPClientSrcProps props("rtsp://127.0.0.1/stream", "user", "password", false);
	props.silenceTimeoutMs = 1234;
	props.connectTimeoutMs = 2345;
	props.maxRetryDelayMs = 3456;

	std::vector<char> buffer(props.getSerializeSize());
	Utils::serialize(props, buffer.data(), buffer.size());
	RTSPClientSrcProps copy;
	Utils::deSerialize(copy, buffer.data(), buffer.size());

	BOOST_TEST(copy.rtspURL == props.rtspURL);
	BOOST_TEST(copy.userName == props.userName);
	BOOST_TEST(copy.password == props.password);
	BOOST_TEST(copy.useTCP == false);
	BOOST_TEST(copy.silenceTimeoutMs == 1234u);
	BOOST_TEST(copy.connectTimeoutMs == 2345u);
	BOOST_TEST(copy.maxRetryDelayMs == 3456u);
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

// A small RTSP camera on an ephemeral 127.0.0.1 port. It sends one 64x64 H264 key frame again and
// again, interleaved on the RTSP connection. All its work happens on its own thread.
class LocalCamera
{
public:
	LocalCamera() : acceptor(io, {boost::asio::ip::address_v4::loopback(), 0})
	{
		accept();
		worker = std::thread([this] { io.run(); });
	}
	~LocalCamera()
	{
		io.stop();
		worker.join();
	}

	std::string url(const std::string& host = "127.0.0.1")
	{
		return "rtsp://" + host + ":" + std::to_string(port) + "/stream";
	}

	// The connections that exist now stay open but send nothing more. New ones are served.
	void silenceCurrentConnections()
	{
		boost::asio::post(io, [this] {
			for (auto& session : sessions)
			{
				session->silent = true;
			}
		});
	}

	std::atomic<bool> answering{true}; // when false, connections are accepted but requests get no reply
	std::atomic<int> accepted{0};
	std::atomic<int> open{0};
	std::atomic<int> mostOpen{0};
	std::atomic<int> teardowns{0};

private:
	struct Session
	{
		Session(boost::asio::io_context& io) : socket(io), timer(io) {}
		tcp::socket socket;
		boost::asio::steady_timer timer;
		std::string received;
		std::array<char, 2048> chunk;
		bool playing = false;
		bool silent = false;
		uint16_t sequence = 0;
		uint32_t timestamp = 0;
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
			sessions.insert(session);
			open++;
			accepted++;
			// The client closes the old connection before it opens the next one, but this thread can see
			// the two events in either order. So count shortly after.
			auto settle = std::make_shared<boost::asio::steady_timer>(io, std::chrono::milliseconds(50));
			settle->async_wait([this, settle](boost::system::error_code) {
				mostOpen = std::max(mostOpen.load(), open.load());
			});
			read(session);
			accept();
		});
	}

	void read(session_sp session)
	{
		session->socket.async_read_some(boost::asio::buffer(session->chunk), [this, session](boost::system::error_code failed, size_t size) {
			if (failed)
			{
				session->timer.cancel();
				session->silent = true;
				sessions.erase(session);
				open--;
				return;
			}
			session->received.append(session->chunk.data(), size);
			if (session->received.find("TEARDOWN ") != std::string::npos)
			{
				teardowns++;
				session->received.clear();
			}
			size_t end;
			while (!session->playing && (end = session->received.find("\r\n\r\n")) != std::string::npos)
			{
				auto request = session->received.substr(0, end);
				session->received.erase(0, end + 4);
				if (answering)
				{
					reply(session, request);
				}
			}
			read(session);
		});
	}

	void reply(session_sp session, const std::string& request)
	{
		auto sequenceAt = request.find("CSeq: ");
		std::string response = "RTSP/1.0 200 OK\r\nCSeq: " + std::to_string(std::stoi(request.substr(sequenceAt + 6))) + "\r\n";
		std::string body;
		if (request.find("OPTIONS") == 0)
		{
			response += "Public: DESCRIBE, SETUP, PLAY, TEARDOWN\r\n";
		}
		else if (request.find("DESCRIBE") == 0)
		{
			body = "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=test\r\nt=0 0\r\n"
				"m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n"
				"a=fmtp:96 packetization-mode=1; sprop-parameter-sets=Z0LACtoQmwEQAAADABAAAAMDKPEiag==,aM4PyA==\r\n"
				"a=control:track1\r\n";
			response += "Content-Type: application/sdp\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
		}
		else if (request.find("SETUP") == 0)
		{
			response += "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\nSession: 1\r\n";
		}
		else if (request.find("PLAY") == 0)
		{
			response += "Session: 1\r\n";
			session->playing = true;
		}
		response += "\r\n" + body;
		boost::system::error_code ignored;
		boost::asio::write(session->socket, boost::asio::buffer(response), ignored);
		if (session->playing)
		{
			sendFrame(session);
		}
	}

	void sendFrame(session_sp session)
	{
		if (session->silent)
		{
			return;
		}
		static const std::vector<uint8_t> keyFrame = {
			0x65, 0x88, 0x84, 0x3a, 0x26, 0x28, 0x00, 0x09, 0x03, 0xc9, 0xc9, 0xc9, 0xd7,
			0x5d, 0x75, 0xd7, 0x5d, 0x75, 0xd7, 0x5d, 0x75, 0xe0};
		auto seq = session->sequence++;
		auto ts = session->timestamp;
		session->timestamp += 3600; // 25 fps
		std::vector<uint8_t> packet = {'$', 0, 0, uint8_t(12 + keyFrame.size()),
			0x80, 0x80 | 96, uint8_t(seq >> 8), uint8_t(seq),
			uint8_t(ts >> 24), uint8_t(ts >> 16), uint8_t(ts >> 8), uint8_t(ts), 0, 0, 0, 1};
		packet.insert(packet.end(), keyFrame.begin(), keyFrame.end());
		boost::system::error_code failed;
		boost::asio::write(session->socket, boost::asio::buffer(packet), failed);
		if (failed)
		{
			return;
		}
		session->timer.expires_after(std::chrono::milliseconds(5)); // faster than real time, so the probe is short
		session->timer.async_wait([this, session](boost::system::error_code cancelled) {
			if (!cancelled)
			{
				sendFrame(session);
			}
		});
	}

	boost::asio::io_context io;
	tcp::acceptor acceptor;
	const int port = acceptor.local_endpoint().port();
	std::set<session_sp> sessions;
	std::thread worker;
};

// In a running pipeline process() counts the frames; a test that steps the source counts them itself.
class CountingSink : public ExternalSinkModule
{
public:
	std::atomic<int> frames{0};
protected:
	bool process(frame_container& container)
	{
		frames++;
		return true;
	}
};

struct ClientUnderTest
{
	boost::shared_ptr<RTSPClientSrc> source;
	boost::shared_ptr<CountingSink> sink;
	std::atomic<int> errors{0};
	std::atomic<int> lastErrorCode{0};
	int64_t longestStepMs = 0;

	ClientUnderTest(const std::string& url, uint32_t silenceTimeoutMs, uint32_t connectTimeoutMs)
	{
		RTSPClientSrcProps props(url, "", "");
		props.silenceTimeoutMs = silenceTimeoutMs;
		props.connectTimeoutMs = connectTimeoutMs;
		props.maxRetryDelayMs = 100;
		source = boost::shared_ptr<RTSPClientSrc>(new RTSPClientSrc(props));
		auto metadata = framemetadata_sp(new H264Metadata());
		source->addOutputPin(metadata);
		sink = boost::shared_ptr<CountingSink>(new CountingSink());
		source->setNext(sink);
		source->registerErrorCallback([this](const APErrorObject& error) {
			lastErrorCode = error.getErrorCode();
			errors++;
		});
	}

	// Steps the source until the condition holds. Returns false on a failed step or after limitMs.
	bool stepUntil(std::function<bool()> condition, int limitMs)
	{
		auto start = test_clock::now();
		while (!condition())
		{
			auto stepStart = test_clock::now();
			if (!source->step() || msSince(start) > limitMs)
			{
				return false;
			}
			longestStepMs = std::max(longestStepMs, msSince(stepStart));
			while (sink->try_pop().size()) // keep the queue from filling up and blocking the source
			{
				sink->frames++;
			}
		}
		return true;
	}

	bool stepUntilFrame(int limitMs)
	{
		sink->frames = 0;
		return stepUntil([this] { return sink->frames > 0; }, limitMs);
	}
};

BOOST_AUTO_TEST_CASE(init_is_bounded_when_the_camera_accepts_and_stays_silent, *boost::unit_test::timeout(60))
{
	LocalCamera camera;
	camera.answering = false;
	ClientUnderTest client(camera.url(), 1000, 1000);

	auto start = test_clock::now();
	BOOST_TEST(!client.source->init());
	BOOST_TEST(msSince(start) < 3000);
	BOOST_TEST(camera.accepted == 1);
	BOOST_TEST(waitUntil([&] { return camera.open == 0; }, 2000));
}

BOOST_AUTO_TEST_CASE(init_is_bounded_when_the_camera_refuses, *boost::unit_test::timeout(60))
{
	boost::asio::io_context io;
	tcp::acceptor notListening(io); // holds the port, so nothing else can start listening on it
	notListening.open(tcp::v4());
	notListening.bind({boost::asio::ip::address_v4::loopback(), 0});
	auto port = std::to_string(notListening.local_endpoint().port());

	for (std::string host : {"127.0.0.1", "localhost"})
	{
		ClientUnderTest client("rtsp://" + host + ":" + port + "/stream", 1000, 1000);
		auto start = test_clock::now();
		BOOST_TEST(!client.source->init());
		BOOST_TEST(msSince(start) < 3000);
	}
}

BOOST_AUTO_TEST_CASE(reconnects_by_itself_after_silence, *boost::unit_test::timeout(60))
{
	LocalCamera camera;
	ClientUnderTest client(camera.url("localhost"), 500, 1000);
	BOOST_REQUIRE(client.source->init());
	BOOST_REQUIRE(client.sink->init());
	BOOST_REQUIRE(client.stepUntilFrame(5000));
	BOOST_TEST(client.errors == 0);

	camera.answering = false; // reconnect attempts fail at first
	camera.silenceCurrentConnections();
	BOOST_TEST(client.stepUntil([&] { return camera.accepted >= 4; }, 15000));
	BOOST_TEST(client.errors == 1);
	BOOST_TEST(client.lastErrorCode == 2001);

	camera.answering = true;
	BOOST_TEST(client.stepUntilFrame(10000));
	BOOST_TEST(client.errors == 1);
	BOOST_TEST(client.longestStepMs < 3000);
	BOOST_TEST(camera.mostOpen == 1);

	// a second outage is reported again
	camera.silenceCurrentConnections();
	BOOST_TEST(client.stepUntil([&] { return client.errors == 2; }, 5000));
	BOOST_TEST(client.stepUntilFrame(10000));

	client.source->term();
	client.sink->term();
	BOOST_TEST(waitUntil([&] { return camera.open == 0; }, 2000));
	BOOST_TEST(camera.teardowns >= 1);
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
	LocalCamera camera;
	ClientUnderTest client(camera.url(), 200, 2000);
	BOOST_REQUIRE(client.source->init());
	BOOST_REQUIRE(client.sink->init());
	BOOST_REQUIRE(client.stepUntilFrame(5000));

#ifdef __linux__
	int fdsAfterFirst = 0;
#endif
	for (int i = 1; i <= reconnects; i++)
	{
		// The camera keeps its side open, so only the client can close the old connection.
		camera.silenceCurrentConnections();
		BOOST_REQUIRE(client.stepUntil([&] { return client.errors == i; }, 10000));
		BOOST_REQUIRE(client.stepUntilFrame(10000));
		BOOST_REQUIRE(waitUntil([&] { return camera.open == 1; }, 2000));
		BOOST_TEST(camera.accepted == i + 1);
#ifdef __linux__
		if (i == 1)
		{
			fdsAfterFirst = openFileDescriptors();
		}
#endif
	}
	BOOST_TEST(camera.mostOpen == 1);
#ifdef __linux__
	auto fdsAtEnd = openFileDescriptors();
	BOOST_TEST_MESSAGE("open file descriptors: " << fdsAfterFirst << " after the first reconnect, " << fdsAtEnd << " at the end");
	BOOST_TEST(fdsAtEnd <= fdsAfterFirst);
#endif

	client.source->term();
	client.sink->term();
	BOOST_TEST(waitUntil([&] { return camera.open == 0; }, 2000));
}

// The limits are far above 6 s, so only the stop itself can end the blocked call in time.
static void stopWhileBlocked(bool inConnect)
{
	LocalCamera camera;
	ClientUnderTest client(camera.url(), inConnect ? 300 : 20000, 20000);
	PipeLine pipeline("test");
	pipeline.appendModule(client.source);
	BOOST_REQUIRE(pipeline.init());
	pipeline.run_all_threaded();
	BOOST_REQUIRE(waitUntil([&] { return client.sink->frames > 0; }, 5000));

	camera.answering = false;
	camera.silenceCurrentConnections();
	if (inConnect)
	{
		BOOST_REQUIRE(waitUntil([&] { return camera.accepted == 2; }, 5000));
	}
	// Frames buffered while connecting still come out after the camera goes silent. The source is
	// blocked only once they stop.
	int seen;
	do
	{
		seen = client.sink->frames;
		std::this_thread::sleep_for(std::chrono::milliseconds(500));
	} while (seen != client.sink->frames);

	auto start = test_clock::now();
	pipeline.stop();
	pipeline.term();
	pipeline.wait_for_all();
	auto elapsed = msSince(start);
	BOOST_TEST_MESSAGE("stop and join took " << elapsed << " ms");
	BOOST_TEST(elapsed < 6000);
	BOOST_TEST(client.errors == (inConnect ? 1 : 0)); // a stop is not an outage
	BOOST_TEST(waitUntil([&] { return camera.open == 0; }, 2000));
}

BOOST_AUTO_TEST_CASE(stop_ends_a_blocked_read, *boost::unit_test::timeout(60))
{
	stopWhileBlocked(false);
}

BOOST_AUTO_TEST_CASE(stop_ends_a_blocked_connect, *boost::unit_test::timeout(60))
{
	stopWhileBlocked(true);
}

BOOST_AUTO_TEST_CASE(basic, *boost::unit_test::disabled())
{
	rtsp_client_tests_data d;

	//drop bunny/mp4 into evostream folder, 
	//also set it up for RTSP client authentication as shown here: https://sites.google.com/apra.in/development/home/evostream/rtsp-authentication?authuser=1
	auto url=string("rtsp://10.102.10.75/axis-media/media.amp?resolution=1280x720"); 
	
	auto m = boost::shared_ptr<Module>(new RTSPClientSrc(RTSPClientSrcProps(url, d.empty, d.empty)));
	auto meta = framemetadata_sp(new H264Metadata());
	m->addOutputPin(meta);
	
	//filewriter for saving output
	auto fw = boost::shared_ptr<Module>(new FileWriterModule(FileWriterModuleProps(d.outFile)));
	m->setNext(fw);


	BOOST_TEST(m->init());
	BOOST_TEST(fw->init());

	for (int i = 0;i<1000; i++)
	{
		BOOST_TEST(m->step());
		BOOST_TEST(fw->step());
	}

	m->term();
	fw->term();

}

BOOST_AUTO_TEST_SUITE_END()
