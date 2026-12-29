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
#include <fstream>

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

	PusherUnderTest()
	{
		source = boost::shared_ptr<ExternalSourceModule>(new ExternalSourceModule());
		auto metadata = framemetadata_sp(new H264Metadata(704, 576));
		pinId = source->addOutputPin(metadata);
		pusher = boost::shared_ptr<RTSPPusher>(new RTSPPusher(RTSPPusherProps(refusedURL(), "test")));
		source->setNext(pusher);
	}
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
