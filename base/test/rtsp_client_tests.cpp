#include "stdafx.h"
#include <boost/test/unit_test.hpp>

#include "RTSPClientSrc.h"
#include "Logger.h"
#include "test_utils.h"
#include "PipeLine.h"
#include "H264Metadata.h"
#include "FileWriterModule.h"
#include "Utils.h"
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
