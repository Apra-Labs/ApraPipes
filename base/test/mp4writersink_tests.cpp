#include <boost/test/unit_test.hpp>
#include "Logger.h"
#include "Frame.h"
#include "PipeLine.h"
#include "test_utils.h"
#include "FileReaderModule.h"
#include "Mp4WriterSink.h"
#include "FramesMuxer.h"
#include "StatSink.h"
#include "EncodedImageMetadata.h"
#include "Mp4VideoMetadata.h"
#include "H264Metadata.h"
#include "H264Utils.h"
#include "ExternalSinkModule.h"
#include "Mp4ReaderSource.h"
#include "ExternalSourceModule.h"
#include "Mp4WriterSinkUtils.h"
#include "OrderedCacheOfFiles.h"
#include "AIPExceptions.h"
#include "libmp4.h"
#include <boost/filesystem.hpp>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <new>
#include <set>

// Replaces the global operator new[] / delete[] of the test binary. They forward to operator new / delete,
// and remember the blocks allocated by a thread while that thread has counting switched on.
namespace ArrayAllocationProbe
{
thread_local bool counting = false;
std::atomic<size_t> liveCount{0};
std::mutex mutex;

std::set<void *> &liveBlocks()
{
	static auto *blocks = new std::set<void *>(); // never destroyed: delete[] can run during static destruction
	return *blocks;
}
}

void *operator new[](std::size_t size)
{
	void *ptr = ::operator new(size);
	if (ArrayAllocationProbe::counting)
	{
		std::lock_guard<std::mutex> lock(ArrayAllocationProbe::mutex);
		ArrayAllocationProbe::liveBlocks().insert(ptr);
		ArrayAllocationProbe::liveCount = ArrayAllocationProbe::liveBlocks().size();
	}
	return ptr;
}

void operator delete[](void *ptr) noexcept
{
	if (ptr && ArrayAllocationProbe::liveCount)
	{
		std::lock_guard<std::mutex> lock(ArrayAllocationProbe::mutex);
		ArrayAllocationProbe::liveBlocks().erase(ptr);
		ArrayAllocationProbe::liveCount = ArrayAllocationProbe::liveBlocks().size();
	}
	::operator delete(ptr);
}

BOOST_AUTO_TEST_SUITE(mp4WriterSink_tests)

struct TempFolder
{
	boost::filesystem::path path;

	TempFolder() : path(boost::filesystem::temp_directory_path() / boost::filesystem::unique_path("mp4writer-%%%%-%%%%-%%%%"))
	{
		boost::filesystem::create_directories(path);
	}

	~TempFolder()
	{
		boost::system::error_code ec;
		boost::filesystem::remove_all(path, ec);
	}
};

// Checks <baseFolder>/yyyymmdd/00hh/<ts>.mp4 for mid-month timestamps (12:00 UTC on the 15th),
// so that the local time zone can change the day and the hour but never the month.
void checkRecordingFolderNames(short frameType)
{
	const std::vector<std::pair<uint64_t, std::string>> cases = {
		{1673784000000ULL, "202301"}, // January
		{1686830400000ULL, "202306"}, // June
		{1702641600000ULL, "202312"}  // December
	};

	TempFolder temp;
	for (auto &testCase : cases)
	{
		uint64_t ts = testCase.first;
		std::time_t t = static_cast<std::time_t>(ts / 1000);
		std::tm tm = *std::localtime(&t);
		int day = tm.tm_mday;
		int hour = tm.tm_hour;

		// a new instance per timestamp - it caches the last folder
		Mp4WriterSinkUtils utils;
		uint32_t chunkTime = 1;
		uint32_t syncTime = 10;
		boost::filesystem::path relPath;
		std::string fileName, nextFrameFileName;
		bool syncFlag = false;

		if (frameType == FrameMetadata::FrameType::H264_DATA)
		{
			utils.parseTSH264(ts, chunkTime, syncTime, relPath, fileName, syncFlag, frameType,
				H264Utils::H264_NAL_TYPE_IDR_SLICE, temp.path.string(), nextFrameFileName);
		}
		else
		{
			utils.parseTSJpeg(ts, chunkTime, syncTime, relPath, fileName, syncFlag, temp.path.string(), nextFrameFileName);
		}

		std::string yyyymmdd = testCase.second + utils.format_2(day);
		auto expectedRelPath = boost::filesystem::path(yyyymmdd) / utils.format_hrs(hour);

		BOOST_TEST(relPath.string() == expectedRelPath.string());
		BOOST_TEST(fileName == std::to_string(ts) + ".mp4");
		BOOST_TEST(nextFrameFileName == (temp.path / expectedRelPath / fileName).string());
		BOOST_TEST(boost::filesystem::is_directory(temp.path / expectedRelPath));
	}
}

BOOST_AUTO_TEST_CASE(recording_folder_month_jpeg)
{
	checkRecordingFolderNames(FrameMetadata::FrameType::ENCODED_IMAGE);
}

BOOST_AUTO_TEST_CASE(recording_folder_month_h264)
{
	checkRecordingFolderNames(FrameMetadata::FrameType::H264_DATA);
}

// Recordings made before the month fix sit in folders that are one month low and are not renamed.
// The reader orders files by path, so old and new folders must still sort in time order.
BOOST_AUTO_TEST_CASE(old_and_new_month_folders_read_in_time_order)
{
	const std::string fixture = "data/Mp4_videos/mp4_seek_tests/20220522/0016/1655895162221.mp4";
	TempFolder temp;
	auto root = boost::filesystem::canonical(temp.path);
	std::vector<std::string> expected;

	auto addRecording = [&](const boost::filesystem::path &target)
	{
		boost::filesystem::create_directories(target.parent_path());
		boost::filesystem::copy_file(fixture, target);
		expected.push_back(target.string());
	};

	// old style folders: 15 December 2023 and 10 January 2024, months written as 11 and 00
	addRecording(root / "20231115" / "0012" / "1702641600000.mp4");
	addRecording(root / "20240010" / "0012" / "1704888000000.mp4");

	// later recordings, in the folders the writer creates now: 20 January and 15 February 2024
	for (uint64_t ts : {1705752000000ULL, 1707998400000ULL})
	{
		Mp4WriterSinkUtils utils;
		uint32_t chunkTime = 1;
		uint32_t syncTime = 10;
		boost::filesystem::path relPath;
		std::string fileName, nextFrameFileName;
		bool syncFlag = false;
		utils.parseTSJpeg(ts, chunkTime, syncTime, relPath, fileName, syncFlag, root.string(), nextFrameFileName);
		addRecording(nextFrameFileName);
	}
	BOOST_TEST(boost::filesystem::path(expected[2]).parent_path().parent_path().filename().string().substr(0, 6) == "202401");
	BOOST_TEST(boost::filesystem::path(expected[3]).parent_path().parent_path().filename().string().substr(0, 6) == "202402");

	std::string rootDir = root.string();
	OrderedCacheOfFiles cof(rootDir);
	std::string current;
	BOOST_TEST_REQUIRE(cof.probe(root, current));
	BOOST_TEST_REQUIRE(cof.parseFiles(1702641600000ULL, true, true));

	std::vector<std::string> visited = {current};
	while (visited.size() < expected.size())
	{
		current = cof.getNextFileAfter(current, true);
		visited.push_back(current);
	}
	BOOST_TEST(visited == expected, boost::test_tools::per_element());
	BOOST_CHECK_THROW(cof.getNextFileAfter(current, true), Mp4_Exception);
}

// Steps an H264 Mp4WriterSink on this thread with frames from ./data/h264_data and caller chosen timestamps.
// The data has 231 frames; only the first one carries SPS and PPS.
struct H264WriterStepper
{
	std::vector<std::vector<char>> input;
	boost::shared_ptr<ExternalSourceModule> source;
	boost::shared_ptr<Module> writer;
	std::string pinId;

	H264WriterStepper(const Mp4WriterSinkProps &props)
	{
		for (int i = 0; i <= 230; i++)
		{
			char path[64];
			snprintf(path, sizeof(path), "./data/h264_data/FVDO_Freeway_4cif_%03d.H264", i);
			std::ifstream file(path, std::ios::binary);
			input.emplace_back(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
			BOOST_TEST_REQUIRE(!input.back().empty());
		}

		source = boost::shared_ptr<ExternalSourceModule>(new ExternalSourceModule());
		auto metadata = framemetadata_sp(new H264Metadata(704, 576));
		pinId = source->addOutputPin(metadata);
		writer = boost::shared_ptr<Module>(new Mp4WriterSink(props));
		source->setNext(writer);
		BOOST_TEST_REQUIRE(source->init());
		BOOST_TEST_REQUIRE(writer->init());
	}

	void step(size_t index, uint64_t timestamp, bool countAllocations = false)
	{
		auto &data = input[index % input.size()];
		auto frame = source->makeFrame(data.size(), pinId);
		memcpy(frame->data(), data.data(), data.size());
		frame->timestamp = timestamp;
		frame_container frames;
		frames.insert(make_pair(pinId, frame));
		source->send(frames);

		ArrayAllocationProbe::counting = countAllocations;
		writer->step();
		ArrayAllocationProbe::counting = false;
	}

	void term()
	{
		source->term();
		writer->term();
	}
};

void writeH264(bool readLoop, int sleepSeconds, std::string outFolderPath, int chunkTime = 1)
{
	int width = 704;
	int height = 576;

	std::string inFolderPath = "./data/h264_data/";

	LoggerProps loggerProps;
	loggerProps.logLevel = boost::log::trivial::severity_level::info;
	Logger::setLogLevel(boost::log::trivial::severity_level::info);
	Logger::initLogger(loggerProps);

	auto fileReaderProps = FileReaderModuleProps(inFolderPath, 0, -1);
	fileReaderProps.fps = 24;
	fileReaderProps.readLoop = readLoop;

	auto fileReader = boost::shared_ptr<Module>(new FileReaderModule(fileReaderProps));
	auto h264ImageMetadata = framemetadata_sp(new H264Metadata(width, height));
	fileReader->addOutputPin(h264ImageMetadata);

	auto mp4WriterSinkProps = Mp4WriterSinkProps(chunkTime, 10, 24, outFolderPath);
	mp4WriterSinkProps.logHealth = true;
	mp4WriterSinkProps.logHealthFrequency = 100;
	auto mp4WriterSink = boost::shared_ptr<Module>(new Mp4WriterSink(mp4WriterSinkProps));
	fileReader->setNext(mp4WriterSink);

	// #Dec_27_Review - do manual init, step and use saveorcompare

	boost::shared_ptr<PipeLine> p;
	p = boost::shared_ptr<PipeLine>(new PipeLine("test"));
	p->appendModule(fileReader);

	if (!p->init())
	{
		throw AIPException(AIP_FATAL, "Engine Pipeline init failed. Check IPEngine Logs for more details.");
	}

	LOG_ERROR << "processing folder <" << inFolderPath << ">";
	p->run_all_threaded();

	Test_Utils::sleep_for_seconds(sleepSeconds);

	p->stop();
	p->term();
	p->wait_for_all();
	p.reset();

	Test_Utils::deleteFolder(outFolderPath);
}
void write(std::string inFolderPath, std::string outFolderPath, int width, int height, int chunkTime = 1)
{
	LoggerProps loggerProps;
	loggerProps.logLevel = boost::log::trivial::severity_level::info;
	Logger::setLogLevel(boost::log::trivial::severity_level::info);
	Logger::initLogger(loggerProps);

	auto fileReaderProps = FileReaderModuleProps(inFolderPath, 0, -1);
	fileReaderProps.fps = 24;
	fileReaderProps.readLoop = false;

	auto fileReader = boost::shared_ptr<Module>(new FileReaderModule(fileReaderProps));
	auto encodedImageMetadata = framemetadata_sp(new EncodedImageMetadata(width, height));
	fileReader->addOutputPin(encodedImageMetadata);

	auto mp4WriterSinkProps = Mp4WriterSinkProps(chunkTime, 10, 24, outFolderPath);
	mp4WriterSinkProps.logHealth = true;
	mp4WriterSinkProps.logHealthFrequency = 100;
	auto mp4WriterSink = boost::shared_ptr<Module>(new Mp4WriterSink(mp4WriterSinkProps));
	fileReader->setNext(mp4WriterSink);

	// #Dec_27_Review - do manual init, step and use saveorcompare

	boost::shared_ptr<PipeLine> p;
	p = boost::shared_ptr<PipeLine>(new PipeLine("test"));
	p->appendModule(fileReader);

	if (!p->init())
	{
		throw AIPException(AIP_FATAL, "Engine Pipeline init failed. Check IPEngine Logs for more details.");
	}

	LOG_ERROR << "processing folder <" << inFolderPath << ">";
	p->run_all_threaded();

	Test_Utils::sleep_for_seconds(15);

	p->stop();
	p->term();
	p->wait_for_all();
	p.reset();

	Test_Utils::deleteFolder(outFolderPath);
}

void write_metadata(std::string inFolderPath, std::string outFolderPath, std::string metadataPath, int width, int height, int fps)
{
	LoggerProps loggerProps;
	loggerProps.logLevel = boost::log::trivial::severity_level::info;
	Logger::setLogLevel(boost::log::trivial::severity_level::info);
	Logger::initLogger(loggerProps);

	auto fileReaderProps = FileReaderModuleProps(inFolderPath, 0, -1);
	fileReaderProps.fps = 24;
	fileReaderProps.readLoop = true;

	auto fileReader = boost::shared_ptr<Module>(new FileReaderModule(fileReaderProps));
	auto encodedImageMetadata = framemetadata_sp(new EncodedImageMetadata(width, height));
	fileReader->addOutputPin(encodedImageMetadata);


	auto fileReaderProps2 = FileReaderModuleProps(metadataPath, 0, -1);
	fileReaderProps2.fps = 24;
	fileReaderProps2.readLoop = true;
	auto metadataReader = boost::shared_ptr<Module>(new FileReaderModule(fileReaderProps2));
	auto mp4Metadata = framemetadata_sp(new Mp4VideoMetadata("v_1_0"));
	metadataReader->addOutputPin(mp4Metadata);

	auto readerMuxer = boost::shared_ptr<Module>(new FramesMuxer());
	fileReader->setNext(readerMuxer);
	metadataReader->setNext(readerMuxer);

	auto mp4WriterSinkProps = Mp4WriterSinkProps(1, 10, fileReaderProps.fps, outFolderPath);
	mp4WriterSinkProps.logHealth = true;
	mp4WriterSinkProps.logHealthFrequency = 100;
	auto mp4WriterSink = boost::shared_ptr<Module>(new Mp4WriterSink(mp4WriterSinkProps));
	readerMuxer->setNext(mp4WriterSink);

	// #Dec_27_Review - do manual init, step and use saveorcompare

	boost::shared_ptr<PipeLine> p;
	p = boost::shared_ptr<PipeLine>(new PipeLine("test"));
	p->appendModule(fileReader);
	p->appendModule(metadataReader);

	if (!p->init())
	{
		throw AIPException(AIP_FATAL, "Engine Pipeline init failed. Check IPEngine Logs for more details.");
	}

	LOG_ERROR << "processing folder <" << inFolderPath << ">";
	p->run_all_threaded();

	Test_Utils::sleep_for_seconds(10);

	p->stop();
	p->term();
	p->wait_for_all();
	p.reset();

	Test_Utils::deleteFolder(outFolderPath);
}

void read_write(std::string videoPath, std::string outPath, int width, int height,framemetadata_sp metadata,
	bool recordedTSBasedDTS, bool parseFS = true, int chunkTime = 1)
{
	LoggerProps loggerProps;
	loggerProps.logLevel = boost::log::trivial::severity_level::info;
	Logger::setLogLevel(boost::log::trivial::severity_level::info);
	Logger::initLogger(loggerProps);

	boost::filesystem::path dir(outPath);

	auto mp4ReaderProps = Mp4ReaderSourceProps(videoPath, parseFS,0,true,false,false);
	mp4ReaderProps.logHealth = true;
	mp4ReaderProps.logHealthFrequency = 300;
	auto mp4Reader = boost::shared_ptr<Mp4ReaderSource>(new Mp4ReaderSource(mp4ReaderProps));

	mp4Reader->addOutPutPin(metadata);
	auto mp4Metadata = framemetadata_sp(new Mp4VideoMetadata("v_1"));
	mp4Reader->addOutPutPin(mp4Metadata);

	auto mp4WriterSinkProps = Mp4WriterSinkProps(chunkTime, 1, 30, outPath, recordedTSBasedDTS);
	mp4WriterSinkProps.logHealth = true;
	mp4WriterSinkProps.logHealthFrequency = 300;
	auto mp4WriterSink = boost::shared_ptr<Module>(new Mp4WriterSink(mp4WriterSinkProps));
	mp4Reader->setNext(mp4WriterSink);

	boost::shared_ptr<PipeLine> p;
	p = boost::shared_ptr<PipeLine>(new PipeLine("test"));
	p->appendModule(mp4Reader);

	if (!p->init())
	{
		throw AIPException(AIP_FATAL, "Engine Pipeline init failed. Check IPEngine Logs for more details.");
	}
	p->run_all_threaded();

	std::this_thread::sleep_for(std::chrono::seconds(8));

	p->stop();
	p->term();
	p->wait_for_all();
	p.reset();

	Test_Utils::deleteFolder(outPath);
}

BOOST_AUTO_TEST_CASE(h264_write_does_not_leak_per_frame)
{
	TempFolder temp;
	H264WriterStepper stepper(Mp4WriterSinkProps(60, 10, 24, temp.path.string()));
	size_t index = 0;
	auto stepUntil = [&](size_t end, bool countAllocations)
	{
		for (; index < end; index++)
		{
			stepper.step(index, 1655895162221ULL + index * 40, countAllocations);
		}
	};

	stepUntil(10, false); // opens the file
	stepUntil(100, true);
	size_t liveAfter100 = ArrayAllocationProbe::liveCount;
	stepUntil(500, true); // covers SPS/PPS frames 231 and 462 in the same file
	size_t liveAfter500 = ArrayAllocationProbe::liveCount;
	stepper.term();

	BOOST_TEST(liveAfter500 == liveAfter100);
}

BOOST_AUTO_TEST_CASE(h264_file_change_keeps_all_samples)
{
	TempFolder temp;
	H264WriterStepper stepper(Mp4WriterSinkProps(1, 10, 24, temp.path.string()));
	// 400 ms per frame: every pass over the 231 frames lasts longer than the 1 minute chunk,
	// so each pass starts a new file with its SPS/PPS frame
	for (size_t i = 0; i < 3 * 231; i++)
	{
		stepper.step(i, 1655895162221ULL + i * 400);
	}
	stepper.term();

	std::vector<std::string> files;
	for (boost::filesystem::recursive_directory_iterator it(temp.path), end; it != end; ++it)
	{
		if (it->path().extension() == ".mp4")
		{
			files.push_back(it->path().string());
		}
	}
	BOOST_TEST(files.size() == 3);

	for (auto &file : files)
	{
		struct mp4_demux *demux = nullptr;
		BOOST_TEST_REQUIRE(mp4_demux_open(file.c_str(), &demux) == 0);
		int videoTracks = 0;
		for (int i = 0; i < mp4_demux_get_track_count(demux); i++)
		{
			struct mp4_track_info info;
			BOOST_TEST_REQUIRE(mp4_demux_get_track_info(demux, i, &info) == 0);
			if (info.type == MP4_TRACK_TYPE_VIDEO)
			{
				videoTracks++;
				BOOST_TEST(info.sample_count == 231);
			}
		}
		BOOST_TEST(videoTracks == 1);
		mp4_demux_close(demux);
	}
}

BOOST_AUTO_TEST_CASE(jpg_rgb_24_to_mp4v)
{
	int width = 1280;
	int height = 720;

	std::string inFolderPath = "./data/re3_filtered";
	std::string outFolderPath = "./data/testOutput/mp4_videos/rgb_24bpp/";

	write(inFolderPath, outFolderPath, width, height);
}

BOOST_AUTO_TEST_CASE(jpg_mono_8_to_mp4v)
{
	int width = 1280;
	int height = 720;

	std::string inFolderPath = "./data/re3_filtered_mono";
	std::string outFolderPath = "./data/testOutput/mp4_videos/mono_8bpp/";

	write(inFolderPath, outFolderPath, width, height);
}

BOOST_AUTO_TEST_CASE(jpg_mono_8_to_mp4v_metadata)
{
	int width = 1280;
	int height = 720;

	std::string inFolderPath = "./data/re3_filtered_mono";
	std::string outFolderPath = "./data/testOutput/mp4_videos/mono_metadata_video/";
	std::string metadataPath = "./data/Metadata/";

	write_metadata(inFolderPath, outFolderPath, metadataPath, width, height, 30);
}

BOOST_AUTO_TEST_CASE(jpeg_metadata)
{
	/* metadata, RGB, 24bpp, 960x480 */
	int width = 1280;
	int height = 720;
	int fps = 100;

	std::string inFolderPath = "./data/re3_filtered";
	std::string outFolderPath = "./data/testOutput/mp4_videos/rgb_metadata_video";
	std::string metadataPath = "./data/Metadata/";

	write_metadata(inFolderPath, outFolderPath, metadataPath, width, height, fps);
}

BOOST_AUTO_TEST_CASE(setgetprops_jpeg)
{
	int width = 1280;
	int height = 720;

	std::string inFolderPath = "./data/re3_filtered_mono";
	std::string outFolderPath = "./data/testOutput/mp4_videos/mono_8bpp/prop1";
	std::string changedOutFolderPath = "./data/testOutput/mp4_videos/mono_8bpp/prop2";

	LoggerProps loggerProps;
	loggerProps.logLevel = boost::log::trivial::severity_level::info;
	Logger::setLogLevel(boost::log::trivial::severity_level::info);
	Logger::initLogger(loggerProps);

	auto fileReaderProps = FileReaderModuleProps(inFolderPath, 0, -1);
	fileReaderProps.fps = 30;
	fileReaderProps.readLoop = true;

	auto fileReader = boost::shared_ptr<Module>(new FileReaderModule(fileReaderProps));
	auto encodedImageMetadata = framemetadata_sp(new EncodedImageMetadata(width, height));
	fileReader->addOutputPin(encodedImageMetadata);

	auto mp4WriterSinkProps = Mp4WriterSinkProps(1, 10, 30, outFolderPath);
	mp4WriterSinkProps.logHealth = true;
	mp4WriterSinkProps.logHealthFrequency = 100;
	auto mp4WriterSink = boost::shared_ptr<Mp4WriterSink>(new Mp4WriterSink(mp4WriterSinkProps));
	fileReader->setNext(mp4WriterSink);

	boost::shared_ptr<PipeLine> p;
	p = boost::shared_ptr<PipeLine>(new PipeLine("test"));
	p->appendModule(fileReader);

	if (!p->init())
	{
		throw AIPException(AIP_FATAL, "Engine Pipeline init failed. Check IPEngine Logs for more details.");
	}

	LOG_ERROR << "processing folder <" << inFolderPath << ">";
	p->run_all_threaded();

	Test_Utils::sleep_for_seconds(10);

	Mp4WriterSinkProps propschange = mp4WriterSink->getProps();
	propschange.chunkTime = 2;
	propschange.baseFolder = changedOutFolderPath;
	mp4WriterSink->setProps(propschange);

	Test_Utils::sleep_for_seconds(10);

	p->stop();
	p->term();
	p->wait_for_all();
	p.reset();

	Test_Utils::deleteFolder(outFolderPath);
	Test_Utils::deleteFolder(changedOutFolderPath);
}

BOOST_AUTO_TEST_CASE(h264_to_mp4v)
{
	std::string outFolderPath = "./data/testOutput/mp4_videos/h264_videos/";
	writeH264(false, 10, outFolderPath);
}

BOOST_AUTO_TEST_CASE(h264_to_mp4v_chunking)
{
	std::string outFolderPath = "./data/testOutput/mp4_videos/h264_videos/";
	writeH264(true, 30, outFolderPath);
}

BOOST_AUTO_TEST_CASE(h264_metadata, *boost::unit_test::disabled())
{
	int width = 704;
	int height = 576;

	std::string inFolderPath = "./data/h264_data/";
	std::string outFolderPath = "./data/testOutput/mp4_videos/h264_metadata/";
	std::string metadataPath = "./data/Metadata/";

	LoggerProps loggerProps;
	loggerProps.logLevel = boost::log::trivial::severity_level::info;
	Logger::setLogLevel(boost::log::trivial::severity_level::info);
	Logger::initLogger(loggerProps);

	auto fileReaderProps = FileReaderModuleProps(inFolderPath, 0, -1);
	fileReaderProps.fps = 24;
	fileReaderProps.readLoop = false;

	auto fileReader = boost::shared_ptr<Module>(new FileReaderModule(fileReaderProps));
	auto encodedImageMetadata = framemetadata_sp(new H264Metadata(width, height));
	fileReader->addOutputPin(encodedImageMetadata);


	auto fileReaderProps2 = FileReaderModuleProps(metadataPath, 0, -1);
	fileReaderProps2.fps = 24;
	fileReaderProps2.readLoop = true;
	auto metadataReader = boost::shared_ptr<Module>(new FileReaderModule(fileReaderProps2));
	auto mp4Metadata = framemetadata_sp(new Mp4VideoMetadata("v_1_0"));
	metadataReader->addOutputPin(mp4Metadata);

	auto readerMuxer = boost::shared_ptr<Module>(new FramesMuxer());
	fileReader->setNext(readerMuxer);
	metadataReader->setNext(readerMuxer);

	auto mp4WriterSinkProps = Mp4WriterSinkProps(1, 10, fileReaderProps.fps, outFolderPath);
	mp4WriterSinkProps.logHealth = true;
	mp4WriterSinkProps.logHealthFrequency = 100;
	auto mp4WriterSink = boost::shared_ptr<Module>(new Mp4WriterSink(mp4WriterSinkProps));
	readerMuxer->setNext(mp4WriterSink);

	// #Dec_27_Review - do manual init, step and use saveorcompare

	boost::shared_ptr<PipeLine> p;
	p = boost::shared_ptr<PipeLine>(new PipeLine("test"));
	p->appendModule(fileReader);
	p->appendModule(metadataReader);

	if (!p->init())
	{
		throw AIPException(AIP_FATAL, "Engine Pipeline init failed. Check IPEngine Logs for more details.");
	}

	LOG_ERROR << "processing folder <" << inFolderPath << ">";
	p->run_all_threaded();

	Test_Utils::sleep_for_seconds(10);

	p->stop();
	p->term();
	p->wait_for_all();
	p.reset();

	Test_Utils::deleteFolder(outFolderPath);
}

BOOST_AUTO_TEST_CASE(parsenalu)
{
	int width = 640;
	int height = 360;
	
	std::string inFolderPath = "./data/h264_frames/Raw_YUV420_640x360_????.h264";

	auto fileReaderProps = FileReaderModuleProps(inFolderPath, 0, -1);
	fileReaderProps.fps = 24;
	fileReaderProps.readLoop = false;

	auto fileReader = boost::shared_ptr<Module>(new FileReaderModule(fileReaderProps));

	auto h264ImageMetadata = framemetadata_sp(new H264Metadata(width, height));
	fileReader->addOutputPin(h264ImageMetadata);
	
	auto sink = boost::shared_ptr<ExternalSinkModule>(new ExternalSinkModule());
	fileReader->setNext(sink);

	BOOST_TEST(fileReader->init());
	BOOST_TEST(sink->init());

	fileReader->play(true);

	for (int f = 0; f < 31; f++)
	{
		fileReader->step();
		auto frames = sink->pop();
		auto frame = Module::getFrameByType(frames, FrameMetadata::FrameType::H264_DATA);
		auto mFrameBuffer = const_buffer(frame->data(), frame->size());
		auto ret = H264Utils::parseNalu(mFrameBuffer);
		const_buffer spsBuff, ppsBuff;
		short typeFound;
		tie(typeFound, spsBuff, ppsBuff) = ret;
		auto spsBuffer = static_cast<const char*>(spsBuff.data());
		auto ppsBuffer = static_cast<const char*>(ppsBuff.data());
		
		std::cout << "frame " << f << std::endl;
		if(f==0)
		{
			BOOST_TEST(typeFound == 5);
			BOOST_TEST(spsBuffer[0] == 0x67);
			BOOST_TEST(ppsBuffer[0] == 0x68);
			//here test for sps and pps using 67 and 68 and sizes
		}
		else if (f == 30)
		{
			BOOST_TEST(typeFound == 5);
			BOOST_TEST(spsBuffer == nullptr);
			BOOST_TEST(ppsBuffer == nullptr);
			BOOST_TEST(spsBuff.size() == 0);
			BOOST_TEST(ppsBuff.size() == 0);
			//here test for missing sps and pps using NULL (data) 0 (size)
		}
		else {
			BOOST_TEST(typeFound == 0);
			BOOST_TEST(spsBuffer == nullptr);
			BOOST_TEST(ppsBuffer == nullptr);
			BOOST_TEST(spsBuff.size() == 0);
			BOOST_TEST(ppsBuff.size() == 0);
			//here test for missing sps and pps using NULL (data) 0 (size)
		}
	}
	
}

BOOST_AUTO_TEST_CASE(setgetprops_h264)
{
	int width = 704;
	int height = 576;

	std::string inFolderPath = "./data/h264_data";
	std::string outFolderPath = "./data/testOutput/mp4_videos/props/prop1";
	std::string changedOutFolderPath = "./data/testOutput/mp4_videos/props/prop2";

	LoggerProps loggerProps;
	loggerProps.logLevel = boost::log::trivial::severity_level::info;
	Logger::setLogLevel(boost::log::trivial::severity_level::info);
	Logger::initLogger(loggerProps);

	auto fileReaderProps = FileReaderModuleProps(inFolderPath, 0, -1);
	fileReaderProps.fps = 30;
	fileReaderProps.readLoop = true;

	auto fileReader = boost::shared_ptr<Module>(new FileReaderModule(fileReaderProps));
	auto h264ImageMetadata = framemetadata_sp(new H264Metadata(width, height));
	fileReader->addOutputPin(h264ImageMetadata);

	auto mp4WriterSinkProps = Mp4WriterSinkProps(1, 10, 30, outFolderPath);
	mp4WriterSinkProps.logHealth = true;
	mp4WriterSinkProps.logHealthFrequency = 100;
	auto mp4WriterSink = boost::shared_ptr<Mp4WriterSink>(new Mp4WriterSink(mp4WriterSinkProps));
	fileReader->setNext(mp4WriterSink);

	boost::shared_ptr<PipeLine> p;
	p = boost::shared_ptr<PipeLine>(new PipeLine("test"));
	p->appendModule(fileReader);

	if (!p->init())
	{
		throw AIPException(AIP_FATAL, "Engine Pipeline init failed. Check IPEngine Logs for more details.");
	}

	LOG_ERROR << "processing folder <" << inFolderPath << ">";
	p->run_all_threaded();

	Test_Utils::sleep_for_seconds(20);
	
	Mp4WriterSinkProps propschange = mp4WriterSink->getProps();
	propschange.chunkTime = 2;
	propschange.baseFolder = changedOutFolderPath;
	mp4WriterSink->setProps(propschange);

	Test_Utils::sleep_for_seconds(20);
	
	p->stop();
	p->term();
	p->wait_for_all();
	p.reset();

	Test_Utils::deleteFolder(outFolderPath);
	Test_Utils::deleteFolder(changedOutFolderPath);
}

BOOST_AUTO_TEST_CASE(single_file_given_name_jpeg)
{
	// custom name is only supported while writing to single video file (chunktime = UINT32_MAX).
	int width = 1280;
	int height = 720;

	std::string inFolderPath = "./data/re3_filtered_mono";
	std::string outFolderPath = "./data/testOutput/mp4_videos/apra.mp4";

	write(inFolderPath, outFolderPath, width, height, UINT32_MAX);
}

BOOST_AUTO_TEST_CASE(single_file_given_name_h264)
{
	// custom name is only supported while writing to single video file (chunktime = UINT32_MAX).
	std::string outFolderPath = "./data/testOutput/mp4_videos/h264_videos/apraH264.mp4";

	writeH264(true,10,outFolderPath, UINT32_MAX);
}

BOOST_AUTO_TEST_CASE(write_mp4video_h264_step)
{
	std::string inFolderPath = "./data/h264_data";
	std::string metadataPath = "./data/Metadata/";
	std::string outPath = "data/testOutput/mp4_videos/h264/step/stepvideo.mp4";
	int width = 704;
	int height = 576;

	LoggerProps loggerProps;
	loggerProps.logLevel = boost::log::trivial::severity_level::info;
	Logger::setLogLevel(boost::log::trivial::severity_level::info);
	Logger::initLogger(loggerProps);

	auto fileReaderProps = FileReaderModuleProps(inFolderPath, 0, -1);
	fileReaderProps.fps = 24;
	fileReaderProps.readLoop = false;

	auto fileReader = boost::shared_ptr<Module>(new FileReaderModule(fileReaderProps));
	auto h264ImageMetadata = framemetadata_sp(new H264Metadata(width, height));
	fileReader->addOutputPin(h264ImageMetadata);

	auto mp4WriterSinkProps = Mp4WriterSinkProps(UINT32_MAX, 10, 100, outPath);
	mp4WriterSinkProps.logHealth = true;
	mp4WriterSinkProps.logHealthFrequency = 100;
	auto mp4WriterSink = boost::shared_ptr<Module>(new Mp4WriterSink(mp4WriterSinkProps));
	fileReader->setNext(mp4WriterSink);

	fileReader->play(true);

	BOOST_TEST(fileReader->init());
	BOOST_TEST(mp4WriterSink->init());

	for (int i = 0; i < 230; i++)
	{
		fileReader->step();
		mp4WriterSink->step();
	}
	fileReader->term();
	mp4WriterSink->term();
	boost::filesystem::path mp4fileName = "data/testOutput/mp4_videos/h264/step/stepvideo.mp4";
	auto fileSize = boost::filesystem::file_size(mp4fileName);
	//checking the size of mp4 file
	BOOST_TEST(fileSize, 4270314);

	Test_Utils::deleteFolder(mp4fileName.string());

}

BOOST_AUTO_TEST_CASE(write_mp4video_metadata_h264_step)
{
	std::string videoMetadata =  "aprapipes";
	std::string inFolderPath = "./data/h264_data";
	std::string outPath = "data/testOutput/mp4_videos/h264_metadata/step/stepvideo.mp4";
	int width = 704;
	int height = 576;

	LoggerProps loggerProps;
	loggerProps.logLevel = boost::log::trivial::severity_level::info;
	Logger::setLogLevel(boost::log::trivial::severity_level::info);
	Logger::initLogger(loggerProps);

	auto fileReaderProps = FileReaderModuleProps(inFolderPath, 0, -1);
	fileReaderProps.fps = 24;
	fileReaderProps.readLoop = true;

	auto fileReader = boost::shared_ptr<Module>(new FileReaderModule(fileReaderProps));
	auto encodedImageMetadata = framemetadata_sp(new H264Metadata(width, height));
	fileReader->addOutputPin(encodedImageMetadata);


	auto metadataSource = boost::shared_ptr<ExternalSourceModule>(new ExternalSourceModule());
	
	auto mp4Metadata = framemetadata_sp(new Mp4VideoMetadata("v_1_0"));
	auto metadataPinId = metadataSource->addOutputPin(mp4Metadata);

	FramesMuxerProps muxerProps;
	muxerProps.strategy = FramesMuxerProps::MAX_DELAY_ANY;
	muxerProps.maxDelay = 0;
	auto readerMuxer = boost::shared_ptr<Module>(new FramesMuxer(muxerProps));
	fileReader->setNext(readerMuxer);
	metadataSource->setNext(readerMuxer);

	auto mp4WriterSinkProps = Mp4WriterSinkProps(UINT32_MAX, 10, fileReaderProps.fps, outPath);
	mp4WriterSinkProps.logHealth = true;
	mp4WriterSinkProps.logHealthFrequency = 100;
	auto mp4WriterSink = boost::shared_ptr<Module>(new Mp4WriterSink(mp4WriterSinkProps));
	readerMuxer->setNext(mp4WriterSink);

	fileReader->play(true);

	BOOST_TEST(fileReader->init());
	BOOST_TEST(metadataSource->init());
	BOOST_TEST(readerMuxer->init());
	BOOST_TEST(mp4WriterSink->init());
	for (int i = 0; i < 230; i++)
	{
		fileReader->step();
		auto metaFrame = metadataSource->makeFrame(0, metadataPinId);
		if (i % 6 == 0)
		{
			//write metadata to only every 6th frame . For every other frame the metadata size will be 0. All the 230 frames with 230 entries for metadata as well
			metaFrame = metadataSource->makeFrame(videoMetadata.size(), metadataPinId);
			memcpy(metaFrame->data(), videoMetadata.data(), videoMetadata.size());
		}
		//writing the current timestamp to the file .
		std::chrono::time_point<std::chrono::system_clock> t = std::chrono::system_clock::now();
		auto dur = std::chrono::duration_cast<std::chrono::milliseconds>(t.time_since_epoch());
		metaFrame->timestamp = dur.count();
		frame_container frames;
		frames.insert(make_pair(metadataPinId, metaFrame));
		metadataSource->send(frames);
		readerMuxer->step();
		readerMuxer->step();
		mp4WriterSink->step();
	}
	fileReader->term();
	metadataSource->term();
	readerMuxer->term();
	mp4WriterSink->term();
	boost::filesystem::path mp4FileName = "data/testOutput/mp4_videos/h264_metadata/step/stepvideo.mp4";
	auto fileSize = boost::filesystem::file_size(mp4FileName);
	BOOST_TEST(fileSize == 4270665);

	Test_Utils::deleteFolder(mp4FileName.string());
}
BOOST_AUTO_TEST_SUITE_END()
