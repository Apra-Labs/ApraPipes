#include <boost/test/unit_test.hpp>
#include <boost/filesystem.hpp>

#include <boost/multi_index_container.hpp>
#include <boost/multi_index/ordered_index.hpp>
#include <boost/multi_index/identity.hpp>
#include <boost/multi_index/member.hpp>

#include "Logger.h"
#include "OrderedCacheOfFiles.h"
#include "AIPExceptions.h"
#include <atomic>
#include <chrono>
#include <fstream>
#include <functional>
#include <thread>

BOOST_AUTO_TEST_SUITE(ordered_file_cache)

struct LoggerSetup
{
	LoggerSetup()
	{
		LoggerProps loggerProps;
		loggerProps.logLevel = boost::log::trivial::severity_level::info;
		Logger::setLogLevel(boost::log::trivial::severity_level::info);
		Logger::initLogger(loggerProps);
	}

	~LoggerSetup()
	{
	}
};

struct DiskFiles	
{
	std::map<uint64_t, std::string> files =
	{
		{1655895162221, "data/Mp4_videos/mp4_seek_tests/20220522/0016/1655895162221.mp4"},
		{1655895288956, "data/Mp4_videos/mp4_seek_tests/20220522/0016/1655895288956.mp4"},
		{1655919060000, "data/Mp4_videos/mp4_seek_tests/20220522/0023/1655919060000.mp4"},
		{1655926320000, "data/Mp4_videos/mp4_seek_tests/20220523/0001/1655926320000.mp4"}

	};

	/* sts -> duration (msec) [imprecise] */
	std::map<uint64_t, uint64_t> fileDurations =
	{
		{1655895162221, 4000},
		{1655895288956, 10005},
		{1655919060000, 22000},
		{1655926320000, 60000}

	};
};

/* -----------Functionality Tests---------------- */

BOOST_AUTO_TEST_CASE(fsParseExactMatch)
{
	LoggerSetup setup;
	DiskFiles diskFiles;
	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 100, 100, 1000);
	cof.parseFiles(102, true);
	std::string fileName;
	// check the map
	bool direction = true;
	for (auto it = diskFiles.files.begin(); it != diskFiles.files.end(); ++it)
	{
		auto timestamp = it->first;
		auto isFilefound = cof.getFileFromCache(timestamp, direction, fileName);
		BOOST_TEST(isFilefound);
		LOG_INFO << "Checking: fsParseExactMatch" << it->second << "<>" << fileName;
		BOOST_TEST(boost::filesystem::equivalent(boost::filesystem::path(it->second), boost::filesystem::path(fileName)));
	}
	// reverse 
	direction = false;
	for (auto it = diskFiles.files.begin(); it != diskFiles.files.end(); ++it)
	{
		auto timestamp = it->first;
		auto isFilefound = cof.getFileFromCache(timestamp, direction, fileName);
		BOOST_TEST(isFilefound);
		LOG_INFO << "Checking: fsParseExactMatch" << it->second << "<>" << fileName;
		BOOST_TEST(boost::filesystem::equivalent(boost::filesystem::path(it->second), boost::filesystem::path(fileName)));
	}
}

BOOST_AUTO_TEST_CASE(fwdBasic_FileOpen_QueryHole)
{
	LoggerSetup setup;
	DiskFiles diskFiles;
	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 100, 100, 1000);
	cof.parseFiles(102, true);
	std::string fileName;

	// check the map
	bool direction = true;
	for (auto it = diskFiles.files.begin(); it != diskFiles.files.end(); ++it)
	{
		auto ts = it->first + diskFiles.fileDurations[it->first] + 5;
		auto isFileFound = cof.getFileFromCache(ts, direction, fileName);
		if (isFileFound)
		{
			BOOST_TEST(isFileFound);
			auto nextDiskFile = it;
			nextDiskFile++;
			LOG_INFO << "Checking bwdBasicOpen_NoCacheUse: ts " << it->first << "> " << fileName << "<>" << nextDiskFile->second;
			BOOST_TEST(boost::filesystem::equivalent(boost::filesystem::path(fileName), boost::filesystem::path(nextDiskFile->second)));
		}
		else
		{
			BOOST_TEST(fileName == "");
		}
	}


}

BOOST_AUTO_TEST_CASE(bwd_BasicFileOpen_QueryHole)
{
	LoggerSetup setup;
	DiskFiles diskFiles;
	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 100, 100, 1000);
	cof.parseFiles(102, true);
	std::string fileName;
	// check the map
	bool direction = false;
	for (auto it = diskFiles.files.begin(); it != diskFiles.files.end(); ++it)
	{
		auto ts = it->first + diskFiles.fileDurations[it->first];

		auto isFileFound = cof.getFileFromCache(ts, direction, fileName);
		BOOST_TEST(isFileFound);
		LOG_INFO << "Checking bwdBasicOpen_NoCacheUse: ts " << it->first << "> " << fileName << "<>" << it->second;
		BOOST_TEST(boost::filesystem::equivalent(boost::filesystem::path(fileName), boost::filesystem::path(it->second)));

	}
}

BOOST_AUTO_TEST_CASE(biDirectional_BasicFileOpen_QueryMidFile)
{
	LoggerSetup setup;
	DiskFiles diskFiles;
	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 100, 100, 1000);
	cof.parseFiles(102, true);
	std::string fileName;
	// check the map
	bool direction = true;
	for (auto it = diskFiles.files.begin(); it != diskFiles.files.end(); ++it)
	{
		// As the queryTS is present in the file , getFileFromCache() will give the actual fileName and return true.
		auto ts = it->first + diskFiles.fileDurations[it->first] - 1200;
		auto isFileFound = cof.getFileFromCache(ts, direction, fileName);
		BOOST_TEST(isFileFound);
		LOG_INFO << "Checking bwdBasicOpen_NoCacheUse: ts " << it->first << "> " << fileName << "<>" << it->second;
		BOOST_TEST(boost::filesystem::equivalent(boost::filesystem::path(fileName), boost::filesystem::path(it->second)));
	}

	direction = false;
	for (auto it = diskFiles.files.begin(); it != diskFiles.files.end(); ++it)
	{
		auto ts = it->first + diskFiles.fileDurations[it->first] - 1200;
		auto isFileFound = cof.getFileFromCache(ts, direction, fileName);
		BOOST_TEST(isFileFound);
		LOG_INFO << "Checking bwdBasicOpen_NoCacheUse: ts " << it->first << "> " << fileName << "<>" << it->second;
		BOOST_TEST(boost::filesystem::equivalent(boost::filesystem::path(fileName), boost::filesystem::path(it->second)));
	}
}


BOOST_AUTO_TEST_CASE(random_seek_fwd_queryBeforeCache)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 100, 100, 100);
	uint64_t skipMsecs = 0;
	// parse all files
	cof.parseFiles(102, true);
	// beyond EOF
	auto timeStamp = 1655895162221 - 10000;
	bool direction = true;
	std::string fileName;
	//EOF returns empty string for the fileName and isFilePresent becomes false
	auto isFilePresent = cof.getRandomSeekFile(timeStamp, direction, skipMsecs, fileName);

	BOOST_TEST(skipMsecs == 0);
	BOOST_TEST(isFilePresent);
	BOOST_TEST(boost::filesystem::equivalent(diskFiles.files[1655895162221], fileName));
}

/* ----------End Of Files Detection Tests----------- */
BOOST_AUTO_TEST_CASE(fwdEOFDetection)
{
	LoggerSetup setup;
	DiskFiles diskFiles;
	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 100, 100, 1000);
	cof.parseFiles(102, true);
	// check the map
	bool direction = true;

	auto diskFileIter = diskFiles.files.begin();
	auto currentFile = boost::filesystem::canonical(diskFileIter->second).string();
	try
	{
		while (true)
		{

			currentFile = cof.getNextFileAfter(currentFile, direction);
			++diskFileIter;
			BOOST_TEST(boost::filesystem::equivalent(boost::filesystem::path(currentFile), boost::filesystem::path(diskFileIter->second)));
		}
	}
	catch (AIP_Exception& exception)
	{
		BOOST_TEST(exception.getCode() == MP4_OCOF_END);
	}
	catch (...)
	{
		BOOST_TEST(false);
	}
}

BOOST_AUTO_TEST_CASE(bwdEOFDetection_getNextFileAfter)
{
	LoggerSetup setup;
	DiskFiles diskFiles;
	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 100, 100, 1000);
	cof.parseFiles(102, true);
	// check the map
	bool direction = false;

	auto diskFileIter = diskFiles.files.rbegin();
	auto currentFile = boost::filesystem::canonical(diskFileIter->second).string();
	try
	{
		while (true)
		{

			currentFile = cof.getNextFileAfter(currentFile, direction);
			++diskFileIter;
			BOOST_TEST(boost::filesystem::equivalent(boost::filesystem::path(currentFile), boost::filesystem::path(diskFileIter->second)));
		}
	}
	catch (AIP_Exception& exception)
	{
		BOOST_TEST(exception.getCode() == MP4_OCOF_END);
	}
}

// skipVideoFile = 
// skipMsecs = ts - start_ts of skipVideoFile
// return 1 - if success 
// return 0 - if fails
// return -1 -> EOF -> catch(..) => return -1

BOOST_AUTO_TEST_CASE(random_seek_fwd_query_mid_file)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 2, 100, 1000);
	bool direction = true;
	cof.parseFiles(102, direction);
	uint64_t skipMsecs = 0;
	auto iter = diskFiles.files.begin();
	++iter;
	auto timeStamp = iter->first + 200;
	std::string fileName;
	auto ret = cof.getRandomSeekFile(timeStamp, direction, skipMsecs, fileName);
	BOOST_TEST(boost::filesystem::equivalent(iter->second, fileName));
	BOOST_TEST(ret);
}

BOOST_AUTO_TEST_CASE(random_seek_bwd_query_mid_file)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 2, 100, 1000);
	bool direction = false;
	cof.parseFiles(102, true);
	uint64_t skipMsecs = 0;
	std::string fileName;

	auto iter = diskFiles.files.begin();
	++iter;
	auto timeStamp = iter->first + 200;

	auto ret = cof.getRandomSeekFile(timeStamp, direction, skipMsecs, fileName);

	BOOST_TEST(boost::filesystem::equivalent(iter->second, fileName));
	BOOST_TEST(ret);
}

BOOST_AUTO_TEST_CASE(random_seek_bwd_queryhole)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 100, 100, 1000);
	cof.parseFiles(102, true);
	uint64_t skipMsecs = 0;
	auto timeStamp = diskFiles.fileDurations.begin()->first + diskFiles.fileDurations.begin()->second + 300;
	bool direction = false;
	std::string fileName;
	auto ret = cof.getRandomSeekFile(timeStamp, direction, skipMsecs, fileName);
	BOOST_TEST(skipMsecs == 0);
	BOOST_TEST(ret);
	BOOST_TEST(boost::filesystem::equivalent(fileName, diskFiles.files.begin()->second));
}

BOOST_AUTO_TEST_CASE(random_seek_fwd_EOC)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 2, 100, 1000);
	cof.parseFiles(102, true); // only first two files are now in cache
	uint64_t skipMsecs = 0;

	// ts of third
	uint64_t timeStamp = 1655895288956 + 25000;
	bool direction = true;
	std::string fileName;

	auto isFileInCache = cof.getFileFromCache(timeStamp, direction, fileName);
	BOOST_TEST(!isFileInCache);

	auto isFilePresent = cof.getRandomSeekFile(timeStamp, direction, skipMsecs, fileName);
	BOOST_TEST(isFilePresent);
}

BOOST_AUTO_TEST_CASE(random_seek_fwd_EOC_green)
{
	// green => cache has [3,4] - seek happens in file [1,2]
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();

	OrderedCacheOfFiles cof(dir, 2, 100, 1000);
	// last one files in cache
	bool direction = true;
	cof.parseFiles(1655919060000, direction);

	// skip is in middle of second file
	uint64_t skipTS = 1655895288956 + 2000;
	std::string fileName;
	uint64_t skipMsecs;

	auto isFilePresent = cof.getRandomSeekFile(skipTS, direction, skipMsecs, fileName);
	BOOST_TEST(boost::filesystem::equivalent(fileName, diskFiles.files[1655895288956]));
	BOOST_TEST(skipMsecs == 2000);
}

BOOST_AUTO_TEST_CASE(random_seek_bwd_EOC_green)
{
	// green => cache has files [1,2] - seek happens in file [3,4]
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();

	OrderedCacheOfFiles cof(dir, 2, 100, 1000);
	// first files in cache
	bool direction = false;
	bool includeExactMatch = true;
	cof.parseFiles(1655895288956, direction, includeExactMatch);

	// skip is in middle of third file
	uint64_t skipTS = 1655919060000 + 2000;
	std::string fileName;
	uint64_t skipMsecs;

	auto isFilePresent = cof.getRandomSeekFile(skipTS, direction, skipMsecs, fileName);
	BOOST_TEST(boost::filesystem::equivalent(fileName, diskFiles.files[1655919060000]));
	BOOST_TEST(skipMsecs == 2000);
}

BOOST_AUTO_TEST_CASE(random_seek_bwd_EOC)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 2, 3, 3);
	cof.parseFiles(102, true);
	uint64_t skipMsecs = 0;
	auto timeStamp = 1655895162221 + 100;
	bool direction = false;
	std::string fileName;

	cof.parseFiles(1655919060000 - 1, true);

	auto isFileInCache = cof.getFileFromCache(timeStamp, direction, fileName);
	BOOST_TEST(!isFileInCache);

	auto isFilePresent = cof.getRandomSeekFile(timeStamp, direction, skipMsecs, fileName);
	BOOST_TEST(isFilePresent);
}

BOOST_AUTO_TEST_CASE(random_seek_bwd_EOF)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 3, 100, 1000);
	cof.parseFiles(102, true);
	uint64_t skipMsecs = 0;
	auto timeStamp = diskFiles.fileDurations.begin()->first - 1000;
	bool direction = false;
	std::string fileName;
	//EOF returns empty string for the fileName and isFilePresent becomes false
	auto isFilePresent = cof.getRandomSeekFile(timeStamp, direction, skipMsecs, fileName);

	BOOST_TEST(skipMsecs == 0);
	BOOST_TEST(!isFilePresent);
	BOOST_TEST(fileName == "");
}

BOOST_AUTO_TEST_CASE(random_seek_fwd_EOF)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	OrderedCacheOfFiles cof(dir, 100, 100, 100);
	uint64_t skipMsecs = 0;
	// parse all files
	cof.parseFiles(102, true);
	// beyond EOF
	auto timeStamp = 1655926320000 + 90000;
	bool direction = true;
	std::string fileName;
	//EOF returns empty string for the fileName and isFilePresent becomes false
	auto isFilePresent = cof.getRandomSeekFile(timeStamp, direction, skipMsecs, fileName);

	BOOST_TEST(skipMsecs == 0);
	BOOST_TEST(!isFilePresent);
	BOOST_TEST(fileName == "");
}

BOOST_AUTO_TEST_CASE(dropstrategy_fwd)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	uint32_t cacheSize = 2;
	uint32_t lowerWaterMark = 3;
	uint32_t upperWaterMark = 3;

	OrderedCacheOfFiles cof(dir, cacheSize, lowerWaterMark, upperWaterMark);

	cof.parseFiles(102, true);
	bool direction = true;
	std::string fileName;
	std::string secondFileNameBeforeDeleting;
	std::string secondFileNameAfterDeleting;
	cof.getFileFromCache(0, direction, secondFileNameBeforeDeleting);

	cof.parseFiles(1655919060000 - 100, true);

	cof.getFileFromCache(0, direction, secondFileNameAfterDeleting);

	BOOST_TEST(secondFileNameBeforeDeleting != secondFileNameAfterDeleting);

	auto videoCacheSize = cof.getCacheSize();

	BOOST_TEST(videoCacheSize == 2);
}

BOOST_AUTO_TEST_CASE(dropstrategy_bwd)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	uint32_t cacheSize = 2;
	uint32_t lowerWaterMark = 3;
	uint32_t upperWaterMark = 3;

	OrderedCacheOfFiles cof(dir, cacheSize, lowerWaterMark, upperWaterMark);

	cof.parseFiles(102, true);
	bool direction = true;
	std::string fileName;
	std::string secondFileNameBeforeDeleting;
	std::string secondFileNameAfterDeleting;
	cof.getFileFromCache(0, direction, secondFileNameBeforeDeleting);

	auto videoCacheSize = cof.getCacheSize();

	BOOST_TEST(videoCacheSize == 2);

	cof.parseFiles(1655919060000 - 100, true);

	cof.getFileFromCache(0, direction, secondFileNameAfterDeleting);

	BOOST_TEST(secondFileNameBeforeDeleting != secondFileNameAfterDeleting);

	cof.parseFiles(UINT64_MAX, false);

	std::string firstFileNameAfterDeletingInBwd;
	cof.getFileFromCache(UINT64_MAX, false, firstFileNameAfterDeletingInBwd);

	videoCacheSize = cof.getCacheSize();

	BOOST_TEST(videoCacheSize == 2);

	BOOST_TEST(boost::filesystem::equivalent(firstFileNameAfterDeletingInBwd, secondFileNameBeforeDeleting));
}

BOOST_AUTO_TEST_CASE(skipTS_exact_match_with_fileName)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	uint32_t cacheSize = 2;
	uint32_t lowerWaterMark = 3;
	uint32_t upperWaterMark = 3;
	std::string fileName;

	OrderedCacheOfFiles cof(dir, cacheSize, lowerWaterMark, upperWaterMark);
	uint64_t skipMsecs = 0;

	// 3rd and 4th file will come in cache
	cof.parseFiles(1655919060000 - 100, true);

	auto isFilePresent = cof.getRandomSeekFile(diskFiles.files.begin()->first, true, skipMsecs, fileName);
	BOOST_TEST(isFilePresent);
	BOOST_TEST(boost::filesystem::equivalent(fileName, diskFiles.files.begin()->second));
}

BOOST_AUTO_TEST_CASE(get_start_end)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	uint32_t cacheSize = 8;
	uint32_t lowerWaterMark = 10;
	uint32_t upperWaterMark = 20;
	std::string fileName;

	OrderedCacheOfFiles cof(dir, cacheSize, lowerWaterMark, upperWaterMark);
	cof.parseFiles(0, true);

	std::string videoFile = dir + "/20220522/0016/1655895288956.mp4";
	uint64_t start_ts, end_ts;
	bool isFileInCache = cof.fetchFromCache(videoFile, start_ts, end_ts);
	BOOST_TEST(isFileInCache == true);
	BOOST_TEST(start_ts == 1655895288956);
	BOOST_TEST(end_ts == 0);

	// force update from disk
	isFileInCache = cof.fetchAndUpdateFromDisk(videoFile, start_ts, end_ts);
	BOOST_TEST(isFileInCache == true);
	BOOST_TEST(start_ts == 1655895288956);
	BOOST_TEST(end_ts == 1655895298961);

	// not in cache + not on disk
	videoFile = dir + "\\20220630\\0012\\1659163533000.mp4";
	isFileInCache = cof.fetchFromCache(videoFile, start_ts, end_ts);
	BOOST_TEST(isFileInCache == false);
	BOOST_TEST(start_ts == 0);
	BOOST_TEST(end_ts == 0);
}

BOOST_AUTO_TEST_CASE(parse_noFirstRelevantFileFound_prevFile)
{
	// tests the case where random seek forces a fresh disk parse
	// and exactly 1 file is being added to cache that has start_ts < seekTS
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	uint32_t cacheSize = 3;
	uint32_t lowerWaterMark = 4;
	uint32_t upperWaterMark = 4;
	std::string fileName;

	OrderedCacheOfFiles cof(dir, cacheSize, lowerWaterMark, upperWaterMark);
	uint64_t skipMsecs = 0;

	// 1st file will come in cache
	cof.parseFiles(1655895162221 - 10, true);

	// seek to ts that is inside the last file
	auto isFilePresent = cof.getRandomSeekFile(1655926320000 + 10, true, skipMsecs, fileName);
	BOOST_TEST(isFilePresent);
	BOOST_TEST(boost::filesystem::equivalent(fileName, diskFiles.files[1655926320000]));
}

BOOST_AUTO_TEST_CASE(parse_noFirstRelevantFileFound_exactMatch)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	uint32_t cacheSize = 1;
	uint32_t lowerWaterMark = 4;
	uint32_t upperWaterMark = 4;
	std::string fileName;

	OrderedCacheOfFiles cof(dir, cacheSize, lowerWaterMark, upperWaterMark);
	uint64_t skipMsecs = 0;

	// 1st file will come in cache
	cof.parseFiles(1655895162221 - 10, true);

	// seek to ts that is inside the last file
	auto isFilePresent = cof.getRandomSeekFile(1655926320000, true, skipMsecs, fileName);
	BOOST_TEST(isFilePresent);
	BOOST_TEST(boost::filesystem::equivalent(fileName, diskFiles.files[1655926320000]));
}

void printCache(std::map<std::string, std::pair<uint64_t, uint64_t> > &snap)
{
	LOG_INFO << "===printing cache===";
	for (auto it = snap.begin(); it != snap.end(); ++it)
	{
		LOG_INFO << it->first << ": <" << it->second.first << "> <" << it->second.second << ">";
	}
}

BOOST_AUTO_TEST_CASE(fwd_seek_trig_parse_hole_check)
{
	/* checks that no holes should be created in cache on fresh parse while seeking
	fwd dir */
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	uint32_t cacheSize = 1;
	uint32_t lowerWaterMark = 5;
	uint32_t upperWaterMark = 6;
	std::string fileName;

	OrderedCacheOfFiles cof(dir, cacheSize, lowerWaterMark, upperWaterMark);
	uint64_t skipMsecs = 0;

	// only 2 file in cache (first hours) even though size is 1
	cof.parseFiles(1655895162221 - 10, true);
	auto snap = cof.getSnapShot();
	printCache(snap);
	BOOST_TEST((snap.find(boost::filesystem::canonical(diskFiles.files[1655895162221]).string()) != snap.end()));
	BOOST_TEST((snap.find(boost::filesystem::canonical(diskFiles.files[1655895288956]).string()) != snap.end()));

	// seek to end
	auto isFilePresent = cof.getRandomSeekFile(1655926320000 + 5, true, skipMsecs, fileName);
	BOOST_TEST(isFilePresent);
	BOOST_TEST(boost::filesystem::equivalent(fileName, diskFiles.files[1655926320000]));

	// all four file will come in cache
	snap = cof.getSnapShot();
	printCache(snap);

	for (auto it = diskFiles.files.begin(); it != diskFiles.files.end(); ++it)
	{
		auto fileItr = snap.find(boost::filesystem::canonical(it->second).string());
		BOOST_TEST((fileItr != snap.end()));
	}	
}

BOOST_AUTO_TEST_CASE(bwd_seek_trig_parse_hole_check)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	uint32_t cacheSize = 1;
	uint32_t lowerWaterMark = 5;
	uint32_t upperWaterMark = 6;
	std::string fileName;

	OrderedCacheOfFiles cof(dir, cacheSize, lowerWaterMark, upperWaterMark);
	uint64_t skipMsecs = 0;

	// only 1 file in cache
	cof.parseFiles(1655926320000 - 10, true);
	LOG_INFO << "first parse files";
	auto snap = cof.getSnapShot();
	printCache(snap);

	// seek to first in bwd dir
	auto isFilePresent = cof.getRandomSeekFile(1655895162221 + 5, false, skipMsecs, fileName);
	BOOST_TEST(isFilePresent);
	BOOST_TEST(boost::filesystem::equivalent(fileName, diskFiles.files[1655895162221]));

	// all four file will come in cache
	snap = cof.getSnapShot();
	printCache(snap);
	for (auto it = diskFiles.files.begin(); it != diskFiles.files.end(); ++it)
	{
		auto fileItr = snap.find(boost::filesystem::canonical(it->second).string());
		BOOST_TEST((fileItr != snap.end()));
	}
}

BOOST_AUTO_TEST_CASE(randomSeek_trig_drop)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	uint32_t cacheSize = 1;
	uint32_t lowerWaterMark = 3;
	uint32_t upperWaterMark = 3;
	std::string fileName;

	OrderedCacheOfFiles cof(dir, cacheSize, lowerWaterMark, upperWaterMark);
	uint64_t skipMsecs = 0;

	// only 1 file in cache
	cof.parseFiles(1655926320000 - 10, true);
	auto snap = cof.getSnapShot();
	printCache(snap);

	// seek to first in bwd dir
	auto isFilePresent = cof.getRandomSeekFile(1655895162221 + 5, false, skipMsecs, fileName);
	BOOST_TEST(isFilePresent);
	BOOST_TEST(boost::filesystem::equivalent(fileName, diskFiles.files[1655895162221]));

	// all four file should come in cache - but last two will be dropped due to drop logic
	snap = cof.getSnapShot();
	printCache(snap);
	BOOST_TEST((snap.find(boost::filesystem::canonical(diskFiles.files[1655895162221]).string()) != snap.end()));
	BOOST_TEST((snap.find(boost::filesystem::canonical(diskFiles.files[1655895288956]).string()) != snap.end()));

	// seek in fwd dir to last file again
	isFilePresent = cof.getRandomSeekFile(1655926320000 + 5, true, skipMsecs, fileName);
	BOOST_TEST(isFilePresent);
	BOOST_TEST(boost::filesystem::equivalent(fileName, diskFiles.files[1655926320000]));

	// now only last two files will be present in cache
	snap = cof.getSnapShot();
	printCache(snap);
	BOOST_TEST((snap.find(boost::filesystem::canonical(diskFiles.files[1655919060000]).string()) != snap.end()));
	BOOST_TEST((snap.find(boost::filesystem::canonical(diskFiles.files[1655926320000]).string()) != snap.end()));
}

BOOST_AUTO_TEST_CASE(cache_refresh)
{
	LoggerSetup setup;
	DiskFiles diskFiles;

	std::string dir = "data/Mp4_videos/mp4_seek_tests";
	dir = boost::filesystem::canonical(dir).string();
	uint32_t cacheSize = 2;
	uint32_t lowerWaterMark = 3;
	uint32_t upperWaterMark = 6;
	std::string fileName;

	OrderedCacheOfFiles cof(dir, cacheSize, lowerWaterMark, upperWaterMark);

	// only 3 file in cache
	cof.parseFiles(1655895162221 - 10, true);

	auto snap = cof.getSnapShot();
	printCache(snap);

	BOOST_TEST((snap.find(diskFiles.files[1655926320000]) == snap.end()));

	cof.refreshCache();

	// all four file will come in cache
	snap = cof.getSnapShot();
	printCache(snap);

	for (auto it = diskFiles.files.begin(); it != diskFiles.files.end(); ++it)
	{
		auto fileItr = snap.find(boost::filesystem::canonical(it->second).string());
		BOOST_TEST((fileItr != snap.end()));
	}
}

// A temporary <root>/yyyymmdd/0000/<ts>.mp4 tree, removed on destruction.
struct TempRecordings
{
	boost::filesystem::path root;

	TempRecordings()
	{
		auto path = boost::filesystem::temp_directory_path() / boost::filesystem::unique_path("ocof-%%%%-%%%%-%%%%");
		boost::filesystem::create_directories(path / "20220622" / "0000");
		root = boost::filesystem::canonical(path);
	}

	~TempRecordings()
	{
		boost::system::error_code ec;
		boost::filesystem::remove_all(root, ec);
	}

	std::string path(uint64_t ts)
	{
		return (root / "20220622" / "0000" / (std::to_string(ts) + ".mp4")).string();
	}

	// an empty file: enough for everything which only looks at names
	std::string addEmpty(uint64_t ts)
	{
		std::ofstream file(path(ts));
		return path(ts);
	}
};

BOOST_AUTO_TEST_CASE(getFileAt_after_last_file)
{
	LoggerSetup setup;
	TempRecordings recordings;
	auto first = recordings.addEmpty(1000);
	auto middle = recordings.addEmpty(2000);
	auto last = recordings.addEmpty(3000);
	std::string dir = recordings.root.string();
	OrderedCacheOfFiles cof(dir, 100, 100, 1000);
	cof.parseFiles(0, true);

	BOOST_TEST(cof.getFileAt(3001, true) == last);
	BOOST_TEST(cof.getFileAt(UINT64_MAX, true) == last);

	// unchanged behaviour
	BOOST_TEST(cof.getFileAt(3001, false) == "END_ITERATOR");
	BOOST_TEST(cof.getFileAt(2000, true) == middle);
	BOOST_TEST(cof.getFileAt(2000, false) == middle);
	BOOST_TEST(cof.getFileAt(500, true) == first);
	BOOST_CHECK_THROW(cof.getFileAt(500, false), Mp4_Exception);
}

BOOST_AUTO_TEST_CASE(getFileAt_after_last_file_single_file)
{
	LoggerSetup setup;
	TempRecordings recordings;
	auto only = recordings.addEmpty(1000);
	std::string dir = recordings.root.string();
	OrderedCacheOfFiles cof(dir, 100, 100, 1000);
	cof.parseFiles(0, true);

	BOOST_TEST(cof.getFileAt(1001, true) == only);
}

// Recordings of about 4 seconds each, one every 10 seconds, copied from a fixture.
struct TrimRecordings : TempRecordings
{
	static constexpr uint64_t base = 1655895000000ULL;
	// small watermarks: a trim starts at 5 files and leaves 3
	static constexpr uint32_t lower = 4, upper = 5;
	std::string dir = root.string();

	static uint64_t ts(int index) { return base + index * 10000ULL; }

	std::string add(uint64_t startTS)
	{
		boost::filesystem::copy_file("data/Mp4_videos/mp4_seek_tests/20220522/0016/1655895162221.mp4", path(startTS));
		return path(startTS);
	}

	// seeks on a cache which was first filled around primeTS
	void checkSeek(uint64_t primeTS, uint64_t seekTS, bool direction, const std::string &expected, uint64_t expectedSkip)
	{
		OrderedCacheOfFiles cof(dir, 100, lower, upper);
		cof.parseFiles(primeTS, true, true);
		uint64_t skipMsecs = 0;
		std::string fileName;
		BOOST_TEST_CONTEXT("prime " << primeTS - base << " seek " << seekTS - base << " fwd " << direction)
		{
			BOOST_TEST(cof.getRandomSeekFile(seekTS, direction, skipMsecs, fileName));
			BOOST_TEST(fileName == expected);
			BOOST_TEST(skipMsecs == expectedSkip);
			BOOST_TEST(cof.getCacheSize() < lower);
		}
	}
};

BOOST_AUTO_TEST_CASE(seek_keeps_the_file_it_looks_for)
{
	LoggerSetup setup;
	TrimRecordings recordings;
	std::vector<std::string> files;
	for (int i = 0; i < 10; i++)
	{
		files.push_back(recordings.add(TrimRecordings::ts(i)));
	}
	auto oldest = TrimRecordings::ts(0), newest = TrimRecordings::ts(9);

	for (bool direction : {true, false})
	{
		recordings.checkSeek(newest, TrimRecordings::ts(0) + 1000, direction, files[0], 1000);
		recordings.checkSeek(newest, TrimRecordings::ts(1) + 1000, direction, files[1], 1000);
		recordings.checkSeek(oldest, TrimRecordings::ts(5) + 1000, direction, files[5], 1000);
		recordings.checkSeek(oldest, TrimRecordings::ts(8) + 1000, direction, files[8], 1000);
		recordings.checkSeek(oldest, TrimRecordings::ts(9) + 1000, direction, files[9], 1000);
	}

	// gap between two files: forward play opens the next one, backward play the previous one
	recordings.checkSeek(oldest, TrimRecordings::ts(5) + 7000, true, files[6], 0);
	recordings.checkSeek(oldest, TrimRecordings::ts(5) + 7000, false, files[5], 0);
	recordings.checkSeek(newest, TrimRecordings::ts(2) + 7000, true, files[3], 0);

	// far past the end
	recordings.checkSeek(oldest, UINT64_MAX, false, files[9], 0);
}

BOOST_AUTO_TEST_CASE(seek_into_long_gap_keeps_the_next_file)
{
	LoggerSetup setup;
	TrimRecordings recordings;
	for (int i = 0; i < 6; i++)
	{
		recordings.add(TrimRecordings::ts(i));
	}
	auto next = recordings.add(TrimRecordings::ts(1000));

	// the next file is much farther from the seek time than any older file
	recordings.checkSeek(TrimRecordings::ts(0), TrimRecordings::ts(5) + 7000, true, next, 0);
}

BOOST_AUTO_TEST_CASE(trim_keeps_the_files_around_the_seek_time)
{
	LoggerSetup setup;
	TrimRecordings recordings;
	std::vector<std::string> files;
	for (int i = 0; i < 6; i++)
	{
		files.push_back(recordings.add(TrimRecordings::ts(i)));
	}

	// lower watermark 1 asks for an empty cache: the file at or before the time and the one after it stay
	OrderedCacheOfFiles cof(recordings.dir, 100, 1, 2);
	cof.parseFiles(TrimRecordings::ts(0), true, true, true, TrimRecordings::ts(3) + 1000);
	auto snapshot = cof.getSnapShot();

	BOOST_TEST(snapshot.size() == 2);
	BOOST_TEST(snapshot.count(files[3]) == 1);
	BOOST_TEST(snapshot.count(files[4]) == 1);
}

BOOST_AUTO_TEST_CASE(switch_back_to_main_thread_after_background_drop)
{
	LoggerSetup setup;
	TrimRecordings recordings;
	for (int i = 0; i < 10; i++)
	{
		recordings.add(TrimRecordings::ts(i));
	}
	{
		OrderedCacheOfFiles cof(recordings.dir, 100, TrimRecordings::lower, TrimRecordings::upper);
		cof.cleanCacheOnSeperateThread(true);
		cof.parseFiles(TrimRecordings::ts(0), true, true);
		cof.cleanCacheOnSeperateThread(false);
	} // a drop thread which is not joined here ends the process
	BOOST_TEST(true);
}

BOOST_AUTO_TEST_CASE(background_drop_keeps_the_latest_seek_target, *boost::unit_test::timeout(60))
{
	LoggerSetup setup;
	TrimRecordings recordings;
	std::vector<std::string> files;
	for (int i = 0; i < 10; i++)
	{
		files.push_back(recordings.add(TrimRecordings::ts(i)));
	}
	OrderedCacheOfFiles cof(recordings.dir, 100, TrimRecordings::lower, TrimRecordings::upper);
	cof.cleanCacheOnSeperateThread(true);

	// Whether the drop started by the first seek runs before or after the second seek is up to the
	// scheduler, so repeat it.
	int wrongFiles = 0, lostTargets = 0;
	for (int round = 0; round < 300; round++)
	{
		cof.clearCache();
		uint64_t skipMsecs = 0;
		std::string fileName;
		cof.getRandomSeekFile(TrimRecordings::ts(0) + 1000, true, skipMsecs, fileName); // loads all, starts a drop
		cof.getRandomSeekFile(TrimRecordings::ts(8) + 1000, true, skipMsecs, fileName);
		wrongFiles += fileName != files[8];
		while (cof.getCacheSize() >= TrimRecordings::lower)
		{
			std::this_thread::sleep_for(std::chrono::microseconds(100));
		}
		lostTargets += cof.getSnapShot().count(files[8]) == 0;
	}
	BOOST_TEST(wrongFiles == 0);
	BOOST_TEST(lostTargets == 0);
}

BOOST_AUTO_TEST_CASE(concurrent_use_with_background_drop, *boost::unit_test::timeout(300))
{
	LoggerSetup setup;
	TrimRecordings recordings;
	std::vector<std::string> files;
	for (int i = 0; i < 10; i++)
	{
		files.push_back(recordings.add(TrimRecordings::ts(i)));
	}
	OrderedCacheOfFiles cof(recordings.dir, 100, TrimRecordings::lower, TrimRecordings::upper);
	cof.cleanCacheOnSeperateThread(true);
	cof.parseFiles(TrimRecordings::ts(0), true, true);

	// Boost.Test checks are not thread safe, so the threads only count.
	const int rounds = 100;
	std::atomic<int> wrongSeeks{0}, seeks{0}, exceptions{0};
	std::vector<std::thread> threads;
	auto run = [&](std::function<void(int)> work) {
		threads.emplace_back([&, work] {
			for (int round = 0; round < rounds; round++)
			{
				try
				{
					work(round);
				}
				catch (const std::exception &)
				{
					exceptions++;
				}
			}
		});
	};
	auto seek = [&](int index, bool direction) {
		uint64_t skipMsecs = 0;
		std::string fileName;
		bool found = cof.getRandomSeekFile(TrimRecordings::ts(index) + 1000, direction, skipMsecs, fileName);
		seeks++;
		if (!found || fileName != files[index] || skipMsecs != 1000)
		{
			wrongSeeks++;
		}
	};
	run([&](int round) { seek(round * 7 % 10, true); });
	run([&](int round) { seek(round * 3 % 10, false); });
	// both parses load every file, so they leave no hole in the cache
	run([&](int round) { round % 2 ? cof.parseFiles(TrimRecordings::ts(0), true, true) : cof.parseFiles(TrimRecordings::ts(9), false, true); });
	run([&](int round) {
		uint64_t start = 0, end = 0;
		std::string previous, next, file = files[round % 10];
		cof.getCacheSize();
		cof.getSnapShot();
		cof.getFileDuration(file);
		cof.isTimeStampInFile(file, TrimRecordings::ts(round % 10));
		cof.fetchFromCache(file, start, end);
		cof.getPreviousAndNextFile(file, previous, next);
	});
	run([&](int round) { round % 2 ? cof.clearCache() : cof.deleteLostEntry(files[0]); });
	for (auto &thread : threads)
	{
		thread.join();
	}

	BOOST_TEST(seeks == 2 * rounds);
	BOOST_TEST(wrongSeeks == 0);
	BOOST_TEST(exceptions == 0);
}

// Three days of recordings, one file of about 4 seconds per minute: more than the default upper watermark.
struct LongRecording : TempRecordings
{
	static constexpr uint64_t base = 1655856000000ULL; // 2022-06-22 00:00 UTC
	static constexpr int hours = 72;
	static constexpr uint64_t minuteMs = 60 * 1000;

	static uint64_t ts(int hour, int minute) { return base + (hour * 60 + minute) * minuteMs; }

	std::string path(int hour, int minute)
	{
		auto hourName = std::to_string(hour % 24);
		return (root / std::to_string(20220622 + hour / 24) / (std::string(4 - hourName.size(), '0') + hourName) /
			(std::to_string(ts(hour, minute)) + ".mp4")).string();
	}

	LongRecording()
	{
		boost::filesystem::path original;
		int files = 0;
		for (int hour = 0; hour < hours; hour++)
		{
			boost::filesystem::create_directories(boost::filesystem::path(path(hour, 0)).parent_path());
			for (int minute = 0; minute < 60; minute++)
			{
				// NTFS allows 1023 links to one file. The parser ignores files directly in the root.
				if (files++ % 1000 == 0)
				{
					original = root / ("original" + std::to_string(files) + ".mp4");
					boost::filesystem::copy_file("data/Mp4_videos/mp4_seek_tests/20220522/0016/1655895162221.mp4", original);
				}
				boost::filesystem::create_hard_link(original, path(hour, minute));
			}
		}
	}

	// one seek per hour, in playback order; returns how many did not open the file which holds the time
	int wrongSeeks(bool direction, bool separateThread)
	{
		std::string dir = root.string();
		OrderedCacheOfFiles cof(dir);
		cof.cleanCacheOnSeperateThread(separateThread);
		cof.parseFiles(direction ? ts(0, 0) : ts(hours - 1, 59), direction, true);
		int wrong = 0;
		for (int i = 0; i < hours; i++)
		{
			int hour = direction ? i : hours - 1 - i;
			uint64_t skipMsecs = 0;
			std::string fileName;
			try
			{
				bool found = cof.getRandomSeekFile(ts(hour, 30) + 1000, direction, skipMsecs, fileName);
				wrong += !found || fileName != path(hour, 30) || skipMsecs != 1000;
			}
			catch (const std::exception &)
			{
				wrong++;
			}
		}
		return wrong;
	}
};

BOOST_AUTO_TEST_CASE(hourly_seeks_across_three_days, *boost::unit_test::timeout(300))
{
	LoggerSetup setup;
	boost::filesystem::path root;
	{
		LongRecording recording;
		root = recording.root;
		BOOST_TEST(recording.wrongSeeks(true, false) == 0);
		BOOST_TEST(recording.wrongSeeks(false, false) == 0);
		BOOST_TEST(recording.wrongSeeks(true, true) == 0);
		BOOST_TEST(recording.wrongSeeks(false, true) == 0);
	}
	BOOST_TEST(!boost::filesystem::exists(root));
}

BOOST_AUTO_TEST_SUITE_END()