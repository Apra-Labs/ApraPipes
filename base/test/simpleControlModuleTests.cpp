#include <boost/test/unit_test.hpp>
#include <boost/foreach.hpp>
#include <boost/chrono.hpp>

#include "PipeLine.h"
#include "Module.h"
#include "SimpleControlModule.h"
#include "FrameMetadata.h"
#include "Frame.h"
#include "FrameContainerQueue.h"
#include "AIPExceptions.h"
#include "ExternalSourceModule.h"
#include "ExternalSinkModule.h"
#include <atomic>
#include <functional>
#include <future>
#include <thread>

BOOST_AUTO_TEST_SUITE(simpleControlModule_tests)

class TestModuleSrcProps :public ModuleProps
{
public:
	TestModuleSrcProps() : ModuleProps()
	{
	}
};

class TestModuleSrc : public Module
{
public:
	TestModuleSrc(TestModuleSrcProps props = TestModuleSrcProps()) : Module(SOURCE, "TestModuleSrc", props)
	{
		addOutputPin();
	}

	std::string addOutputPin()
	{
		outMetadata = framemetadata_sp(new FrameMetadata(FrameMetadata::FrameType::GENERAL));
		return Module::addOutputPin(outMetadata);
	}

	bool produce()
	{
		auto outPin = getOutputPinIdByType(FrameMetadata::FrameType::GENERAL);
		auto frame = makeFrame(10);
		frames.insert(make_pair(outPin, frame));

		send(frames);
		return true;
	}

	bool validateInputPins()
	{
		return true;
	}

	bool validateOutputPins()
	{
		return true;
	}

	bool validateInputOutputPins()
	{
		return true;
	}

	frame_container frames;
	framemetadata_sp outMetadata;
};

class TestModuleTransformProps : public ModuleProps
{
public:
	TestModuleTransformProps() : ModuleProps()
	{}
	~TestModuleTransformProps()
	{}
};

class TestModuleTransform : public Module
{
public:
	TestModuleTransform(TestModuleTransformProps props) : Module(TRANSFORM, "TestTransform", props)
	{
		addOutputPin();
	}

	bool init()
	{
		Module::init();
		return true;
	}

	std::string addOutputPin()
	{
		outMetadata = framemetadata_sp(new FrameMetadata(FrameMetadata::FrameType::GENERAL));
		return Module::addOutputPin(outMetadata);
	}

protected:

	bool process(frame_container &frames)
	{
		auto outPin = getOutputPinIdByType(FrameMetadata::FrameType::GENERAL);
		auto frame = makeFrame(10, outPin);
		frames.insert(make_pair(outPin, frame));
		send(frames);
		return true;
	}

	bool validateOutputPins()
	{
		return true;
	}

	bool validateInputPins()
	{
		return true;
	}

	bool validateInputOutputPins()
	{
		return true;
	}
private:
	std::string outPin;
	framemetadata_sp outMetadata;
};

class TestSink : public Module
{
public:
	TestSink() : Module(SINK, "TestSink", ModuleProps())
	{

	}

	virtual ~TestSink() {}

protected:
	bool validateInputPins()
	{
		return true;
	}

	bool process(frame_container& frames)
	{
		return true;
	}
};

struct SimpleControlModuleTests
{
	SimpleControlModuleTests(bool enableHealthCallback = true, int intervalInSecs = 1)
	{
		LoggerProps loggerProps;
		loggerProps.logLevel = boost::log::trivial::severity_level::info;
		Logger::setLogLevel(boost::log::trivial::severity_level::info);
		Logger::initLogger(loggerProps);

		auto metadata = framemetadata_sp(new FrameMetadata(FrameMetadata::GENERAL));
		sourceMod = boost::shared_ptr<TestModuleSrc>(new TestModuleSrc);

		/* set transform module health callbacks */
		TestModuleTransformProps props;
		props.logHealth = true;
		props.enableHealthCallBack = enableHealthCallback;
		props.healthUpdateIntervalInSec = intervalInSecs;
		transformMod1 = boost::shared_ptr<TestModuleTransform>(new TestModuleTransform(props));

		sinkMod = boost::shared_ptr<TestSink>(new TestSink);

		// pins connection
		sourceMod->setNext(transformMod1);
		transformMod1->setNext(sinkMod);

		auto simpleCtrlProps = SimpleControlModuleProps();
		simpleCtrl = boost::shared_ptr<SimpleControlModule>(new SimpleControlModule(simpleCtrlProps));

		p = boost::shared_ptr<PipeLine>(new PipeLine("test"));
	}
	~SimpleControlModuleTests() 
	{
	}

	void createPipeline()
	{
		sourceMod->setNext(transformMod1);
		transformMod1->setNext(sinkMod);
	}

	void enrollModules()
	{
		simpleCtrl->enrollModule("transform_test_module", transformMod1);
	}

	void attachModulesToPipeline()
	{
		p->appendModule(sourceMod);
		p->addControlModule(simpleCtrl);
	}

	void initPipeline()
	{
		p->init();
	}

	void runPipeline()
	{
		p->run_all_threaded();
	}

	void startPipeline()
	{
		createPipeline();
		enrollModules();

		attachModulesToPipeline();

		initPipeline();

		runPipeline();

		return;
	}

	bool stopPipeline()
	{
		p->stop();
		p->term();
		p->wait_for_all();
		p.reset();
		return true;
	}

	void addControlModule()
	{
		p->addControlModule(simpleCtrl);
	}

	boost::shared_ptr<TestModuleSrc> sourceMod;
	boost::shared_ptr<TestModuleTransform> transformMod1;
	boost::shared_ptr<TestSink> sinkMod;
	boost::shared_ptr<SimpleControlModule> simpleCtrl;
	boost::shared_ptr<PipeLine> p;
};

void TestCallackExtention(const APHealthObject* healthObj, unsigned int eventId)
{
	auto moduleId = healthObj->getModuleId();
	BOOST_TEST(moduleId.find("TestTransform") != std::string::npos);
}

BOOST_AUTO_TEST_CASE(simpleControlModule_healthCallback)
{
	SimpleControlModuleTests t;
	t.simpleCtrl->registerHealthCallbackExtention(TestCallackExtention);

	t.startPipeline();
	t.addControlModule();
	t.simpleCtrl->printStatus();
	std::this_thread::sleep_for(std::chrono::milliseconds(5000));
	t.stopPipeline();
	std::this_thread::sleep_for(std::chrono::milliseconds(3000));
}

BOOST_AUTO_TEST_CASE(simpleControlModule_enroll_ctrlMod_step_test, *boost::unit_test::disabled())
{
	SimpleControlModuleTests t;

	t.simpleCtrl->registerHealthCallbackExtention(TestCallackExtention);
	t.addControlModule();

	t.sourceMod->init();
	t.transformMod1->init();
	t.sinkMod->init();
	t.simpleCtrl->init();

	t.sourceMod->step();
	t.transformMod1->step();
	t.sinkMod->step();

	t.simpleCtrl->enrollModule("transform_test_module", t.transformMod1);
	t.simpleCtrl->enrollModule("source_test_module", t.sourceMod);

	// BOOSTASSERT the printStatus for enrollment
	auto status = t.simpleCtrl->printStatus();
	BOOST_ASSERT(status.find("transform_test_module") != std::string::npos);
	BOOST_ASSERT(status.find("source_test_module") != std::string::npos);
	
	// since we are queueing any command in control module, the step should remain blocked at mQue->pop inside step()
	// the following code tests exactly that.
	auto future = std::async(std::launch::async, &SimpleControlModule::step, t.simpleCtrl.get());
	if (future.wait_for(std::chrono::seconds(2)) == std::future_status::ready)
	{
		try
		{
			bool result = future.get();
			LOG_ERROR << "Simple control module step() unexpectedly returned a value <" << result << ">";
		}
		catch (const std::exception& e) 
		{
			std::cout << "Task threw an exception: " << e.what() << std::endl;
		}
		BOOST_ASSERT(false);
	}
	BOOST_ASSERT(true);

	t.sourceMod->stop();
	t.transformMod1->stop();
	t.sinkMod->stop();
	t.simpleCtrl->stop();
	
	t.sourceMod->term();
	t.transformMod1->term();
	t.sinkMod->term();
	t.simpleCtrl->term();

	LOG_INFO << "SUCCESS: do not wait for step() to finish..."; // future.get()
	return;
}

class CountingSource : public TestModuleSrc
{
public:
	std::atomic<int> produced{0};

	bool produce() override
	{
		produced++;
		return TestModuleSrc::produce();
	}
};

class CountingSink : public TestSink
{
public:
	std::atomic<int> received{0};

protected:
	bool process(frame_container &frames) override
	{
		received++;
		return true;
	}
};

static bool waitFor(const std::function<bool()> &condition)
{
	auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
	while (!condition())
	{
		if (std::chrono::steady_clock::now() > deadline)
		{
			return false;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
	}
	return true;
}

// source -> sink with a control module
struct ControlledPipeline
{
	boost::shared_ptr<CountingSource> source = boost::shared_ptr<CountingSource>(new CountingSource);
	boost::shared_ptr<CountingSink> sink = boost::shared_ptr<CountingSink>(new CountingSink);
	boost::shared_ptr<SimpleControlModule> control;
	boost::shared_ptr<PipeLine> p = boost::shared_ptr<PipeLine>(new PipeLine("test"));

	ControlledPipeline(boost::shared_ptr<SimpleControlModule> _control =
		boost::shared_ptr<SimpleControlModule>(new SimpleControlModule(SimpleControlModuleProps())))
		: control(_control)
	{
		source->setNext(sink);
		p->appendModule(source);
		p->addControlModule(control);
		BOOST_TEST_REQUIRE(p->init());
	}

	// Module::play acts directly, instead of queueing, until the thread of the module is running
	bool waitForControlThread()
	{
		return waitFor([this]() { return control->isModuleRunning(); });
	}

	bool waitForMoreFrames()
	{
		int before = sink->received;
		return waitFor([this, before]() { return sink->received > before + 2; });
	}

	// stop, term and join; false if the join does not finish in time
	bool stop()
	{
		std::promise<void> joined;
		auto future = joined.get_future();
		std::thread stopper([pipeline = p, joined = std::move(joined)]() mutable
		{
			pipeline->stop();
			pipeline->term();
			pipeline->wait_for_all();
			joined.set_value();
		});
		if (future.wait_for(std::chrono::seconds(10)) != std::future_status::ready)
		{
			stopper.detach();
			return false;
		}
		stopper.join();
		return true;
	}
};

class RecordingControlModule : public SimpleControlModule
{
public:
	std::atomic<int> stepCommands{0};

	RecordingControlModule() : SimpleControlModule(SimpleControlModuleProps()) {}

protected:
	bool handleCommand(Command::CommandType type, frame_sp &frame) override
	{
		if (type == Command::CommandType::Step)
		{
			stepCommands++;
		}
		return true;
	}
};

BOOST_AUTO_TEST_CASE(control_module_handles_commands_after_pause_play_cycles)
{
	auto control = boost::shared_ptr<RecordingControlModule>(new RecordingControlModule);
	ControlledPipeline pipeline(control);
	pipeline.p->run_all_threaded();
	BOOST_TEST_REQUIRE(pipeline.waitForControlThread());
	BOOST_TEST_REQUIRE(pipeline.waitForMoreFrames());

	for (int cycle = 0; cycle < 10; cycle++)
	{
		BOOST_TEST_CONTEXT("cycle " << cycle)
		{
			pipeline.p->pause();
			int producedAtPause = pipeline.source->produced;
			// the source runs at 60 fps: enough time for several frames if it did not pause
			std::this_thread::sleep_for(std::chrono::milliseconds(150));
			BOOST_TEST(pipeline.source->produced <= producedAtPause + 1);

			pipeline.p->play();
			BOOST_TEST_REQUIRE(pipeline.waitForMoreFrames());
		}
	}

	BOOST_TEST(control->stepCommands == 0);
	control->queueStep();
	BOOST_TEST(waitFor([&]() { return control->stepCommands == 1; }));
	BOOST_TEST(control->isModuleRunning());
	BOOST_TEST_REQUIRE(pipeline.stop());
}

BOOST_AUTO_TEST_CASE(pause_and_play_with_control_module)
{
	ControlledPipeline pipeline;
	pipeline.p->run_all_threaded();
	BOOST_TEST_REQUIRE(pipeline.waitForControlThread());
	BOOST_TEST(pipeline.waitForMoreFrames());

	pipeline.p->pause();
	pipeline.p->play();

	BOOST_TEST(pipeline.waitForMoreFrames());
	BOOST_TEST_REQUIRE(pipeline.stop());
}

BOOST_AUTO_TEST_CASE(run_with_pause_then_play_with_control_module)
{
	ControlledPipeline pipeline;
	pipeline.p->run_all_threaded_withpause();
	BOOST_TEST_REQUIRE(pipeline.waitForControlThread());
	BOOST_TEST(pipeline.source->produced == 0);

	pipeline.p->play();

	BOOST_TEST(pipeline.waitForMoreFrames());
	BOOST_TEST_REQUIRE(pipeline.stop());
}

BOOST_AUTO_TEST_SUITE_END()