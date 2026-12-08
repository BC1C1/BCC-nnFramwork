#include "Model.h"

Model::Model() : batchsize(16), isBuilded(false), ratio(0.2) {}

void Model::setAdamAsOptimizer(double lr, double beta1, double beta2, double eps, double weight_decay)
{
	auto& config = optimizerWithConfig.config;
	optimizerWithConfig.name = "Adam";
	config["lr"] = lr;
	config["beta1"] = beta1;
	config["beta2"] = beta2;
	config["eps"] = eps;
	config["wd"] = weight_decay;
}

void Model::setBatchsize(size_t newSize) { batchsize = newSize; }

FakeTensor Model::makeInput(const QString& name) {
	return context.makeInput(name);
}

FakeTensor Model::makeParam(const QString& name, const std::vector<size_t>& shape,
	InitConfig config, OptimizerConfig type)
{
	if (name.startsWith("!")) throw std::runtime_error("invalid name");
	return context.makeParam(name, shape, config, type);
}

void Model::addOutput(const FakeTensor& var, const QString& name) {
	context.addOutput(var, name);
}

void Model::bindInput(const QString& inputName, const Tensor& inputData) {
	dataSet[inputName] = inputData;
}

void Model::bindInputTest(const QString& inputName, const Tensor& inputData)
{
	testset[inputName] = inputData;
}

void Model::bindOutputTarget(const QString& outputName, const Tensor& outputData) {
	dataSet[naming::real(outputName)] = outputData;
}

void Model::bindOutputTest(const QString& outputName, const Tensor& outputData)
{
	testset[naming::real(outputName)] = outputData;
}

void Model::bindOutputLossForClassification(const QString& outputName, const QString& lossName, double label_smoothing) {
	QVariantHash config;
	config["label_smoothing"] = label_smoothing;
	NameAndConfig lossconfig;
	lossconfig.config = config;
	lossconfig.name = lossName;
	lossFunctionNameAndConfig[outputName] = lossconfig;
}

void Model::setLossFunctionForClassification(const QString& lossName, double label_smoothing) {
	defaultLossAndConfig.name = lossName;
	QVariantHash config;
	config["label_smoothing"] = label_smoothing;
	defaultLossAndConfig.config = config;
}

void Model::setValidRadio(double ratio) {
	this->ratio = ratio;
}

FakeTensor Model::addLinear(const QString& name, size_t I, size_t O) {

	auto obj = makeShared<LinearOperatorNode>(I, O);
	registerLayer(obj, name);
	return FakeTensor(&context, obj);
}

FakeTensor Model::addReLU(const QString& name) {
	auto obj = makeShared<ReluOperatorNode>();
	registerLayer(obj, name);
	return FakeTensor(&context, obj);
}

FakeTensor Model::addConv2D(const QString& name, size_t O, size_t K, size_t stride, size_t padding) {
	auto obj = makeShared<Conv2DOperatorNode>(O, K, stride, padding);
	registerLayer(obj, name);
	return FakeTensor(&context, obj);
}

FakeTensor Model::addMaxPool2D(const QString& name, size_t H, size_t W, size_t C, size_t K, size_t stride, size_t padding) {
	auto obj = makeShared<MaxPool2DOperatorNode>(H, W, C, K, stride, padding);
	registerLayer(obj, name);
	return FakeTensor(&context, obj);
}

FakeTensor Model::addAvgPool2D(const QString& name, size_t H, size_t W, size_t C, size_t K, size_t stride, size_t padding, bool isCountPad)
{
	auto obj = makeShared<AvgPool2DOperatorNode>(H, W, C, K, stride, padding, isCountPad);
	registerLayer(obj, name);
	return FakeTensor(&context, obj);
}

FakeTensor Model::addFlatten(const QString& name)
{
	auto obj = makeShared<FlattenOperatorGNode>();
	registerLayer(obj, name);
	return FakeTensor(&context, obj);
}

FakeTensor Model::addAdd(const QString& name)
{
	auto obj = makeShared<AddOpGNode>();
	registerLayer(obj, name);
	return FakeTensor(&context, obj);
}

FakeTensor Model::addBatchNorm(const QString& name, size_t C, float momentum, float eps)
{
	auto obj = makeShared<BatchNormGNode>(C, momentum, eps);
	registerLayer(obj, name);
	return FakeTensor(&context, obj);
}

FakeTensor Model::addEmbedding(const QString& name, size_t V, size_t D)
{
	auto obj = makeShared<EmbeddingGNode>(V, D);
	registerLayer(obj, name);
	return FakeTensor(&context, obj);
}

FakeTensor Model::addAttention(const QString& name, size_t H)
{
	auto obj = makeShared<AttentionGNode>(H);
	registerLayer(obj, name);
	return FakeTensor(&context, obj);
}

FakeTensor Model::getLayer(const QString& name) {
	auto& layers = context.layers;
	auto iter = layers.find(name);
	if (iter == layers.end())
		throw std::runtime_error("layer do not exists: " + name.toStdString());
	return FakeTensor(&context, iter.value());}

void Model::run() {
	// 建图
	buildGraph();
	// 校验
	validCheck();
	fillDefaultLossWithCheck();
	GraphDataConfig config;
	config.graph = context.graph;
	config.lossConfig = lossFunctionNameAndConfig;
	config.ops = context.layers;
	config.optimizerWithConfig = optimizerWithConfig;
	config.portNameList = dataSet.keys();
	FlowBuilder builder(config);
	declare(builder);				// generatelist 调用点，真正的bug是可能多次调用
	// 初始化Core
	auto validsize = validRatioAndGetValidsize();
	core.setData(dataSet, validsize, batchsize, testset);
	core.setAst(builder.integrate());
	core.setObserver(builder.getObserves());
	core.compile();
	core.setOutputFunc(outputFunc);
	core.setFreeParams(context.freeParamsInitConfig);
	core.run();
}

void Model::registerLayer(GPointer obj, const QString& name)
{
	//auto& layers = context.layers;
	//obj->setName(name);
	//auto iter = layers.find(name);
	//if (iter == layers.end())
	//	layers[name] = obj;
	//else throw std::runtime_error("layer already exists: " + name.toStdString());
	context.registerOperator(obj, name);
}

void Model::buildGraph() {
	if (!isBuilded) {
		forward();
		isBuilded = true;
	}
}

size_t Model::validRatioAndGetValidsize() {
	if (ratio < 0 || ratio > 1)
		throw std::runtime_error(QString("invalid radio: %1").arg(ratio).toStdString());
	size_t N = dataSet.values()[0].dim(0);
	return (size_t)(N * ratio);
}

void Model::validCheck() {
	// input和output内不能重复
	auto& graph = context.graph;
	QSet<QString> ports;
	for (const auto& ou : graph.outputs) {
		ports.insert(naming::real(ou->getName()));
	}
	for (const auto& in : graph.inputs) {
		auto name = in->getName();
		if (ports.contains(name))
			throw std::runtime_error("name is duplicated");
		ports.insert(name);
	}
	if (ports.size() != dataSet.size()) {
		throw std::runtime_error("duplicate within outputs or extra key in dataset");
	}
	// check size of dataset
	if (graph.inputs.size() + graph.outputs.size() != dataSet.size()) {
		throw std::runtime_error("Output quantity dismatch");
	}
	// 每一个port都要在dataset的key上找到，相互已经不重复，其实ports刚好收集了所有name
	for (const auto& name : ports) {
		if (!dataSet.contains(name)) {
			throw std::runtime_error("no data for" + name.toStdString());
		}
	}
	// 如果走到这里，加上前面的数量检查，说明没有错乱名（否则一定有正确的输入或者输出没有数据），那就OK了
	if (testset.size() != dataSet.size())
		throw std::runtime_error("testset must have same keys as dataset");
	for (auto iter = dataSet.begin(); iter != dataSet.end(); ++iter) {
		if (!testset.contains(iter.key()))
			throw std::runtime_error("no data for port: " + iter.key().toStdString());
	}
}

void Model::fillDefaultLossWithCheck() {
	auto& graph = context.graph;
	for (const auto& out : graph.outputs) {
		auto name = out->getName();
		if (!lossFunctionNameAndConfig.contains(name)) {
			if (defaultLossAndConfig.name.isEmpty())
				throw std::runtime_error("no default loss");
			lossFunctionNameAndConfig[name] = defaultLossAndConfig;
		}
	}
	if (lossFunctionNameAndConfig.size() != graph.outputs.size())
		throw std::runtime_error("there is a lossConfig key not in outputs");
	// 如果有错乱名那么lossConfig.size() > output.size()
}
