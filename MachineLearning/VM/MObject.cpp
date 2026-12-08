#include "MObject.h"

using pointer = MObject::pointer;
OperatorObject::OperatorObject(const QString& opName, QVariantHash&& configData) 
	: MObject(MType::Operator)
{
	auto username = configData["username"].toString();
	if (opName == "LinearOperator") {
		size_t I = configData["I"].toInt();
		size_t O = configData["O"].toInt();
		op = makeShared<LinearOp>(LinearOp::LinearConfitData{ I, O }, username);
	}
	else if (opName == "Conv2DOperator") {
		size_t O = configData["O"].toInt();
		size_t K = configData["K"].toInt();
		size_t stride = configData["stride"].toInt();
		size_t padding = configData["padding"].toInt();
		op = makeShared<Conv2DOp>(Conv2DOp::Conv2DConfigData{ O, K, stride, padding }, username);
	}
	else if (opName == "ReLUOperator") {
		op = makeShared<ReLUOp>();
	}
	else if (opName == "GeLUOperator") {
		op = makeShared<GeLUOp>();
	}
	else if (opName == "MaxPool2DOperator") {
		size_t H = configData["H"].toInt();
		size_t W = configData["W"].toInt();
		size_t C = configData["C"].toInt();
		size_t OH = configData["OH"].toInt();
		size_t OW = configData["OW"].toInt();
		size_t K = configData["K"].toInt();
		size_t stride = configData["stride"].toInt();
		size_t padding = configData["padding"].toInt();
		op = makeShared<MaxPool2DOp>(MaxPool2DOp::MaxPoolConfigData{ H, W, OH, OW, C, K, stride });
	}
	else if (opName == "AvgPool2DOperator") {
		size_t H = configData["H"].toInt();
		size_t W = configData["W"].toInt();
		size_t C = configData["C"].toInt();
		size_t OH = configData["OH"].toInt();
		size_t OW = configData["OW"].toInt();
		size_t K = configData["K"].toInt();
		size_t stride = configData["stride"].toInt();
		size_t padding = configData["padding"].toInt();
		bool isCountPad = configData["isCount"].toBool();
		// int C, H, W, OH, OW, ksize, stride, padding; bool isCountPad; 
		op = makeShared<AvgPool2DOp>(AvgPool2DOp::AvgPool2DConfig{ C, H, W, OH, OW, K, stride, padding, isCountPad });
	}
	else if (opName == "FlattenOperator") {
		op = makeShared<FlattenOperator>();
	}
	else if (opName == "AddOperator") {
		op = makeShared<AddOp>();
	}
	else if (opName == "BatchNormOperator") {
		size_t C = configData["C"].toInt();
		float m = configData["m"].toFloat();
		float e = configData["e"].toFloat();
		op = makeShared<BatchNormOp>(BatchNormOp::BatchNormConfig{ C, m, e });
	}
	else if (opName == "LayerNormOperator") {
		float e = configData["e"].toFloat();
		op = makeShared<LayerNormOp>(LayerNormOp::LayerNormConfig{ e });
	}
	else if (opName == "EmbeddingOperator") {
		size_t V = configData["V"].toInt();
		size_t D = configData["D"].toInt();
		op = makeShared<EmbeddingOp>(EmbeddingOp::EmbeddingConfig{ V, D }, username);
	}
	else if (opName == "AttentionOperator") {
		size_t H = configData["H"].toInt();
		op = makeShared<MultiHeadAttentionOp>(MultiHeadAttentionOp::MultiHeadAttentionConfig{ H }, username);
	}
	else if (opName == "ParamOperator") {
		auto type = configData["type"].value<OptimizerConfig>();
		auto config = configData["config"].value<ParamInitConfig>();
		auto name = configData["username"].toString();
		op = makeShared<ParamsOp>(type, config, name); 
	}
	else if (opName == "MatmulOperator") {
		op = makeShared<MatmulOp>();
	}
	else if (opName == "MatTransposeOperator") {
		op = makeShared<MatTransposeOp>();
	}
	else if (opName == "DropoutOperator") {
		auto p = configData["p"].toFloat();
		op = makeShared<DropoutOp>(DropoutOp::DropoutConfig{ p }, username);
	}
}

//pointer OperatorObject::getParams() {
//	auto lists = op->getParams();
//	QVector<pointer> outerlist;
//	for (const auto& list : lists) {
//		assert(list.size() == 4);
//		QVector<pointer> innerlist;
//		for (size_t i = 0; i < list.size(); i++) {
//			innerlist.push_back(makeShared<TensorObject>(*list[i]));
//		}
//		auto l = makeShared<ListObject>(std::move(innerlist));
//		outerlist.push_back(l);
//	}
//	return makeShared<ListObject>(std::move(outerlist));
//}

pointer OperatorObject::__forward__(const pointer& list)
{
	return forward(list);
}

pointer OperatorObject::__backward__(const pointer& list)
{
	return backward(list);
}

pointer OperatorObject::forward(const pointer& list) {
	assert(list->getType() == MType::List);
	auto l = (ListObject*)(list.get());
	auto s = l->getData().size();
	QVector<Tensor> d;
	for (int i = 0; i < s - 1; i++) {
		assert(l->getData()[i]->getType() == MType::Tensor);
		d.append(((TensorObject*)(l->getData()[i].get()))->asTensor());
	}
	auto ret = op->forward(d, l->getData()[s - 1]->asBool());
	QVector<pointer> rlist;
	for (auto& r : ret)
		rlist.append(makeShared<TensorObject>(r));
	return makeShared<ListObject>(std::move(rlist));
}

pointer OperatorObject::backward(const pointer& list)
{
	assert(list->getType() == MType::List);
	auto l = (ListObject*)(list.get());
	QVector<Tensor> d;
	for (auto& p : l->getData()) {
		assert(p->getType() == MType::Tensor);
		d.append(((TensorObject*)(p.get()))->asTensor());
	}
	auto ret = op->backward(d);
	QVector<pointer> rlist;
	for (auto& r : ret)
		rlist.append(makeShared<TensorObject>(r));
	return makeShared<ListObject>(std::move(rlist));
}

void Environment::setParentEnvir(pointer parent) {
	assert(parent->getType() == MType::Environment);
	this->parentEnvironment = parent;
}

pointer Environment::getObject(const QString& name) {
	pointer ret = nullptr;
	// 1.找自己
	auto iter = vars.find(name);
	if (iter != vars.end())
		ret = iter.value();
	// 2.递归找父环境
	else {
		auto currEnvir = parentEnvironment;
		while (currEnvir) {
			auto envirObj = (Environment*)(currEnvir.get());
			auto& pvars = envirObj->vars;
			auto iter = pvars.find(name);
			if (iter != pvars.end()) {
				ret = iter.value();
				break;
			}
			currEnvir = envirObj->parentEnvironment;
		}
	}
	assert(ret != nullptr);
	return ret;
}

void Environment::assignHere(const QString& name, pointer object) {
	vars[name] = object;
}

bool Environment::find(const QString& name)
{
	auto iter = vars.find(name);
	if (iter != vars.end()) return true;
	auto currEnvir = parentEnvironment;
	while (currEnvir) {
		auto envirObj = (Environment*)(currEnvir.get());
		auto iter = envirObj->vars.find(name);
		if (iter != envirObj->vars.end())
			return true;
		currEnvir = envirObj->parentEnvironment;
	}
	return false;
}

void Environment::deleteVar(const QString& name)
{
	auto iter = vars.find(name);
	if (iter != vars.end()) {
		vars.erase(iter);
		return;
	}
	auto currEnvir = parentEnvironment;
	while (currEnvir) {
		auto envirObj = (Environment*)(currEnvir.get());
		auto iter = envirObj->vars.find(name);
		if (iter != envirObj->vars.end()) {
			envirObj->vars.erase(iter);
			return;
		}
		currEnvir = envirObj->parentEnvironment;
	}
	// 没找到静默退出
}

pointer TensorObject::__iadd__(const pointer& other) {
	auto type = other->getType();
	pointer result = nullptr;
	switch (type)
	{
	case MType::Tensor: {
		auto obj = (TensorObject*)(other.get());
		//launchAddInPlace(data_gpu(), obj->data_gpu(), data.rows(), data.cols());
		data += obj->data;
		result = makeShared<NoneObject>();
		break;
	}
	case MType::List: {

		break;
	}
	case MType::Int: {

		break;
	}
	case MType::String: {

		break;
	}
	case MType::Operator: {

		break;
	}
	case MType::Environment: {

		break;
	}
	default:
		break;
	}
	if (!result) throw std::runtime_error("right obj is invalid when calling __iadd__");
	return result;
}

LossFunctionObject::LossFunctionObject(const QString& lossName, const QString& outputName, const QVariantHash& config)
	: MObject(MType::LossFunction), outputName(outputName)
{
	if (lossName == "MSE") {
		loss = makeShared<MSELoss>();
	}
	else if (lossName == "CrossEntropy") {
		loss = makeShared<CrossEntropyLoss>(config);
	}
	else {
		throw std::runtime_error("unknown lossfunction name");
	}
}

pointer LossFunctionObject::__forward__(const pointer& list)
{
	assert(list->getType() == MType::List);
	auto listobj = (ListObject*)(list.get());
	assert(listobj->getData().size() == 3);
	auto pred = listobj->getData()[0];
	auto real = listobj->getData()[1];
	bool isTrain = listobj->getData()[2]->asBool();
	assert(pred->getType() == MType::Tensor);
	assert(real->getType() == MType::Tensor);
	auto predMatrix = (TensorObject*)(pred.get());
	auto realMatrix = (TensorObject*)(real.get());
	double ret = loss->forward(*predMatrix->tensor_ptr(), *realMatrix->tensor_ptr());
	auto floatObj = makeShared<FloatObject>(ret);
	QVector<pointer> result;
	result.append(floatObj);
	return makeShared<ListObject>(std::move(result));
}

pointer LossFunctionObject::__backward__(const pointer& list)
{
	assert(list->getType() == MType::List);
	auto listobj = (ListObject*)(list.get());
	assert(listobj->getData().size() == 2);
	auto result = loss->backward();
	QVector<pointer> ret;
	ret.append(makeShared<TensorObject>(result));
	return makeShared<ListObject>(std::move(ret));
}

OptimizerObject::OptimizerObject(const QString& optimizerName, const QVariantHash& config) 
	: MObject(MType::Optimizer), config(config)
{
	if (optimizerName == "Adam") {
		optimizer = makeShared<Optimizer>(config);
	}
}

void OptimizerObject::__setattribute__(const QString& name, const pointer& obj)
{
	if (name == "learning_rate") {
		optimizer->setLearningRate(obj->asDouble());
	}
	else {
		throw std::runtime_error("no attribute: " + name.toStdString() + "in optimizer");
	}
}

pointer OptimizerObject::__getattribute__(const QString& name)
{
	if (name == "learning_rate") {
		return makeShared<FloatObject>(optimizer->getLR());
	}
	else {
		throw std::runtime_error("no attribute: " + name.toStdString() + "in optimizer");
	}
}

void OptimizerObject::__update__()
{
	optimizer->step();
}

void OptimizerObject::addLayer(pointer op)
{
	assert(op->getType() == MType::Operator);
	auto opobj = (OperatorObject*)(op.get());
	optimizer->addLayer(opobj->getData());
}

bool DatasetObject::isRegistered = false;
QHash<QString, pointer> DatasetObject::attributes = {};

DatasetObject::DatasetObject(size_t validsize, size_t batchsize, pointer dataset)
	: MObject(MType::Dataset), validsize(validsize), batchsize(batchsize),
	randomlist(nullptr), batchptr(validsize), validptr(0), validsizeCache(validsize)
{
	assert(dataset->getType() == MType::Dict);
	this->dataset = qSharedPointerCast<DictObject>(dataset);
	assert(!this->dataset->isEmpty());
	auto values = this->dataset->values();
	assert(values[0]->getType() == MType::Tensor);
	auto mobj = (TensorObject*)(values[0].get());
	this->N = mobj->tensor_ptr()->dim(0);
	std::mt19937 rng(42);
	std::vector<size_t> list(N);
	std::iota(list.begin(), list.end(), 0);
	std::shuffle(list.begin(), list.end(), rng);
	size_t size = sizeof(size_t) * N;
	cudaMallocAsync_throw(&randomlist, size);
	cudaMemcpyAsync(randomlist, list.data(), size, cudaMemcpyHostToDevice, getStream());
}

DatasetObject::~DatasetObject()
{
	cudaFreeAsync_throw(randomlist);
}

void DatasetObject::init()
{
	if (!isRegistered) {
		isRegistered = true;
		registerAllMethods();
	}
}

pointer DatasetObject::__getattribute__(const QString& attrName)
{
	auto iter = attributes.find(attrName);
	if (iter == attributes.end())
		throw std::runtime_error("Class Dataset has no attribute as: " + attrName.toStdString());
	return iter.value();
}

pointer DatasetObject::getNextValidBatch()
{
	// 不做校验，validsize总是小，model层只能控制百分比
	if (validptr >= validsize)
		return makeShared<NoneObject>();
	auto& container = dataset->data();
	size_t* beginidx = randomlist + validptr;
	auto nextBatchPtr = validptr + batchsize;
	nextBatchPtr = std::min(nextBatchPtr, validsize);
	auto newsize = nextBatchPtr - validptr;
	QHash<pointer, pointer> result_container;
	for (auto iter = container.begin(); iter != container.end(); ++iter) {
		assert(iter.value()->getType() == MType::Tensor);
		auto matrix = iter.value()->asTensor().sliceRowsByIndex(beginidx, newsize);
		result_container[iter.key()] = makeShared<TensorObject>(matrix);
	}
	validptr = nextBatchPtr;
	return makeShared<DictObject>(std::move(result_container));
}

pointer DatasetObject::getNextBatchSet()
{
	// drop_last = true;
	size_t* beginidx = randomlist + batchptr;
	auto nextBatchPtr = batchptr + batchsize;
	if (nextBatchPtr > N) {
		return makeShared<NoneObject>();
	}
	QHash<pointer, pointer> result_container;
	auto& container = dataset->data();
	for (auto iter = container.begin(); iter != container.end(); ++iter) {
		assert(iter.value()->getType() == MType::Tensor);
		auto matrixObj = (TensorObject*)(iter.value().get());
		auto outputData = matrixObj->tensor_ptr()->sliceRowsByIndex(beginidx, batchsize);
		result_container[iter.key()] = makeShared<TensorObject>(outputData);
	}
	batchptr = nextBatchPtr;
	return makeShared<DictObject>(std::move(result_container));
}

void DatasetObject::resetBatchPtr()
{
	batchptr = validsize;
}

void DatasetObject::resetValidPtr()
{
	validptr = 0;
}

void DatasetObject::registerAllMethods() {
	registerGetNextBatch();
	registerGetNextValidBatch();
	registerGetNextTestBatch();
	registerResetBatch();
	registerRestValidBatch();
	registerResetTestBatch();
	registerAsTest();
	registerAsTrain();
}

void DatasetObject::registerGetNextBatch()
{
	auto funcobj = makeShared<FunctionObject>(
		"next_batch",
		makeShared<ListObject>(),
		nullptr,
		true,
		nullptr
	);
	attributes["next_batch"] = funcobj;
	auto cfunc = [&](const pointer& self, const pointer& listobj, const pointer& envir) -> pointer {
		assert(listobj->getType() == MType::List);
		assert(envir->getType() == MType::Environment);
		assert(self->getType() == MType::Dataset);
		auto selfObj = (DatasetObject*)(self.get());
		return selfObj->getNextBatchSet();
		};
	funcobj->cfunc = cfunc;
}

void DatasetObject::registerGetNextValidBatch()
{
	auto funcobj = makeShared<FunctionObject>(
		"next_valid_batch",
		makeShared<ListObject>(),
		nullptr,
		true,
		nullptr
	);
	attributes["next_valid_batch"] = funcobj;
	auto cfunc = [&](const pointer& self, const pointer& listobj, const pointer& envir) -> pointer {
		assert(listobj->getType() == MType::List);
		assert(envir->getType() == MType::Environment);
		assert(self->getType() == MType::Dataset);
		auto selfObj = (DatasetObject*)(self.get());
		return selfObj->getNextValidBatch();
		};
	funcobj->cfunc = cfunc;
}

void DatasetObject::registerGetNextTestBatch()
{
	auto funcobj = makeShared<FunctionObject>(
		"next_test_batch",
		makeShared<ListObject>(),
		nullptr,
		true,
		nullptr
	);
	attributes["next_test_batch"] = funcobj;
	auto cfunc = [&](const pointer& self, const pointer& listobj, const pointer& envir) -> pointer {
		assert(listobj->getType() == MType::List);
		assert(envir->getType() == MType::Environment);
		assert(self->getType() == MType::Dataset);
		auto selfObj = (DatasetObject*)(self.get());
		return selfObj->getNextValidBatch();
		};
	funcobj->cfunc = cfunc;
}

void DatasetObject::registerResetBatch()
{
	auto funcobj = makeShared<FunctionObject>(
		"reset_batch",
		makeShared<ListObject>(),
		nullptr,
		true,
		nullptr
	);
	attributes["reset_batch"] = funcobj;
	auto cfunc = [&](const pointer& self, const pointer& listobj, const pointer& envir) -> pointer {
		assert(listobj->getType() == MType::List);
		assert(envir->getType() == MType::Environment);
		assert(self->getType() == MType::Dataset);
		auto selfObj = (DatasetObject*)(self.get());
		selfObj->resetBatchPtr();
		return makeShared<NoneObject>();
		};
	funcobj->cfunc = cfunc;
}

void DatasetObject::registerRestValidBatch()
{
	auto funcobj = makeShared<FunctionObject>(
		"reset_valid_batch",
		makeShared<ListObject>(),
		nullptr,
		true,
		nullptr
	);
	attributes["reset_valid_batch"] = funcobj;
	auto cfunc = [&](const pointer& self, const pointer& listobj, const pointer& envir) -> pointer {
		assert(listobj->getType() == MType::List);
		assert(envir->getType() == MType::Environment);
		assert(self->getType() == MType::Dataset);
		auto selfObj = (DatasetObject*)(self.get());
		selfObj->resetValidPtr();
		return makeShared<NoneObject>();
		};
	funcobj->cfunc = cfunc;
}

void DatasetObject::registerResetTestBatch()
{
	auto funcobj = makeShared<FunctionObject>(
		"reset_test_batch",
		makeShared<ListObject>(),
		nullptr,
		true,
		nullptr
	);
	attributes["reset_test_batch"] = funcobj;
	auto cfunc = [&](const pointer& self, const pointer& listobj, const pointer& envir) -> pointer {
		assert(listobj->getType() == MType::List);
		assert(envir->getType() == MType::Environment);
		assert(self->getType() == MType::Dataset);
		auto selfObj = (DatasetObject*)(self.get());
		selfObj->resetValidPtr();
		return makeShared<NoneObject>();
		};
	funcobj->cfunc = cfunc;
}

void DatasetObject::registerAsTest()
{
	auto funcobj = makeShared<FunctionObject>(
		"as_test",
		makeShared<ListObject>(),
		nullptr,
		true,
		nullptr
	);
	attributes["as_test"] = funcobj;
	auto cfunc = [&](const pointer& self, const pointer& listobj, const pointer& envir) -> pointer {
		assert(listobj->getType() == MType::List);
		assert(envir->getType() == MType::Environment);
		assert(self->getType() == MType::Dataset);
		auto selfObj = (DatasetObject*)(self.get());
		selfObj->asTest();
		return makeShared<NoneObject>();
		};
	funcobj->cfunc = cfunc;
}

void DatasetObject::registerAsTrain()
{
	auto funcobj = makeShared<FunctionObject>(
		"as_train",
		makeShared<ListObject>(),
		nullptr,
		true,
		nullptr
	);
	attributes["as_train"] = funcobj;
	auto cfunc = [&](const pointer& self, const pointer& listobj, const pointer& envir) -> pointer {
		assert(listobj->getType() == MType::List);
		assert(envir->getType() == MType::Environment);
		assert(self->getType() == MType::Dataset);
		auto selfObj = (DatasetObject*)(self.get());
		selfObj->asTest();
		return makeShared<NoneObject>();
		};
	funcobj->cfunc = cfunc;
}

void DatasetObject::asTest()
{
	validsize = N;
}

void DatasetObject::asTrain()
{
	validsize = validsizeCache;
}

pointer BoolObject::__str__() const
{
	QString str = value ? "True" : "False";
	return makeShared<StringObject>(str);
}

pointer BoolObject::__ne__(const pointer& right) const
{
	auto rightType = right->getType();
	switch (rightType)
	{
	case MType::None: {
		return makeShared<BoolObject>(false);
		break;
	}
	case MType::Bool: {
		auto value = right->getValue().toBool() != this->value;
		return makeShared<BoolObject>(value);
		break;
	}
	default: {
		throw std::runtime_error("No matching operator: !=");
		break;
	}
	}
}

pointer BoolObject::__and__(const pointer& right) const
{
	auto rightType = right->getType();
	switch (rightType)
	{
	case MType::None: {
		return makeShared<BoolObject>(false);
		break;
	}
	case MType::Bool: {
		auto value = right->getValue().toBool() == this->value;
		return makeShared<BoolObject>(value);
		break;
	}
	default: {
		throw std::runtime_error("No matching operator: !=");
		break;
	}
	}
}

bool BoolObject::asBool() const
{
	return value;
}

pointer NoneObject::__ne__(const pointer& right) const
{
	return makeShared<BoolObject>(right->getType() != MType::None);
}

DictObject::DictObject() : MObject(MType::Dict)
{
}

DictObject::DictObject(QHash<pointer, pointer>&& other) : MObject(MType::Dict), hashtable(std::move(other))
{
}

DictObject::DictObject(const QHash<pointer, pointer>& other)
	: MObject(MType::Dict), hashtable(other)
{
}

pointer DictObject::__getitem__(const pointer& index) const
{
	auto iter = hashtable.find(index);
	if (iter != hashtable.end())
		return iter.value();
	return makeShared<NoneObject>();
}

void DictObject::__setitem__(const pointer& index, const pointer& object)
{
	hashtable[index] = object;
}

pointer DictObject::__ne__(const pointer& other) const
{
	auto type = other->getType();
	switch (type)
	{
	case MType::None: {
		return makeShared<BoolObject>(true);
		break;
	}
	default:
		throw std::runtime_error("the \"__ne__\" hasn't been implemented");
		break;
	}
	return nullptr;
}

pointer StringObject::__str__() const
{
	return makeShared<StringObject>(value);
}

pointer StringObject::__eq__(const pointer& r) const
{
	if (r->getType() != MType::String)
		return makeShared<BoolObject>(false);
	auto cond = value == r->getValue().toString();
	return makeShared<BoolObject>(cond);
}

QString StringObject::asString() const
{
	return value;
}

pointer IntObject::__str__() const
{
	return makeShared<StringObject>(QString::number(value));
}

pointer IntObject::__add__(const pointer& right) const
{
	if (right->getType() == MType::Float)
		return makeShared<FloatObject>(value + right->asDouble());
	return makeShared<IntObject>(value + right->asInt());
}

pointer IntObject::__ne__(const pointer& right) const
{
	return makeShared<BoolObject>(value != right->asInt());
}

pointer IntObject::__gt__(const pointer& right) const
{
	return makeShared<BoolObject>(asDouble() > right->asDouble());
}

pointer IntObject::__le__(const pointer& right) const
{
	return makeShared<BoolObject>(asDouble() <= right->asDouble());
}

pointer IntObject::__sub__(const pointer& right) const
{
	if (right->getType() == MType::Float)
		return makeShared<FloatObject>(value - right->asDouble());
	return makeShared<IntObject>(value - right->asInt());
}

pointer IntObject::__div__(const pointer& right) const
{
	auto rightValue = right->asDouble();
	if (rightValue == 0) throw std::runtime_error("Zero can't be the divisor");
	return makeShared<FloatObject>(value / rightValue);
}

int IntObject::asInt() const
{
	return value;
}

double IntObject::asDouble() const
{
	return value;
}

void FloatObject::setValue(QVariant& v) 
{ 
	value = v.toDouble(); 
}

pointer FloatObject::__str__() const
{
	return makeShared<StringObject>(QString::number(value));
}

pointer FloatObject::__iadd__(const pointer& right)
{
	value += right->asDouble();
	return makeShared<NoneObject>();
}

pointer FloatObject::__add__(const pointer& right) const
{
	return makeShared<FloatObject>(value + right->asDouble());
}

pointer FloatObject::__mul__(const pointer& right) const
{
	return makeShared<FloatObject>(value * right->asDouble());
}

pointer FloatObject::__gt__(const pointer& right) const
{
	return makeShared<BoolObject>(asDouble() > right->asDouble());
}

pointer FloatObject::__le__(const pointer& right) const
{
	return makeShared<BoolObject>(value <= right->asDouble());
}

pointer FloatObject::__sub__(const pointer& right) const
{
	return makeShared<FloatObject>(value - right->asDouble());
}

pointer FloatObject::__div__(const pointer& right) const
{
	auto rightValue = right->asDouble();
	if (rightValue == 0) throw std::runtime_error("Zero can't be the divisor");
	return makeShared<FloatObject>(value / rightValue);
}

double FloatObject::asDouble() const
{
	return value;
}

int FloatObject::asInt() const
{
	return (int)value;
}

pointer FunctionObject::__call__(const pointer& listobj, const pointer& envir) const
{
	// this->listobj里是形参表, 这里简单实现, 检查size拉倒
	assert(envir->getType() == MType::Environment);
	auto environment = (Environment*)(envir.get());
	assert(this->listobj->getType() == MType::List);
	assert(listobj->getType() == MType::List);
	auto flistobj = (ListObject*)(this->listobj.get());
	auto tlistobj = (ListObject*)(listobj.get());
	auto& flist = flistobj->getData();
	auto& tlist = tlistobj->getData();
	if (!isVariadic) {
		if (flist.size() != tlist.size())
			throw std::runtime_error("Parameter mismatch");
		for (size_t i = 0; i < flist.size(); i++) {
			QString name = flist[i]->asString();
			environment->assignHere(name, tlist[i]);
		}
	}
	else {
		if (flist.size() != 1) throw std::runtime_error("The parameter mapping is unclear");
		environment->assignHere(flist[0]->asString(), listobj);
	}
	return nullptr;
}
