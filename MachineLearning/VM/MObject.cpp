#include "MObject.h"

using pointer = MObject::pointer;
inline OperatorObject::OperatorObject(const QString& opName, StringIntHash&& configData) : MObject(MType::Operator)
{
	if (opName == "LinearOperator") {
		size_t I = configData["I"];
		size_t O = configData["O"];
		op = makeShared<LinearOp>(LinearOp::LinearConfitData{ I, O });
	}
	else if (opName == "Conv2DOperator") {
		size_t H = configData["H"];
		size_t W = configData["W"];
		size_t I = configData["I"];
		size_t O = configData["O"];
		size_t OH = configData["OH"];
		size_t OW = configData["OW"];
		size_t K = configData["K"];
		size_t stride = configData["stride"];
		size_t padding = configData["padding"];
		op = makeShared<Conv2DOp>(Conv2DOp::Conv2DConfigData{ H, W, OH, OW, I, O, K, stride, padding });
	}
	else if (opName == "ReLUOperator") {
		op = makeShared<ReLUOp>();
	}
	else if (opName == "MaxPool2DOperator") {
		size_t H = configData["H"];
		size_t W = configData["W"];
		size_t C = configData["C"];
		size_t OH = configData["OH"];
		size_t OW = configData["OW"];
		size_t K = configData["K"];
		size_t stride = configData["stride"];
		size_t padding = configData["padding"];
		op = makeShared<MaxPool2DOp>(MaxPool2DOp::MaxPoolConfigData{ H, W, OH, OW, C, K, stride });
	}
}

inline pointer OperatorObject::getParams() {
	auto lists = op->getParams();
	QVector<pointer> outerlist;
	for (const auto& list : lists) {
		assert(list.size() == 4);
		QVector<pointer> innerlist;
		for (size_t i = 0; i < list.size(); i++) {
			innerlist.push_back(makeShared<MatrixObject>(*list[i]));
		}
		auto l = makeShared<ListObject>(std::move(innerlist));
		outerlist.push_back(l);
	}
	return makeShared<ListObject>(std::move(outerlist));
}

inline pointer OperatorObject::forward(pointer list) {
	assert(list->getType() == MType::List);
	auto l = (ListObject*)(list.get());
	QVector<Matrix*> d;
	for (auto& p : l->getData()) {
		assert(p->getType() == MType::Matrix);
		d.append(((MatrixObject*)(p.get()))->matrix_ptr());
	}
	auto ret = op->forward(d);
	QVector<pointer> rlist;
	for (auto& r : ret)
		rlist.append(makeShared<MatrixObject>(r));
	return makeShared<ListObject>(std::move(rlist));
}

inline void Environment::setParentEnvir(pointer parent) {
	assert(parent->getType() == MType::Environment);
	this->parentEnvironment = parent;
}

inline pointer Environment::getObject(const QString& name) {
	pointer ret = nullptr;
	// 1.找自己
	auto iter = vars.find(name);
	if (iter != vars.end())
		ret = iter.value();
	// 2.递归找父环境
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
	assert(ret != nullptr);
	return ret;
}

inline void Environment::assignHere(const QString& name, pointer object) {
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

inline pointer MatrixObject::__iadd__(pointer other) const {
	auto type = other->getType();
	pointer result = nullptr;
	switch (type)
	{
	case MType::Matrix: {
		auto obj = (MatrixObject*)(other.get());
		launchAddInPlace(data_gpu(), obj->data_gpu(), data.rows(), data.cols());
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
