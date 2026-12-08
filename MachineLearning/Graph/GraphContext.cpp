#include "GraphContext.h"

FakeTensor GraphContext::makeInput(const QString& name)
{
	auto obj = makeShared<VariableNode>(name);
	graph.inputs.insert(obj);
	return makeTensor(obj);
}

FakeTensor GraphContext::makeParam(const QString& name, const std::vector<size_t>& shape, InitConfig config, OptimizerConfig type)
{
	ParamInitConfig c = { shape, config };
	auto param = makeShared<VariableNode>(name);
	params.append(param);
	auto op = makeShared<ParamOperatorNode>(type, c);
	static int a = 0;
	QString opName = QString("Param_%1").arg(a);
	a++;
	registerOperator(op, opName);
	auto iter = freeParamsInitConfig.find(name);
	if (iter != freeParamsInitConfig.end()) throw std::runtime_error("Duplicate variable");
	freeParamsInitConfig[name] = c;
	auto result = op->forward(param);
	return makeTensor(result);
}

void GraphContext::addOutput(FakeTensor t, const QString& name)
{
	t.active->setName(name);
	graph.outputs.insert(t.active);
}

FakeTensor GraphContext::makeTensor(GPointer active)
{
	return FakeTensor(this, active);
}

void GraphContext::registerOperator(GPointer obj, const QString& name)
{
	obj->setName(name);
	auto iter = layers.find(name);
	if (iter == layers.end())
		layers[name] = obj;
	else throw std::runtime_error("layer already exists: " + name.toStdString());
}
