#include "Parser.h"

using APointer = ANode::APointer;
void Parser::setData(const QPair<Graph, QHash<QString, GPointer>>& data,
	const QString& lossName, const QString& optName) {
	graph = data.first;
	ops = data.second;
	this->lossName = lossName;
	this->optimizerName = optName;
}

AstList Parser::parse() {
	AstList ret;
	ret.define = parseOperatorDefines();
	parseForwardAndBackward(ret);
	return ret;
}

void Parser::parseForwardAndBackward(AstList& astlist)
{
	auto opList = generateOpList();
	QVector<APointer> forwardStatements;
	QVector<APointer> backwardStatements;
	for (auto iter = opList.rbegin(); iter != opList.rend(); ++iter) {
		auto obj = *iter;
		assert(obj->getType() != GNodeType::Variable);
		QVector<APointer> inputs;
		QVector<APointer> boutputs;
		for (const auto& in : obj->getInputs()) {
			auto ref = in.toStrongRef();
			inputs.append(makeShared<VariableANode>(ref->getName()));
			boutputs.append(makeShared<VariableANode>(ref->getName() + "_grad"));
		}
		auto inputlist = makeShared<ListANode>(std::move(inputs));
		auto boutputlist = makeShared<ListANode>(std::move(boutputs));
		QVector<APointer> outputs;
		QVector<APointer> binputs;
		for (const auto& ou : obj->getNexts()) {
			outputs.append(makeShared<VariableANode>(ou->getName()));
			binputs.append(makeShared<VariableANode>(ou->getName() + "_grad"));
		}
		auto outputlist = makeShared<ListANode>(std::move(outputs));
		auto binputlist = makeShared<ListANode>(std::move(binputs));
		auto opCall = makeShared<OperatorCallANode>(obj->getName(), inputlist);
		forwardStatements.append(makeShared<InitOrAccumulateANode>(outputlist, opCall));
		auto bopCall = makeShared<OperatorCallANode>(obj->getName(), binputlist);
		backwardStatements.append(makeShared<InitOrAccumulateANode>(boutputlist, bopCall));
	}
	std::reverse(backwardStatements.begin(), backwardStatements.end());
	forwardStatements.append(parseLoss(true));
	auto b = parseLoss(false);
	b.append(backwardStatements);
	auto forwardBlock = makeShared<BlockANode>(std::move(forwardStatements));
	auto backwardBlock = makeShared<BlockANode>(std::move(b));
	astlist.forward = forwardBlock;
	astlist.backward = backwardBlock;
}

QVector<GPointer> Parser::generateOpList()
{
	QVector<GPointer> ops;
	QSet<QString> opNames;
	for (auto& node : graph.outputs) {
		QStack<GPointer> temp;
		temp.push(node);
		while (!temp.isEmpty()) {
			auto n = temp.pop();
			if (n->getType() != GNodeType::Variable) {
				auto name = n->getName();
				auto iter = opNames.find(name);
				if (iter == opNames.end()) {
					ops.push_back(n);
					opNames.insert(name);
				}
			}
			// 应该可以塞到内层if里，不塞也没关系
			auto& in = n->getInputs();
			for (auto it = in.rbegin(); it != in.rend(); ++it)
				temp.push((*it).toStrongRef());
		}
	}
	return ops;
}

QVector<APointer> Parser::parseLoss(bool isForward)
{
	QVector<APointer> preds;
	QVector<APointer> reals;
	QVector<APointer> losses;
	QVector<APointer> grads;
	for (const auto& o : graph.outputs) {
		assert(o->getType() == GNodeType::Variable);
		preds.append(makeShared<VariableANode>(o->getName()));
		reals.append(makeShared<VariableANode>(o->getName() + "_real"));
		losses.append(makeShared<VariableANode>(o->getName() + "_loss"));
		grads.append(makeShared<VariableANode>(o->getName() + "_grad"));
	}
	auto predlist = makeShared<ListANode>(std::move(preds));
	auto reallist = makeShared<ListANode>(std::move(reals));
	auto call = makeShared<LossFunctionCallANode>(lossName, predlist, reallist);
	if (isForward) {
		auto left = makeShared<ListANode>(std::move(losses));
		return { makeShared<InitOrAccumulateANode>(left, call) };
	}
	else {
		auto left = makeShared<ListANode>(std::move(grads));
		return { makeShared<InitOrAccumulateANode>(left, call) };
	}
}

APointer Parser::parseOperatorDefines() {
	QVector<APointer> statements; // 收集所有语句
	// 1.收集所有定义
	for (const auto& op : ops) {
		auto type = op->getType();
		switch (type)
		{
		case GNodeType::LinearOp: {
			auto obj = (LinearOperatorNode*)(op.get());
			StringIntHash configData;
			configData["I"] = obj->I;
			configData["O"] = obj->O;
			QString name = "LinearOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::Conv2DOp: {
			auto obj = (Conv2DOperatorNode*)(op.get());
			StringIntHash configData;
			configData["H"] = obj->H;
			configData["W"] = obj->W;
			configData["OH"] = obj->OH;
			configData["OW"] = obj->OW;
			configData["I"] = obj->I;
			configData["O"] = obj->O;
			configData["K"] = obj->K;
			configData["stride"] = obj->stride;
			configData["padding"] = obj->padding;
			QString name = "Conv2DOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::ReLUOp: {
			auto obj = (ReluOperatorNode*)(op.get());
			QString name = "ReLUOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name);
			statements.append(d);
			break;
		}
		case GNodeType::MaxPool2DOp: {
			auto obj = (MaxPool2DOperatorNode*)(op.get());
			StringIntHash configData;
			configData["H"] = obj->H;
			configData["W"] = obj->W;
			configData["OH"] = obj->OH;
			configData["OW"] = obj->OW;
			configData["C"] = obj->C;
			configData["K"] = obj->K;
			configData["stride"] = obj->stride;
			configData["padding"] = obj->padding;
			QString name = "MaxPool2DOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::Variable:
		default:
			break;
		}
	}
	statements.append(parseLossFuntionDefine());
	return makeShared<BlockANode>(std::move(statements));
}

APointer Parser::parseLossFuntionDefine()
{
	return makeShared<LossFuntionDefineANode>(lossName);
}
