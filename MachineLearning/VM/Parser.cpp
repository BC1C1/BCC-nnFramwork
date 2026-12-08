#include "Parser.h"

using APointer = ANode::APointer;

void Parser::setData(const GraphDataConfig& config)
{
	graph = config.graph;
	ops = config.ops;
	lossConfig = config.lossConfig;
	optimizerWithConfig = config.optimizerWithConfig;
	portNameList = config.portNameList;
}

void Parser::parseForwardAndBackward(AstList& astlist, bool isLoss)
{
	if (oplistcache.isEmpty()) {
		oplistcache = generateOpList();
	}
	QVector<APointer> forwardStatements;
	QVector<APointer> backwardStatements;
	for (auto iter = oplistcache.begin(); iter != oplistcache.end(); ++iter) {
		auto obj = *iter;
		assert(obj->getType() != GNodeType::Variable);
		QVector<APointer> inputs;
		QVector<APointer> boutputs;
		for (const auto& in : obj->getInputs()) {
			auto ref = in.toStrongRef();
			inputs.append(makeShared<VariableANode>(ref->getName()));
			boutputs.append(makeShared<VariableANode>(naming::grad(ref->getName())));
		}
		auto inputlist = makeShared<ListANode>(std::move(inputs));
		auto boutputlist = makeShared<ListANode>(std::move(boutputs));
		QVector<APointer> outputs;
		QVector<APointer> binputs;
		for (const auto& ou : obj->getNexts()) {
			outputs.append(makeShared<VariableANode>(ou->getName()));
			binputs.append(makeShared<VariableANode>(naming::grad(ou->getName())));
		}
		auto outputlist = makeShared<ListANode>(std::move(outputs));
		auto binputlist = makeShared<ListANode>(std::move(binputs));
		auto opCall = makeShared<OperatorCallANode>(obj->getName(), inputlist, true);
		forwardStatements.append(makeShared<AssignmentANode>(outputlist, opCall, true));
		auto bopCall = makeShared<OperatorCallANode>(obj->getName(), binputlist, false);
		backwardStatements.append(makeShared<InitOrAccumulateANode>(boutputlist, bopCall, true));
	}
	std::reverse(backwardStatements.begin(), backwardStatements.end());
	if (isLoss) {
		forwardStatements.append(parseLoss(true));
		auto b = parseLoss(false);
		b.append(backwardStatements);
		backwardStatements = b;
	}
	auto forwardBlock = makeShared<BlockANode>(std::move(forwardStatements));
	auto backwardBlock = makeShared<BlockANode>(std::move(backwardStatements));
	astlist.forward = forwardBlock;
	astlist.backward = backwardBlock;
}

QStringList Parser::getAllPortNames()
{
	return portNameList;
}

QStringList Parser::getIntermediateVars()
{
	QSet<QString> varNames;
	for (const auto& p : ops.values()) {
		for (const auto& varNode : p->getInputs()) {
			varNames.insert(varNode.toStrongRef()->getName());
		}
		for (const auto& varNode : p->getNexts()) {
			varNames.insert(varNode->getName());
		}
	}
	QStringList ret;
	for (const auto& n : varNames)
		ret.append(n);
	return ret;
}

QVector<GPointer> Parser::generateOpList()
{
	size_t id = 0;

	QSet<GPointer> visited;
	QSet<GPointer> onStack;
	QVector<GPointer> result;

	std::function<void(GPointer)> dfs = [&](GPointer n) {
		if (visited.contains(n)) return;
		if (onStack.contains(n)) throw std::runtime_error("cycle");

		onStack.insert(n);

		for (auto p : n->getInputs()) {
			dfs(p.toStrongRef());
		}

		onStack.remove(n);
		visited.insert(n);

		if (n->getType() != GNodeType::Variable) {
			result.append(n);
			QString name = n->getBaseName() + QString("_%1").arg(id++);
			n->setName(name);
		}
	};
	for (auto p : graph.outputs)
		dfs(p);

	return result;
}

QVector<APointer> Parser::parseLoss(bool isForward)
{
	if (isForward) {
		QVector<APointer> forwardStatement;
		for (const auto& o : graph.outputs) {
			assert(o->getType() == GNodeType::Variable);
			auto outputName = o->getName();
			auto lossFunctionName = lossConfig[outputName].name;
			auto realName = naming::real(outputName); 
			auto lossName = naming::loss(outputName);
			auto predObj = makeShared<VariableANode>(outputName);
			auto lossObj = makeShared<VariableANode>(lossName);
			QVector<APointer> losslist{ lossObj };
			auto left = makeShared<ListANode>(std::move(losslist));
			auto realObj = makeShared<VariableANode>(realName);
			auto call = makeShared<LossFunctionCallANode>(lossFunctionName, predObj, realObj, true);
			forwardStatement.append(makeShared<AssignmentANode>(left, call, true));
		}
		return forwardStatement;
	}
	else {
		QVector<APointer> backwardStatement;
		for (const auto& o : graph.outputs) {
			assert(o->getType() == GNodeType::Variable);
			auto outputName = o->getName();
			auto lossName = lossConfig[outputName].name;
			auto realName = naming::real(outputName);
			auto gradName = naming::grad(outputName);
			auto predObj = makeShared<VariableANode>(outputName);
			auto gradObj = makeShared<VariableANode>(gradName);
			QVector<APointer> gradlist{ gradObj };
			auto left = makeShared<ListANode>(std::move(gradlist));
			auto realObj = makeShared<VariableANode>(realName);
			auto call = makeShared<LossFunctionCallANode>(lossName, predObj, realObj, false); 
			backwardStatement.append(makeShared<InitOrAccumulateANode>(left, call, true));
		}
		return backwardStatement;
	}
}

QVector<APointer> Parser::parseAllDefines() {
	QVector<APointer> statements; // 收集所有语句
	// 1.收集所有定义
	auto opsList = ops.values();
	std::sort(opsList.begin(), opsList.end(),
		[](const GPointer& a, const GPointer& b) {
			return a->getName() < b->getName();
		});
	for (const auto& op : opsList) {
		auto type = op->getType();
		switch (type)
		{
		case GNodeType::LinearOp: {
			auto obj = (LinearOperatorNode*)(op.get());
			QVariantHash configData;
			configData["I"] = obj->I;
			configData["O"] = obj->O;
			QString name = "LinearOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::Conv2DOp: {
			auto obj = (Conv2DOperatorNode*)(op.get());
			QVariantHash configData;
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
		case GNodeType::GeLUOp: {
			auto obj = (GeluOperatorNode*)(op.get());
			QString name = "GeLUOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name);
			statements.append(d);
			break;
		}
		case GNodeType::MaxPool2DOp: {
			auto obj = (MaxPool2DOperatorNode*)(op.get());
			QVariantHash configData;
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
		case GNodeType::AvgPool2DOp: {
			auto obj = (AvgPool2DOperatorNode*)(op.get());
			QVariantHash configData;
			configData["H"] = obj->H;
			configData["W"] = obj->W;
			configData["OH"] = obj->OH;
			configData["OW"] = obj->OW;
			configData["C"] = obj->C;
			configData["K"] = obj->K;
			configData["stride"] = obj->stride;
			configData["padding"] = obj->padding;
			configData["isCount"] = obj->isCountPad;
			QString name = "AvgPool2DOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::FlattenOp: {
			auto obj = (FlattenOperatorGNode*)(op.get());
			QString name = "FlattenOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name);
			statements.append(d);
			break;
		}
		case GNodeType::AddOp: {
			auto obj = (AddOpGNode*)(op.get());
			QString name = "AddOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name);
			statements.append(d);
			break;
		}
		case GNodeType::Matmul: {
			auto obj = (MatmulOperatorNode*)(op.get());
			QString name = "MatmulOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name);
			statements.append(d);
			break;
		}
		case GNodeType::MatTranspose: {
			auto obj = (MatTransposeNode*)(op.get());
			QString name = "MatTransposeOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name);
			statements.append(d);
			break;
		}
		case GNodeType::BatchNorm: {
			auto obj = (BatchNormGNode*)(op.get());
			QString name = "BatchNormOperator";
			QVariantHash configData;
			configData["C"] = obj->C;
			configData["m"] = obj->m;
			configData["e"] = obj->eps;
			auto d = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::LayerNorm: {
			auto obj = (LayerNormGNode*)(op.get());
			QString name = "LayerNormOperator";
			QVariantHash configData;
			configData["e"] = obj->eps;
			auto d = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::Embedding: {
			auto obj = (EmbeddingGNode*)(op.get());
			QString name = "EmbeddingOperator";
			QVariantHash configData;
			configData["V"] = obj->V;
			configData["D"] = obj->D;
			auto d = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::Attention: {
			auto obj = (AttentionGNode*)(op.get());
			QString name = "AttentionOperator";
			QVariantHash configData;
			configData["H"] = obj->H;
			auto d = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::Param: {
			auto obj = (ParamOperatorNode*)(op.get());
			QString name = "ParamOperator";
			QVariantHash configData;
			configData["type"] = QVariant::fromValue(obj->type);
			configData["config"] = QVariant::fromValue(obj->config);
			auto d = makeShared<OperatorDefineANode>(name, op->getName(), std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::Dropout: {
			auto obj = (DropoutGNode*)(op.get());
			QString name = "DropoutOperator";
			QVariantHash configData;
			configData["p"] = obj->p;
			auto d = makeShared<OperatorDefineANode>(name, op->getName(), std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::Variable:
		default:
			break;
		}
	}
	statements.append(parseLossFuntionDefine());
	statements.append(parseOptimizerDefine());
	return statements;
}

QVector<APointer> Parser::parseLossFuntionDefine()
{
	QVector<APointer> ret;
	for (auto iter = lossConfig.begin(); iter != lossConfig.end(); ++iter) {
		ret.append(makeShared<LossFuntionDefineANode>(iter.value().name, iter.key(), iter.value().config));
	}
	return ret;
}

APointer Parser::parseOptimizerDefine()
{
	//auto namelist = ops.keys();
	QList<QString> namelist;
	for (const auto& p : ops.values()) {
		namelist.append(p->getName());
	}
	return makeShared<OptimizerDefineANode>
		(optimizerWithConfig.name, std::move(namelist), optimizerWithConfig.config);
}

APointer Parser::makeOneLeftAssign(const QString& name, APointer right)
{
	auto left = makeShared<ListANode>(QVector<APointer>{makeShared<VariableANode>(name)});
	return makeShared<AssignmentANode>(left, right, false);
}

APointer Parser::makeSimpleAttrNode(const QString& callerName, const QString& attributeName)
{
	return makeShared<AttributeANode>(makeShared<VariableANode>(callerName), attributeName);
}


