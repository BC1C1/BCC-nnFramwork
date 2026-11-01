#include "Parser.h"

using APointer = ANode::APointer;
void Parser::setData(const QPair<Graph, QHash<QString, GPointer>>& data,
	const QString& optName, const QHash<QString, QString>& lossConfig, size_t epochs,
	const QStringList& portNameList, const QHash<InsertPoint, APointer>& insertHooks) {
	graph = data.first;
	ops = data.second;
	this->lossConfig = lossConfig;
	this->optimizerName = optName;
	this->epochs = epochs;
	this->portNameList = portNameList;
	this->hooks = insertHooks;
}

APointer Parser::parse() {
	//AstList ret;
	//ret.define = parseOperatorDefines();
	//parseForwardAndBackward(ret);
	//auto loop = makeTrainTemplate(ret, true);
	//auto define = (BlockANode*)(ret.define.get());
	//auto statements = define->statements;
	//statements.append(loop);
	//return makeShared<BlockANode>(std::move(statements));
	auto ret = parseOperatorDefines();
	makePipeLine();
	ret.append(pipeline);
	return makeShared<BlockANode>(std::move(ret)); 
}

void Parser::makePipeLine()
{
	auto handle1 = makeTrainTemplate();
	auto handle2 = makePridectTemplate();
	pipeline.append(handle1.block->expand());
	pipeline.append(handle2.block->expand());
}

void Parser::parseForwardAndBackward(AstList& astlist, bool isLoss)
{
	auto opList = generateOpList();
	QVector<APointer> forwardStatements;
	QVector<APointer> backwardStatements;
	for (auto iter = opList.begin(); iter != opList.end(); ++iter) {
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
		forwardStatements.append(makeShared<AssignmentANode>(outputlist, opCall));
		auto bopCall = makeShared<OperatorCallANode>(obj->getName(), binputlist, false);
		backwardStatements.append(makeShared<InitOrAccumulateANode>(boutputlist, bopCall));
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

TemplateHandle Parser::makePridectTemplate()
{	
//	dataset.reset_valid_batch				# 保证上一次清理不如保证启动前清理
//	batch_dict = dataset.next_valid_batch
//  while batch_dict != None:
//		x = batch_dict["x"]
//		y_real = batch_dict["y_real"]
//		forward()
//		# 这里外部逻辑插入，观察一次，外部计算
//		batch_dict = dataset.next_valid_batch

	// 提供一套空hook防止报错
	auto hook = QSharedPointer<QHash<QString, APointer>>::create();
	(*hook)["before_phase1"] = makeShared<BlockANode>();
	(*hook)["after_phase1"] = makeShared<BlockANode>();
	(*hook)["before_phase2"] = makeShared<BlockANode>();
	(*hook)["after_phase2"] = makeShared<BlockANode>();

	// condition
	auto condition = makeShared<Binary>(BinaryOp::NE,
		makeShared<VariableANode>("!batch_dict"), makeShared<NoneANode>());

	// body
	// phase1: assign, first collect all names, then assign
	// 插入点
	QVector<APointer> statements;
	statements.append(makeShared<InsertPointANode>("before_phase1"));
	QSet<QString> varNames;
	for (const auto& p : ops.values()) {
		for (const auto& varNode : p->getInputs()) {
			varNames.insert(varNode.toStrongRef()->getName());
		}
		for (const auto& varNode : p->getNexts()) {
			varNames.insert(varNode->getName());
		}
	}
	for (const auto& name : varNames) {
		auto index = makeShared<IndexANode>(makeShared<VariableANode>("!batch_dict"),
			makeShared<StringANode>(name));
		auto assign = makeOneLeftAssign(name, index);
		statements.append(assign);
	}
	// 插入点
	statements.append(makeShared<InsertPointANode>("after_phase1"));
	// forward
	AstList temp;
	parseForwardAndBackward(temp, false);
	statements.append(temp.forward);
	auto backward = makeShared<BlockANode>();
	statements.append(backward);
	// phase2 : next_batch 
	// 插入点
	statements.append(makeShared<InsertPointANode>("before_phase2"));
	auto nextbatch = makeOneLeftAssign("!batch_dict", 
		makeSimpleAttrNode("!dataset", "next_valid_batch"));
	statements.append(nextbatch);
	// 插入点
	statements.append(makeShared<InsertPointANode>("after_phase2"));
	auto whileBlock = makeShared<BlockANode>(std::move(statements));
	auto whiletemplate = makeShared<TemplateBlockANode>(whileBlock, hook);
	auto whileNode = makeShared<WhileANode>(condition, whiletemplate);

	auto nomeansAssign = makeOneLeftAssign("!!!", makeSimpleAttrNode("!dataset", "reset_valid_batch"));
	auto nextbatch1 = makeOneLeftAssign("!batch_dict",
		makeSimpleAttrNode("!dataset", "next_valid_batch"));
	QVector<APointer> retStatements{ nomeansAssign, nextbatch1, whileNode };
	auto block = makeShared<BlockANode>(std::move(retStatements));
	return TemplateHandle{ block, hook };
}

QVector<GPointer> Parser::generateOpList()
{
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

		if (n->getType() != GNodeType::Variable)
			result.append(n);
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
			auto lossFunctionName = lossConfig[outputName];
			auto realName = naming::real(outputName); // outputName + "_real"; 
			auto lossName = naming::loss(outputName);// outputName + "_loss";
			auto predObj = makeShared<VariableANode>(outputName);
			auto lossObj = makeShared<VariableANode>(lossName);
			QVector<APointer> losslist{ lossObj };
			auto left = makeShared<ListANode>(std::move(losslist));
			auto realObj = makeShared<VariableANode>(realName);
			auto call = makeShared<LossFunctionCallANode>(lossFunctionName, predObj, realObj);
			forwardStatement.append(makeShared<InitOrAccumulateANode>(left, call));
		}
		return forwardStatement;
	}
	else {
		QVector<APointer> backwardStatement;
		for (const auto& o : graph.outputs) {
			assert(o->getType() == GNodeType::Variable);
			auto outputName = o->getName();
			auto lossName = lossConfig[outputName];
			auto realName = naming::real(outputName); // outputName + "_real"; 
			auto gradName = naming::grad(outputName); // outputName + "_grad";
			auto predObj = makeShared<VariableANode>(outputName);
			auto gradObj = makeShared<VariableANode>(gradName);
			QVector<APointer> gradlist{ gradObj };
			auto left = makeShared<ListANode>(std::move(gradlist));
			auto realObj = makeShared<VariableANode>(realName);
			auto call = makeShared<LossFunctionCallANode>(lossName, predObj, realObj); 
			backwardStatement.append(makeShared<InitOrAccumulateANode>(left, call));
		}
		return backwardStatement;
	}
}

QVector<APointer> Parser::parseOperatorDefines() {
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
	statements.append(parseOptimizerDefine());
	return statements;
}

QVector<APointer> Parser::parseLossFuntionDefine()
{
	QVector<APointer> ret;
	for (auto iter = lossConfig.begin(); iter != lossConfig.end(); ++iter) {
		ret.append(makeShared<LossFuntionDefineANode>(iter.value(), iter.key()));
	}
	return ret;
}

APointer Parser::parseOptimizerDefine()
{
	auto namelist = ops.keys();
	return makeShared<OptimizerDefineANode>(optimizerName, std::move(namelist));
}

APointer Parser::makeInnerLoop(QSharedPointer<QHash<QString, APointer>> hook)
{
	//										<- before outerloop					
	// i = 0																	
	// while (i != epochs):														
	//										<- before innerloop					batch_dict = dataset.next_valid_batch
	//  batch_dict = dataset.next_batch											while batch_dict != None:
	//  while batch_dict != None:													x = batch_dict["x"]
	//										<- before train							y_real = batch_dict["y_real"]
	//   clear()																	forward()
	//   x = batch_dict["x"]														# 这里外部逻辑插入，观察一次，外部计算
	//   y_real = batch_dict["y_real"]												batch_dict = dataset.next_valid_batch
	//   ...																	dataset.reset_valid_batch
	//   forward()															
	//   backward()			
	//										<- before update(after backward)  
	//   update()
	//   batch_dict = dataset.next_batch
	//										<- end of innerloop	
	//  dataset.reset_batch
	//  i += 1
	//										<- end of outerloop
	//										<- out of outerloop
	// 本函数做begin行到end行

	// 清理+赋值
	QVector<APointer> statements;
	//auto& beforePhase1list = ((BlockANode*)(hooks[InsertPoint::PHASE1_HEAD].get()))->statements;
	//phase1list.append(beforePhase1list);
	statements.append(makeShared<InsertPointANode>("before_phase1"));
	(*hook)["before_phase1"] = makeShared<BlockANode>();
	QSet<QString> varNames;
	for (const auto& p : ops.values()) {
		for (const auto& varNode : p->getInputs()) {
			varNames.insert(varNode.toStrongRef()->getName());
		}
		for (const auto& varNode : p->getNexts()) {
			varNames.insert(varNode->getName());
		}
	}
	for (const QString& needToClear : varNames) {
		statements.append(makeShared<ToUndefineANode>(naming::grad(needToClear)));
	}
	for (const auto& name : portNameList) {
		auto dataset = makeShared<VariableANode>("!batch_dict");
		auto index = makeShared<StringANode>(name);
		auto indexNode = makeShared<IndexANode>(dataset, index);
		auto assign = makeOneLeftAssign(name, indexNode);
		statements.append(assign);
	}
	statements.append(makeShared<InsertPointANode>("after_phase1"));
	(*hook)["after_phase1"] = makeShared<BlockANode>();

	AstList astlist;
	parseForwardAndBackward(astlist, true);
	statements.append(astlist.forward);
	statements.append(astlist.backward);

	// 更新+batch_dict = dataset.next_batch
	statements.append(makeShared<InsertPointANode>("before_phase2"));
	(*hook)["before_phase2"] = makeShared<BlockANode>();
	auto dataset = makeShared<VariableANode>("!dataset");
	auto attr = makeShared<AttributeANode>(dataset, "next_batch");
	auto assign = makeOneLeftAssign("!batch_dict", attr);
	auto update = makeShared<OptimizerCallANode>(optimizerName);
	statements.append(update);
	statements.append(assign);
	statements.append(makeShared<InsertPointANode>("after_phase2"));
	(*hook)["after_phase2"] = makeShared<BlockANode>();
	auto whileBlock = makeShared<BlockANode>(std::move(statements));
	auto whileTemplateBlock = makeShared<TemplateBlockANode>(whileBlock, hook);

	// condition
	auto next_batch = makeShared<VariableANode>("!batch_dict");
	auto none = makeShared<NoneANode>();
	auto binary = makeShared<Binary>(BinaryOp::NE, next_batch, none);

	return makeShared<WhileANode>(binary, whileTemplateBlock);
}

TemplateHandle Parser::makeTrainTemplate()
{
	auto hook = QSharedPointer<QHash<QString, APointer>>::create();
	// 只是一个for循环，内部两组语句：赋值和内层while语句
	// 初始化一个变量
	auto epochrightvalue = makeShared<IntANode>(epochs);
	auto epochassign = makeOneLeftAssign("!epochs", epochrightvalue);
	auto valueObj = makeShared<IntANode>(0);
	auto assign = makeOneLeftAssign("!outerLoopVar", valueObj);
	QVector<APointer> t{ epochassign, assign };
	t.append(makeShared<InsertPointANode>("init"));
	(*hook)["init"] = makeShared<BlockANode>();
	auto init = makeShared<BlockANode>(std::move(t));
	auto templateinit = makeShared<TemplateBlockANode>(init, hook);
	// condition
	auto left = makeShared<VariableANode>("!outerLoopVar");
	auto right = makeShared<VariableANode>("!epochs");
	auto condition = makeShared<Binary>(BinaryOp::NE, left, right);

	// body
	QVector<APointer> statements;
	statements.append(makeShared<InsertPointANode>("before_body"));
	(*hook)["before_body"] = makeShared<BlockANode>();
	auto attr = makeSimpleAttrNode("!dataset", "next_batch");
	auto assign1 = makeOneLeftAssign("!batch_dict", attr);
	statements.append(assign1);
	for (const auto& p : graph.outputs) {
		auto name = naming::loss(p->getName());
		statements.append(makeShared<ToUndefineANode>(name));
	}

	statements.append(makeInnerLoop(hook));
	// dataset.reset_batch
	auto attr1 = makeSimpleAttrNode("!dataset", "reset_batch");
	auto nomeansAssign = makeOneLeftAssign("!!!", attr1);
	statements.append(nomeansAssign);
	// i = i + 1
	auto left2 = makeShared<VariableANode>("!outerLoopVar");
	auto right2 = makeShared<IntANode>(1);
	auto add = makeShared<Binary>(BinaryOp::ADD, left2, right2);
	auto addassign = makeOneLeftAssign("!outerLoopVar", add);
	statements.append(addassign);

	statements.append(makeShared<InsertPointANode>("after_body"));
	(*hook)["after_body"] = makeShared<BlockANode>();

	auto body = makeShared<BlockANode>(std::move(statements));
	auto templateBody = makeShared<TemplateBlockANode>(body, hook);
	auto whileNode = makeShared<WhileANode>(condition, templateBody);
	auto forNode = makeShared<ForANode>(templateinit, whileNode);
	auto finalBlock = makeShared<BlockANode>(QVector<APointer>{forNode});
	return TemplateHandle{ finalBlock, hook };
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

APointer Parser::makeObservePoint(const QStringList& stringlist)
{
	return makeShared<ObserveANode>(stringlist);
}


