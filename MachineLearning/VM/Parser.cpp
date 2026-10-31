#include "Parser.h"

using APointer = ANode::APointer;
void Parser::setData(const QPair<Graph, QHash<QString, GPointer>>& data,
	const QString& optName, const QHash<QString, QString>& lossConfig, size_t epochs,
	const QStringList& portNameList) {
	graph = data.first;
	ops = data.second;
	this->lossConfig = lossConfig;
	this->optimizerName = optName;
	this->epochs = epochs;
	this->portNameList = portNameList;
}

APointer Parser::parse() {
	AstList ret;
	ret.define = parseOperatorDefines();
	parseForwardAndBackward(ret);
	auto loop = makeOuterLoop(ret, true);
	auto define = (BlockANode*)(ret.define.get());
	auto statements = define->statements;
	statements.append(loop);
	return makeShared<BlockANode>(std::move(statements));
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
		forwardStatements.append(makeShared<AssignmentANode>(outputlist, opCall));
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
	if (isForward) {
		QVector<APointer> forwardStatement;
		for (const auto& o : graph.outputs) {
			assert(o->getType() == GNodeType::Variable);
			auto outputName = o->getName();
			auto lossFunctionName = lossConfig[outputName];
			auto realName = outputName + "_real";
			auto lossName = outputName + "_loss";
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
			auto realName = outputName + "_real";
			auto gradName = outputName + "_grad";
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
	statements.append(parseOptimizerDefine());
	return makeShared<BlockANode>(std::move(statements));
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

APointer Parser::makeInnerLoop(AstList& astlist, bool isTrain)
{
	// 先忽略isTrain
	//													<- before outerloop
	// i = 0
	// while (i != epochs):					
	//													<- before innerloop
	//  batch_dict = dataset.next_batch
	//  while batch_dict != None:			
	//													<- before train
	//   clear()						
	//   x = batch_dict["x"]
	//   y_real = batch_dict["y_real"]		
	//   ...								
	//   forward()
	//   backward()
	//													<- before update(after backward)
	//   update()
	//   batch_dict = dataset.next_batch
	//													<- end of innerloop	
	//  dataset.reset_batch
	//  i += 1
	//													<- end of outerloop
	//													<- out of outerloop
	// 本函数做begin行到end行

	// 清理+赋值
	QVector<APointer> phase1list;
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
		phase1list.append(makeShared<ToUndefineANode>(needToClear + "_grad"));
	}
	for (const auto& name : portNameList) {
		auto nameNode = makeShared<VariableANode>(name);
		auto nameNodelist = makeShared<ListANode>(QVector<APointer>{ nameNode });
		auto dataset = makeShared<VariableANode>("!batch_dict");
		auto index = makeShared<StringANode>(name);
		auto indexNode = makeShared<IndexANode>(dataset, index);
		auto assign = makeShared<AssignmentANode>(nameNodelist, indexNode, false);
		phase1list.append(assign);
	}

	// debug
	auto batchcntadd = makeShared<Binary>(BinaryOp::ADD, makeShared<VariableANode>("batch_cnt"), makeShared<IntANode>(1));
	auto batchcntlist = makeShared<ListANode>(QVector<APointer>{makeShared<VariableANode>("batch_cnt")});
	auto batchcntassign = makeShared<AssignmentANode>(batchcntlist, batchcntadd, false);
	phase1list.append(batchcntassign);

	auto phase1 = makeShared<BlockANode>(std::move(phase1list));

	// 更新+batch_dict = dataset.next_batch
	auto batch_dict = makeShared<VariableANode>("!batch_dict");
	auto assignlist = makeShared<ListANode>(QVector<APointer>{ batch_dict });
	auto dataset = makeShared<VariableANode>("!dataset");
	auto attr = makeShared<AttributeANode>(dataset, "next_batch");
	auto assign = makeShared<AssignmentANode>(assignlist, attr, false);
	auto update = makeShared<OptimizerCallANode>(optimizerName);
	QVector<APointer> phase2list{ update, assign };
	auto phase2 = makeShared<BlockANode>(std::move(phase2list));

	// condition
	auto next_batch = makeShared<VariableANode>("!batch_dict");
	auto none = makeShared<NoneANode>();
	auto binary = makeShared<Binary>(BinaryOp::NE, next_batch, none);

	return makeShared<TrainWhileANode>(binary, phase1, astlist.forward, astlist.backward, phase2);
/*

	// outputName set, 实际上lossConfig的键更好，当然可以是graph.output，后者更清晰
	auto& outputSet = graph.outputs;
	QVector<QString> outputNames;
	for (const auto& o : outputSet) {
		auto obj = (VariableNode*)(o.get());
		outputNames.append(obj->getName());
	}
	QSet<QString> varNames;
	for (const auto& p : ops.values()) {
		for (const auto& varNode : p->getInputs()) {
			varNames.insert(varNode.toStrongRef()->getName());
		}
		for (const auto& varNode : p->getNexts()) {
			varNames.insert(varNode->getName());
		}
	}
	// assign -- load data
	QVector<APointer> block1list;
	QVector<APointer> block2list;
	QVector<APointer> conditions;
	//清理
	for (const QString& needToClear : varNames) {
		block1list.append(makeShared<ToUndefineANode>(needToClear + "_grad"));
	}
	block2list.append(makeShared<OptimizerCallANode>(optimizerName));
	for (const QString& name : outputNames) {
		auto opleft = makeShared<VariableANode>(name + "_list");
		auto partCondition = makeShared<Binary>(BinaryOp::NE, opleft, makeShared<NoneANode>());
		conditions.append(partCondition);

		QString inputName = name + "_batch_input";
		QString realName = name + "_batch_real";
		auto input = makeShared<VariableANode>(inputName);
		auto real = makeShared<VariableANode>(realName);
		QVector<APointer> leftlist{ input, real };
		APointer right = makeShared<VariableANode>(name + "_list");
		auto leftlistObj = makeShared<ListANode>(std::move(leftlist));
		auto assign = makeShared<AssignmentANode>(leftlistObj, right, true);
		// unpack 是必要的，这里没法表达自动展开，但是无论如何右边只是一个name而不是list
		block1list.append(assign);

		// 再次赋值
		auto left2 = makeShared<VariableANode>(name + "_list");
		auto caller = makeShared<VariableANode>(name + "_dataset");
		auto attr = makeShared<AttributeANode>(caller, "next_batch");
		QVector<APointer> left2list{ left2 };
		auto left2obj = makeShared<ListANode>(std::move(left2list));
		auto assign2 = makeShared<AssignmentANode>(left2obj, attr);
		block2list.append(assign2);
	}
	APointer condition = conditions[0]; // 一个总是有的
	for (size_t i = 1; i < conditions.size(); i++) {
		condition = makeShared<Binary>(BinaryOp::AND, condition, conditions[i]);
	}

	auto phase1 = makeShared<BlockANode>(std::move(block1list));
	auto phase4 = makeShared<BlockANode>(std::move(block2list));

	return makeShared<TrainWhileANode>(condition, phase1, astlist.forward, astlist.backward, phase4);
	*/
}

APointer Parser::makeOuterLoop(AstList& astlist, bool isTrain)
{
	// 只是一个for循环，内部两组语句：赋值和内层while语句
	// 初始化一个变量
	auto epochleftlist = makeShared<ListANode>(QVector<APointer>{makeShared<VariableANode>("!epochs")});
	auto epochrightvalue = makeShared<IntANode>(epochs);
	auto epochassign = makeShared<AssignmentANode>(epochleftlist, epochrightvalue, false);
	auto loopVar = makeShared<VariableANode>("!outerLoopVar");
	QVector<APointer> leftl{ loopVar };
	auto leftlist = makeShared<ListANode>(std::move(leftl));
	auto valueObj = makeShared<IntANode>(0);
	auto assign = makeShared<AssignmentANode>(leftlist, valueObj, false);
	QVector<APointer> t{ epochassign, assign };

	auto init = makeShared<BlockANode>(std::move(t));
	// condition
	auto left = makeShared<VariableANode>("!outerLoopVar");
	auto right = makeShared<VariableANode>("!epochs");
	auto condition = makeShared<Binary>(BinaryOp::NE, left, right);

	// body
	QVector<APointer> statements;

	// debug
	auto batchcntlist = makeShared<ListANode>(QVector<APointer>{makeShared<VariableANode>("batch_cnt")});
	auto batchcntassign = makeShared<AssignmentANode>(batchcntlist, makeShared<IntANode>(0), false);
	statements.append(batchcntassign);

	auto batch_dict = makeShared<VariableANode>("!batch_dict");
	auto assignlist = makeShared<ListANode>(QVector<APointer>{ batch_dict });
	auto dataset = makeShared<VariableANode>("!dataset");
	auto attr = makeShared<AttributeANode>(dataset, "next_batch");
	auto assign1 = makeShared<AssignmentANode>(assignlist, attr, false);
	statements.append(assign1);
	QStringList observeStatements;
	for (const auto& p : graph.outputs) {
		auto name = p->getName() + "_loss";
		statements.append(makeShared<ToUndefineANode>(name));
		observeStatements.append(name);
		observeStatements.append(p->getName());
		observeStatements.append(p->getName() + "_real");
	}
	observeStatements.append("batch_cnt");		// debug

	statements.append(makeInnerLoop(astlist, isTrain));
	// dataset.reset_batch
	auto dataset_r = makeShared<VariableANode>("!dataset");
	auto attr1 = makeShared<AttributeANode>(dataset, "reset_batch");
	auto nomeansvarlist = makeShared<ListANode>(QVector<APointer>{makeShared<VariableANode>("!!!")});
	auto nomeansAssign = makeShared<AssignmentANode>(nomeansvarlist, attr1, false);
	statements.append(nomeansAssign);
	// i = i + 1
	auto left2 = makeShared<VariableANode>("!outerLoopVar");
	auto right2 = makeShared<IntANode>(1);
	auto add = makeShared<Binary>(BinaryOp::ADD, left2, right2);
	auto aleft = makeShared<VariableANode>("!outerLoopVar");
	QVector<APointer> alist{ aleft };
	auto alistobj = makeShared<ListANode>(std::move(alist));
	auto addassign = makeShared<AssignmentANode>(alistobj, add, false);
	statements.append(addassign);

	// observe
	statements.append(makeShared<ObserveANode>(observeStatements));

	auto body = makeShared<BlockANode>(std::move(statements));
	auto whileNode = makeShared<WhileANode>(condition, body);
	return makeShared<ForANode>(init, whileNode);
}

