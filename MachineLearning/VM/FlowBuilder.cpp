#include "FlowBuilder.h"

using APointer = Parser::APointer;
using HookTypePtr = FlowBuilder::HookTypePtr;

APointer FlowBuilder::integrate()
{
	auto defines = parser.parseAllDefines();
	for (auto p : stages)
		defines.append(p->expand());
	return makeBlock(std::move(defines));
}

HookTypePtr FlowBuilder::createHook()
{
	return QSharedPointer<QHash<QString, APointer>>::create();
}

APointer FlowBuilder::makeInt(int v)
{
	return makeShared<IntANode>(v);
}

APointer FlowBuilder::makeFloat(float v)
{
	return makeShared<FloatANode>(v);
}

APointer FlowBuilder::makeString(const QString& s)
{
	return makeShared<StringANode>(s);
}

APointer FlowBuilder::makeNone()
{
	return makeShared<NoneANode>();
}

APointer FlowBuilder::makeVar(const QString& name)
{
	return makeShared<VariableANode>(name);
}

APointer FlowBuilder::makeTrashVar()
{
	return makeVar(getTrashName());
}

APointer FlowBuilder::makeDatasetVar()
{
	return makeVar(getDatasetName());
}

APointer FlowBuilder::makeBatchDictVar()
{
	return makeVar(getBatchDictName());
}

QString FlowBuilder::getBatchDictName()
{
	return "!batch_dict";
}

QString FlowBuilder::getDatasetName()
{
	return "!dataset";
}

QString FlowBuilder::getTrashName()
{
	return "!trash";
}

APointer FlowBuilder::makeBinary(BinaryOp op, APointer l, APointer r)
{
	return makeShared<Binary>(op, l, r);
}

APointer FlowBuilder::makeIndex(APointer caller, APointer key)
{
	return makeShared<IndexANode>(caller, key);
}

APointer FlowBuilder::makeBlock(QVector<APointer>&& stmts)
{
	return makeShared<BlockANode>(std::move(stmts));
}

APointer FlowBuilder::makeTemplateBlock(QVector<APointer>&& stmts, HookTypePtr hook)
{
	auto block = makeShared<BlockANode>(std::move(stmts));
	return makeShared<TemplateBlockANode>(block, hook);
}

APointer FlowBuilder::makeWhile(APointer cond, APointer body)
{
	return makeShared<WhileANode>(cond, body);
}

APointer FlowBuilder::makeFor(APointer init, APointer body)
{
	if (init->type == ANodeType::Block || init->type == ANodeType::TemplateBlock)
		return makeShared<ForANode>(init, body);
	QVector<APointer> temp = init->expand();
	auto block = makeShared<BlockANode>(std::move(temp));
	return makeShared<ForANode>(block, body);
}

APointer FlowBuilder::makeAssign(const QString& name, APointer right)
{
	auto left = makeShared<ListANode>(QVector<APointer>{makeShared<VariableANode>(name)});
	return makeShared<AssignmentANode>(left, right, false);
}

APointer FlowBuilder::makeAssign(const QVector<QString>& name, APointer right)
{
	QVector<APointer> objs;
	for (const auto& n : name) {
		objs.append(makeVar(n));
	}
	auto listobj = makeShared<ListANode>(std::move(objs));
	return makeShared<AssignmentANode>(listobj, right, true);
}

APointer FlowBuilder::makeAttr_fast(const QString& caller, const QString& attr)
{
	return makeShared<AttributeANode>(makeShared<VariableANode>(caller), attr);
}

APointer FlowBuilder::makeAttr(APointer caller, const QString& attr)
{
	return makeShared<AttributeANode>(caller, attr);
}

APointer FlowBuilder::makeNextTrainBatch()
{
	return makeAssign(getBatchDictName(), makeAttr_fast(getDatasetName(), "next_batch"));
}

APointer FlowBuilder::makeNextValidBatch()
{
	return makeAssign(getBatchDictName(), makeAttr_fast(getDatasetName(), "next_valid_batch"));
}

APointer FlowBuilder::makeResetTrainBatch()
{
	return makeAssign(getTrashName(), makeAttr_fast(getDatasetName(), "reset_batch"));
}

APointer FlowBuilder::makeResetValidBatch()
{
	return makeAssign(getTrashName(), makeAttr_fast(getDatasetName(), "reset_valid_batch"));
}

QVector<APointer> FlowBuilder::updateAllDataset()
{
	QVector<APointer> ret;
	auto portNameList = parser.getAllPortNames();
	for (const auto& name : portNameList) {
		ret.append(makeAssign(name, makeIndex(makeBatchDictVar(), makeString(name))));
	}
	return ret;
}

QVector<APointer> FlowBuilder::clearAllGrads()
{
	QVector<APointer> ret;
	auto namelist = parser.getIntermediateVars();
	for (const auto& name : namelist) {
		ret.append(makeToUndefine(naming::grad(name)));
	}
	return ret;
}

APointer FlowBuilder::makeToUndefine(const QString& name)
{
	return makeShared<ToUndefineANode>(name);
}

APointer FlowBuilder::makeObserve(const QString& id, const QStringList& names)
{
	return makeShared<ObserveANode>(id, names);
}

APointer FlowBuilder::makeInsertPoint(const QString& name, HookTypePtr hook)
{
	(*hook)[name] = makeBlock(); // 简单覆盖，不阻止不同地方插入同一段逻辑
	return makeShared<InsertPointANode>(name);
}

APointer FlowBuilder::makeForward()
{
	AstList temp;
	parser.parseForwardAndBackward(temp, true);
	return temp.forward;
}

APointer FlowBuilder::makeForwardNoLoss()
{
	AstList temp;
	parser.parseForwardAndBackward(temp, false);
	return temp.forward;
}

APointer FlowBuilder::makeBackward()
{
	AstList temp;
	parser.parseForwardAndBackward(temp, true);
	return temp.backward;
}

APointer FlowBuilder::makeBackwardNoLoss()
{
	AstList temp;
	parser.parseForwardAndBackward(temp, false);
	return temp.backward;
}

APointer FlowBuilder::makeUpdate()
{
	return makeShared<OptimizerCallANode>(parser.getOptimizerName());
}

TemplateHandle FlowBuilder::makeTrainTemplate()
{
	// epochs和i都是模板声明的变量
	
	auto hook = createHook();
	// 只是一个for循环，内部两组语句：赋值和内层while语句
	// 初始化一个变量
	QVector<APointer> initStatements;
	initStatements.append(makeAssign("epochs", makeInt(0))); 
	// epochs 概念上是示例变量，其实不应该从model里给，这种参数现在已经不需要外部传入了
	// 这里写死成0，强迫使用者在init（下面）这个钩子上实现epochs的重新赋值
	initStatements.append(makeAssign("i", makeInt(0)));

	initStatements.append(makeInsertPoint("init", hook));

	auto init = makeTemplateBlock(std::move(initStatements), hook);
	// condition
	auto condition = makeBinary(BinaryOp::NE, makeVar("i"), makeVar("epochs"));

	// body
	QVector<APointer> statements;

	statements.append(makeInsertPoint("before_body", hook));

	statements.append(makeNextTrainBatch());
	statements.append(makeInnerWhile(hook));
	statements.append(makeResetTrainBatch());
	// i = i + 1
	statements.append(makeAssign("i", makeBinary(BinaryOp::ADD, makeVar("i"), makeInt(1))));

	statements.append(makeInsertPoint("after_body", hook));

	auto while_template = makeTemplateBlock(std::move(statements), hook);
	auto whileNode = makeWhile(condition, while_template);
	auto forNode = makeFor(init, whileNode);
	auto finalBlock = makeBlock(QVector<APointer>{forNode});
	return TemplateHandle{ finalBlock, hook };
}

TemplateHandle FlowBuilder::makePridictTemplate()
{
	//	dataset.reset_valid_batch				# 保证上一次清理不如保证启动前清理
	//	batch_dict = dataset.next_valid_batch
	//  while batch_dict != None:
	//		x = batch_dict["x"]
	//		y_real = batch_dict["y_real"]
	//		forward()
	//		# 这里外部逻辑插入，观察一次，外部计算
	//		batch_dict = dataset.next_valid_batch

	// 空hook
	auto hook = createHook();

	// condition
	auto condition = makeBinary(BinaryOp::NE, makeBatchDictVar(), makeNone());

	// body
	QVector<APointer> bodyStmts;
	// phase1
	bodyStmts.append(makeInsertPoint("before_phase1", hook));

	bodyStmts.append(updateAllDataset());

	bodyStmts.append(makeInsertPoint("after_phase1", hook));

	bodyStmts.append(makeForwardNoLoss());

	// phase2
	bodyStmts.append(makeInsertPoint("before_phase2", hook));

	bodyStmts.append(makeNextValidBatch());

	bodyStmts.append(makeInsertPoint("after_phase2", hook));

	auto while_template = makeTemplateBlock(std::move(bodyStmts), hook);

	QVector<APointer> statements;
	statements.append(makeResetValidBatch());
	statements.append(makeNextValidBatch());
	statements.append(makeWhile(condition, while_template));
	auto block = makeBlock(std::move(statements));
	return TemplateHandle{ block, hook };
}

APointer FlowBuilder::makeInnerWhile(HookTypePtr hook)
{
	// 清理+赋值
	QVector<APointer> statements;

	statements.append(makeInsertPoint("before_phase1", hook));

	statements.append(clearAllGrads()); // 和下面注释掉的等价
	//auto varNames = parser.getIntermediateVars();
	//for (const QString& needToClear : varNames) {
	//	statements.append(makeToUndefine(naming::grad(needToClear)));
	//}
	statements.append(updateAllDataset()); // 和下面注释掉的等价
	//auto portNameList = parser.getAllPortNames();
	//for (const auto& name : portNameList) {
	//	statements.append(makeAssign(name, makeIndex(makeVar("!batch_dict"), makeString(name))));
	//}

	statements.append(makeInsertPoint("after_phase1", hook));

	statements.append(makeForward());
	statements.append(makeBackward());

	// 更新+batch_dict = dataset.next_batch
	statements.append(makeInsertPoint("before_phase2", hook));

	statements.append(makeUpdate());
	statements.append(makeNextTrainBatch());

	statements.append(makeInsertPoint("after_phase2", hook));

	auto while_template = makeTemplateBlock(std::move(statements), hook);

	// condition
	auto condition = makeBinary(BinaryOp::NE, makeBatchDictVar(), makeNone());

	return makeShared<WhileANode>(condition, while_template);
}
