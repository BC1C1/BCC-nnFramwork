#include "FlowBuilder.h"

using APointer = Parser::APointer;
using HookTypePtr = FlowBuilder::HookTypePtr;
using namespace ast;
APointer FlowBuilder::integrate()
{
	auto defines = parser.parseAllDefines();
	for (auto p : stages)
		defines.append(p->expand());
	return makeBlock(std::move(defines));
}

HookTypePtr FlowBuilder::createHook()
{
	return QSharedPointer<QHash<int, APointer>>::create();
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

APointer FlowBuilder::makeNextTrainBatch()
{
	return makeAssign(getBatchDictName(), makeAttr_fast(getDatasetName(), "next_batch"));
}

APointer FlowBuilder::makeNextValidBatch()
{
	return makeAssign(getBatchDictName(), makeAttr_fast(getDatasetName(), "next_valid_batch"));
}

APointer FlowBuilder::makeNextTestBatch()
{
	return makeAssign(getBatchDictName(), makeAttr_fast(getTestsetName(), "next_test_batch"));
}

APointer FlowBuilder::makeResetTrainBatch()
{
	return makeAssign(getTrashName(), makeAttr_fast(getDatasetName(), "reset_batch"));
}

APointer FlowBuilder::makeResetValidBatch()
{
	return makeAssign(getTrashName(), makeAttr_fast(getDatasetName(), "reset_valid_batch"));
}

APointer FlowBuilder::makeResetTestBatch()
{
	return makeAssign(getTrashName(), makeAttr_fast(getTestsetName(), "reset_test_batch"));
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

APointer FlowBuilder::makeObserve(const QString& id, const QVector<Var>& obj)
{
	QStringList observelist;
	for (const auto& o : obj) {
		observelist.append(o.name);
	}
	return makeShared<ObserveANode>(id, observelist);
}

APointer FlowBuilder::makeSetIsTrain(bool isTrain)
{
	return makeAssign("!isTrain", makeShared<BoolANode>(isTrain));
}

TemplateHandle<InsertPoint> FlowBuilder::makeTrainTemplate()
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

	initStatements.append(makeInsertPoint(InsertPoint::init, hook));

	auto init = makeTemplateBlock(std::move(initStatements), hook);
	// condition
	auto condition = makeBinary(BinaryOp::NE, makeVar("i"), makeVar("epochs"));

	// body
	QVector<APointer> statements;

	statements.append(makeInsertPoint(InsertPoint::before_body, hook));

	statements.append(makeNextTrainBatch());
	statements.append(makeInnerWhile(hook));
	statements.append(makeResetTrainBatch());
	// i = i + 1
	statements.append(makeAssign("i", makeBinary(BinaryOp::ADD, makeVar("i"), makeInt(1))));

	statements.append(makeInsertPoint(InsertPoint::after_body, hook));

	auto while_template = makeTemplateBlock(std::move(statements), hook);
	auto whileNode = makeWhile(condition, while_template);
	auto forNode = makeFor(init, whileNode);
	auto finalBlock = makeBlock(QVector<APointer>{forNode});
	return TemplateHandle<InsertPoint>{ finalBlock, hook };
}

TemplateHandle<InsertPoint> FlowBuilder::makePridictTemplate()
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
	bodyStmts.append(makeInsertPoint(InsertPoint::before_phase1, hook));

	bodyStmts.append(updateAllDataset());

	bodyStmts.append(makeInsertPoint(InsertPoint::after_phase1, hook));

	bodyStmts.append(makeForwardNoLoss());

	// phase2
	bodyStmts.append(makeInsertPoint(InsertPoint::before_phase2, hook));

	bodyStmts.append(makeNextValidBatch());

	bodyStmts.append(makeInsertPoint(InsertPoint::after_phase2, hook));

	auto while_template = makeTemplateBlock(std::move(bodyStmts), hook);

	QVector<APointer> statements;
	statements.append(makeSetIsTrain(false));
	statements.append(makeResetValidBatch());
	statements.append(makeNextValidBatch());
	statements.append(makeWhile(condition, while_template));
	statements.append(makeSetIsTrain(true));
	auto block = makeBlock(std::move(statements));
	return TemplateHandle<InsertPoint>{ block, hook };
}

APointer FlowBuilder::makeInnerWhile(HookTypePtr hook)
{
	// 清理+赋值
	QVector<APointer> statements;

	statements.append(makeInsertPoint(InsertPoint::before_phase1, hook));

	statements.append(clearAllGrads()); 
	statements.append(updateAllDataset());

	statements.append(makeInsertPoint(InsertPoint::after_phase1, hook));

	statements.append(makeForward());
	statements.append(makeBackward());

	// 更新+batch_dict = dataset.next_batch
	statements.append(makeInsertPoint(InsertPoint::before_phase2, hook));

	statements.append(makeUpdate());
	statements.append(makeNextTrainBatch());

	statements.append(makeInsertPoint(InsertPoint::after_phase2, hook));

	auto while_template = makeTemplateBlock(std::move(statements), hook);

	// condition
	auto condition = makeBinary(BinaryOp::NE, makeBatchDictVar(), makeNone());

	return makeShared<WhileANode>(condition, while_template);
}

QString keyName(InsertPointForInnerTemplate i)
{
	switch (i)
	{
	case InsertPoint::init:				return QStringLiteral("init");
	case InsertPoint::before_body:		return QStringLiteral("before_body");
	case InsertPoint::before_phase1:	return QStringLiteral("before_phase1");
	case InsertPoint::before_phase2:	return QStringLiteral("before_phase2");
	case InsertPoint::after_body:		return QStringLiteral("after_body");
	case InsertPoint::after_phase1:		return QStringLiteral("after_phase1");
	case InsertPoint::after_phase2:		return QStringLiteral("after_phase2");
	}
	return QStringLiteral("UNKNOWN");
}
