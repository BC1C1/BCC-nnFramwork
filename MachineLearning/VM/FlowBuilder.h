#pragma once
#include "Parser.h" // 依赖AstNode，
#include "GNode.h"
#include "Expr.h"
#include "Ref.h"

enum class InsertPointForInnerTemplate
{
	init, before_phase1, before_phase2, before_body, after_phase1, after_phase2, after_body
};
using InsertPoint = InsertPointForInnerTemplate;
class FlowBuilder
{
public:
	using APointer = Parser::APointer;
	using HookTypePtr = QSharedPointer<QHash<int, APointer>>;
	using pointer = QSharedPointer<MObject>;
	using ObserveFunction = std::function<void(const RefTable&)>;
public:
	FlowBuilder(const GraphDataConfig& config) {
		parser.setData(config);
	}
	template <class E>
	void addStage(TemplateHandle<E> handle) { stages.append(handle.block); }
	void addStage(APointer block) { stages.append(block); }
	void addObserveFunc(const QString& id, ObserveFunction func) {
		auto iter = observes.find(id);
		if (iter != observes.end()) {
			QString errMsg = QString("duplicate observe id: ") + id;
			throw std::runtime_error(errMsg.toStdString());
		}
		observes[id] = func;
	}
	APointer integrate();
	QHash<QString, ObserveFunction> getObserves() { return observes; }

public:
	inline HookTypePtr createHook();
	template <class E>
	APointer makeInsertPoint(E key, HookTypePtr h) {
		(*h)[int(key)] = makeBlock();
		return makeShared<InsertPointANode>(int(key));
	}
	QString getOptimizerName() { return parser.getOptimizerName(); }
	APointer makeForward(); 
	APointer makeForwardNoLoss();
	APointer makeBackward();	
	APointer makeBackwardNoLoss();
	APointer makeUpdate();
	static APointer makeNextTrainBatch();
	static APointer makeNextValidBatch();
	static APointer makeNextTestBatch();
	static APointer makeResetTrainBatch();
	static APointer makeResetValidBatch();
	static APointer makeResetTestBatch();
	QVector<APointer> updateAllDataset();
	QVector<APointer> clearAllGrads();
	static APointer makeObserve(const QString& id, const QVector<Var>& obj);
	static APointer makeSetIsTrain(bool isTrain);

	TemplateHandle<InsertPoint> makeTrainTemplate();
	TemplateHandle<InsertPoint> makePridictTemplate();
private:
	APointer makeInnerWhile(HookTypePtr hook);
private:
	Parser parser;
	QVector<APointer> stages;
	QHash<QString, ObserveFunction> observes;
};

QString keyName(InsertPointForInnerTemplate i);


