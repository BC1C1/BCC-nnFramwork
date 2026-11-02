#pragma once
#include "Parser.h" // 依赖AstNode，

class MObject;

class FlowBuilder
{
public:
	using APointer = Parser::APointer;
	using HookTypePtr = QSharedPointer<QHash<QString, APointer>>;
	using pointer = QSharedPointer<MObject>;
	using ObserveFunction = std::function<void(const QHash<QString, pointer>&)>;
public:
	FlowBuilder(const GraphDataConfig& config) {
		parser.setData(config);
	}
	void addStage(TemplateHandle handle) { stages.append(handle.block); }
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
	static HookTypePtr createHook();
	static APointer makeInt(int v);
	static APointer makeFloat(float v);
	static APointer makeString(const QString& s);
	static APointer makeNone();
	static APointer makeVar(const QString& name);
	static APointer makeTrashVar();
	static APointer makeDatasetVar();
	static APointer makeBatchDictVar();
	static QString getBatchDictName();
	static QString getDatasetName();
	static QString getTrashName();
	static APointer makeBinary(BinaryOp op, APointer l, APointer r);
	static APointer makeIndex(APointer caller, APointer key);

	static APointer makeBlock(QVector<APointer>&& stmts = {});
	static APointer makeTemplateBlock(QVector<APointer>&& stmts, HookTypePtr hook);
	static APointer makeWhile(APointer cond, APointer body);
	static APointer makeFor(APointer init, APointer body);
	static APointer makeAssign(const QString& name, APointer right);
	static APointer makeAssign(const QVector<QString>& name, APointer right);
	static APointer makeAttr_fast(const QString& caller, const QString& attr);
	static APointer makeAttr(APointer caller, const QString& attr);
	static APointer makeToUndefine(const QString& name);
	static APointer makeObserve(const QString& id, const QStringList& names);
	static APointer makeInsertPoint(const QString& name, HookTypePtr hook);

	APointer makeForward(); 
	APointer makeForwardNoLoss();
	APointer makeBackward();	
	APointer makeBackwardNoLoss();
	APointer makeUpdate();
	static APointer makeNextTrainBatch();
	static APointer makeNextValidBatch();
	static APointer makeResetTrainBatch();
	static APointer makeResetValidBatch();
	QVector<APointer> updateAllDataset();
	QVector<APointer> clearAllGrads();

	TemplateHandle makeTrainTemplate();
	TemplateHandle makePridictTemplate();
private:
	APointer makeInnerWhile(HookTypePtr hook);
private:
	Parser parser;
	QVector<APointer> stages;
	QHash<QString, ObserveFunction> observes;
};

