#pragma once
#include <QSharedPointer>
#include "Utils.h"
#include "qvariant.h"
#include "qhash.h"
#include "qjsonobject.h"
#include "qjsonarray.h"
#include "iostream"
#include "qjsondocument.h"
#include <QMetaEnum>
using StringIntHash = QHash<QString, int>;
Q_DECLARE_METATYPE(StringIntHash)
enum class ANodeType {
	Block, Assignment, Variable, OperatorCall, List, OperatorDefine, LossDefine, LossCall,
	InitOrAccumulate, OptimizerDefine, TrainWhileANode, Binary, None, Attribute, OptimizerCall,
	ToUndefine, While, For, Int, Index, String, Observe, InsertPoint, TemplateBlock, Float, If,
	Bool, Call
};

enum class BinaryOp;
QString BinaryOpToQString(BinaryOp op);

enum class BinaryOp {
	//LT, LE, EQ, GE, GT, 
	NE, AND, ADD, MUL, LE, GT,
	SUB, DIV,
};

class ANode : public QEnableSharedFromThis<ANode> 
{
public:
	using APointer = QSharedPointer<ANode>;
	ANode(ANodeType type);
	virtual ~ANode() = default;
	virtual QJsonObject toJson() const = 0;
	virtual QVector<APointer> expand() {
		throw std::runtime_error("no expand");
	}
	ANodeType type;
	virtual void print(bool compact = false) const {
		QJsonDocument doc(toJson());
		QByteArray bytes = doc.toJson(
			compact ? QJsonDocument::Compact : QJsonDocument::Indented);
		std::cout << bytes.constData() << std::endl;
	}
};

class BlockANode : public ANode {
public:
	BlockANode(QVector<APointer>&& statements = QVector<APointer>());
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QVector<APointer> statements;
};

class InsertPointANode : public ANode {
public:
	InsertPointANode(int point);
	virtual QJsonObject toJson() const override;
	int point;
};

class TemplateBlockANode : public ANode {
public:
	TemplateBlockANode(APointer block, QSharedPointer<QHash<int, APointer>>);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	APointer block;
	QSharedPointer<QHash<int, APointer>> hooks;
};

class InitOrAccumulateANode : public ANode {
public:
	InitOrAccumulateANode(APointer left, APointer right, bool isNeedToUnpack = false);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	APointer right;
	APointer left;
	bool isNeedToUnpack;
};

class AssignmentANode : public ANode {
public:
	AssignmentANode(APointer left, APointer right, bool isNeedToUnpack = false);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	APointer left;
	APointer right;
	bool isNeedToUnpack;
};

class IfANode : public ANode {
public:
	IfANode(APointer condition, APointer block, APointer elseStmt = nullptr);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	APointer condition;
	APointer block;
	APointer elseBlock;
};

class WhileANode : public ANode {
public:
	WhileANode(APointer condition, APointer block);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	APointer condition;
	APointer block;
};

class ForANode : public ANode {
public:
	ForANode(APointer init, APointer whileNode);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	APointer init;		// block
	APointer whileNode;	// statement
};

class Binary : public ANode {
public:
	Binary(BinaryOp op, APointer left, APointer right);
	virtual QJsonObject toJson() const override;
	BinaryOp op;
	APointer left;
	APointer right;
};

class AttributeANode : public ANode {
public:
	AttributeANode(APointer caller, const QString& name);
	virtual QJsonObject toJson() const override;
	APointer caller;
	QString attributeName;
};

class IndexANode : public ANode {
public:
	IndexANode(APointer caller, APointer expression);
	virtual QJsonObject toJson() const override;
	APointer caller;
	APointer expression;
};

class VariableANode : public ANode
{
public:
	VariableANode(const QString& name);
	virtual QJsonObject toJson() const override;
	QString name;
};

class NoneANode : public ANode
{
public:
	NoneANode() : ANode(ANodeType::None) {}
	virtual QJsonObject toJson() const override;
};

class IntANode : public ANode
{
public:
	IntANode(int value) : ANode(ANodeType::Int), value(value) {}
	virtual QJsonObject toJson() const override;
	int value;
};

class FloatANode : public ANode
{
public:
	FloatANode(double value) : ANode(ANodeType::Float), value(value) {}
	virtual QJsonObject toJson() const override;
	double value;
};

class StringANode : public ANode
{
public:
	StringANode(const QString& value) : ANode(ANodeType::String), value(value) {}
	virtual QJsonObject toJson() const override;
	QString value;
};

class BoolANode : public ANode
{
public:
	BoolANode(bool value) : ANode(ANodeType::Bool), value(value) {}
	virtual QJsonObject toJson() const override;
	bool value;
};

class CallANode : public ANode
{
public:
	CallANode(APointer caller, APointer params) 
		: ANode(ANodeType::Call), caller(caller), params(params) {}
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	APointer caller;
	APointer params;
};

class OperatorCallANode : public ANode
{
public:
	OperatorCallANode(const QString& name, APointer list, bool isForward);
	virtual QJsonObject toJson() const override;
	QString name;
	APointer list;
	bool isForward;
};

class OperatorDefineANode : public ANode
{
public:
	OperatorDefineANode(const QString& opName, const QString& userName, QVariantHash&& configData = QVariantHash());
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QString opName;
	QString userName;
	QVariantHash configData;
};

class ListANode : public ANode {
public:
	virtual QJsonObject toJson() const override;
	ListANode(QVector<APointer>&& elements);
	QVector<APointer> elements;
};

class LossFuntionDefineANode : public ANode
{
public:
	LossFuntionDefineANode(const QString& lossName, const QString& outputName, const QVariantHash& config);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QString lossName;
	QVariantHash config;
};

class LossFunctionCallANode : public ANode
{
public:
	LossFunctionCallANode(const QString& lossName, APointer pred, APointer real, bool isForward);
	virtual QJsonObject toJson() const override;
	QString lossName;
	APointer pred;
	APointer real;
	bool isForward;
};

class OptimizerDefineANode : public ANode
{
public:
	OptimizerDefineANode(const QString& optimizerName, QStringList&& operatorNames, const QVariantHash& optimizerConfig);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QString optimizerName;
	QVariantHash optimizerConfig;
};

class OptimizerCallANode : public ANode
{
public:
	OptimizerCallANode(const QString& optimizerName);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QString optimizerName;
};

class ToUndefineANode : public ANode
{
public:
	ToUndefineANode(const QString& varName);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QString varName;
};

class ObserveANode : public ANode
{
public:
	ObserveANode(const QString& id, const QStringList& stringlist);
	virtual QVector<APointer> expand() override;
	virtual QJsonObject toJson() const override;
	QStringList stringlist;
	QString id;
};

struct AstList
{
	using APointer = ANode::APointer;
	AstList() : define(nullptr), forward(nullptr), backward(nullptr), update(nullptr) {}
	APointer define;	// operator define
	APointer forward;	// forward + loss forward
	APointer backward;	// loss backwad + backward
	APointer update;
};

template <class E>
struct TemplateHandle
{
	using APointer = QSharedPointer<ANode>;
public:
	APointer block;
	QSharedPointer<QHash<int, APointer>> hooks;
	template <class E, class... Stmts>
	void on(E key, Stmts&&... s) {
		static_assert(std::is_enum_v<E>, "hook key must be an enum");
		(*hooks)[int(key)] = makeBlock({ std::forward<Stmts>(s)... });
	}
};

namespace ast {
	using APointer = ANode::APointer;
	using HookTypePtr = QSharedPointer<QHash<int, APointer>>;

	static APointer makeInt(int v);
	inline APointer makeFloat(double v);
	inline APointer makeString(const QString& s);
	inline APointer makeNone();
	inline APointer None();
	inline APointer makeVar(const QString& name);
	inline APointer makeDatasetVar();
	inline APointer makeTestsetVar();
	inline APointer makeBatchDictVar();
	inline QString getBatchDictName();
	inline QString getDatasetName();
	inline QString getTestsetName();
	inline APointer makeBinary(BinaryOp op, APointer l, APointer r);
	inline APointer makeIndex(APointer caller, APointer key);

	inline APointer makeBlock(QVector<APointer> stmts = {});
	inline APointer makeBlock(std::initializer_list<APointer> stmts);
	inline APointer makeTemplateBlock(QVector<APointer>&& stmts, HookTypePtr hook);
	inline APointer makeIf(APointer cond, APointer body);
	inline APointer makeIf(APointer cond, APointer body, APointer elseBlock);
	inline APointer makeWhile(APointer cond, APointer body);
	inline APointer makeFor(APointer init, APointer body);
	inline APointer makeAssign(const QString& name, APointer right);
	inline APointer makeAssign(const QVector<QString>& name, APointer right);
	inline APointer makeAssign(APointer left, APointer right);
	inline APointer makeAttr_fast(const QString& caller, const QString& attr);
	inline APointer makeAttr(APointer caller, const QString& attr);
	inline APointer makeToUndefine(const QString& name);
	inline APointer makeCall(const QString& funcName, QVector<APointer>&& params);
	inline APointer makeCall(APointer caller, QVector<APointer>&& params);

	inline APointer makeInt(int v)
	{
		return makeShared<IntANode>(v);
	}

	inline APointer makeFloat(double v)
	{
		return makeShared<FloatANode>(v);
	}

	inline APointer makeString(const QString& s)
	{
		return makeShared<StringANode>(s);
	}

	inline APointer makeNone()
	{
		return makeShared<NoneANode>();
	}

	APointer None()
	{
		return makeNone();
	}

	inline APointer makeVar(const QString& name)
	{
		return makeShared<VariableANode>(name);
	}

	inline APointer makeDatasetVar()
	{
		return makeVar(getDatasetName());
	}

	inline APointer makeTestsetVar()
	{
		return makeVar(getTestsetName());
	}

	inline APointer makeBatchDictVar()
	{
		return makeVar(getBatchDictName());
	}

	inline QString getBatchDictName()
	{
		return "!batch_dict";
	}

	inline QString getDatasetName()
	{
		return "!dataset";
	}

	inline QString getTestsetName()
	{
		return "!testdataset";
	}

	inline APointer makeBinary(BinaryOp op, APointer l, APointer r)
	{
		return makeShared<Binary>(op, l, r);
	}

	inline APointer makeIndex(APointer caller, APointer key)
	{
		return makeShared<IndexANode>(caller, key);
	}

	inline APointer makeBlock(QVector<APointer> stmts)
	{
		return makeShared<BlockANode>(std::move(stmts));
	}

	inline APointer makeBlock(std::initializer_list<APointer> stmts)
	{
		QVector<APointer> flat;
		for (const auto& s : stmts) {
			if (s->type == ANodeType::Block && s->type != ANodeType::TemplateBlock) {
				for (const auto& inner : ((BlockANode*)s.get())->statements)
					flat.append(inner);
			}
			else {
				flat.append(s);   // Template / 普通语句：原样保留
			}
		}
		return makeShared<BlockANode>(std::move(flat));
	}

	inline APointer makeTemplateBlock(QVector<APointer>&& stmts, HookTypePtr hook)
	{
		auto block = makeShared<BlockANode>(std::move(stmts));
		return makeShared<TemplateBlockANode>(block, hook);
	}

	inline APointer makeIf(APointer cond, APointer body)
	{
		return makeShared<IfANode>(cond, body);
	}

	inline APointer makeIf(APointer cond, APointer body, APointer elseBlock)
	{
		return makeShared<IfANode>(cond, body, elseBlock);
	}

	inline APointer makeWhile(APointer cond, APointer body)
	{
		return makeShared<WhileANode>(cond, body);
	}

	inline APointer makeFor(APointer init, APointer body)
	{
		if (init->type == ANodeType::Block || init->type == ANodeType::TemplateBlock)
			return makeShared<ForANode>(init, body);
		QVector<APointer> temp = init->expand();
		auto block = makeShared<BlockANode>(std::move(temp));
		return makeShared<ForANode>(block, body);
	}

	inline APointer makeAssign(const QString& name, APointer right)
	{
		auto left = makeShared<ListANode>(QVector<APointer>{makeShared<VariableANode>(name)});
		return makeShared<AssignmentANode>(left, right, false);
	}

	inline APointer makeAssign(const QVector<QString>& name, APointer right)
	{
		QVector<APointer> objs;
		for (const auto& n : name) {
			objs.append(makeVar(n));
		}
		auto listobj = makeShared<ListANode>(std::move(objs));
		return makeShared<AssignmentANode>(listobj, right, true);
	}

	APointer makeAssign(APointer left, APointer right)
	{
		auto l = makeShared<ListANode>(QVector<APointer>{ left });
		return makeShared<AssignmentANode>(l, right);
	}

	inline APointer makeAttr_fast(const QString& caller, const QString& attr)
	{
		return makeShared<AttributeANode>(makeShared<VariableANode>(caller), attr);
	}

	inline APointer makeAttr(APointer caller, const QString& attr)
	{
		return makeShared<AttributeANode>(caller, attr);
	}

	inline APointer makeToUndefine(const QString& name)
	{
		return makeShared<ToUndefineANode>(name);
	}

	inline APointer makeCall(const QString& funcName, QVector<APointer>&& params)
	{
		auto listobj = makeShared<ListANode>(std::move(params));
		return makeShared<CallANode>(makeShared<VariableANode>(funcName), listobj);
	}

	APointer makeCall(APointer caller, QVector<APointer>&& params)
	{
		auto listobj = makeShared<ListANode>(std::move(params));
		return makeShared<CallANode>(caller, listobj);
	}

}