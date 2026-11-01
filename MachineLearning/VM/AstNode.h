#pragma once
#include <QSharedPointer>
#include "GNode.h"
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
	ToUndefine, While, For, Int, Index, String, Observe, InsertPoint, TemplateBlock
};

enum class BinaryOp;
QString BinaryOpToQString(BinaryOp op);

enum class BinaryOp {
	//LT, LE, EQ, GE, GT, 
	NE, AND, ADD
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
	virtual void print(bool compact = true) const {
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
	InsertPointANode(const QString& point);
	virtual QJsonObject toJson() const override;
	QString point;
};

class TemplateBlockANode : public ANode {
public:
	TemplateBlockANode(APointer block, QSharedPointer<QHash<QString, APointer>>);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	APointer block;
	QSharedPointer<QHash<QString, APointer>> hooks;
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

class StringANode : public ANode
{
public:
	StringANode(QString value) : ANode(ANodeType::String), value(value) {}
	virtual QJsonObject toJson() const override;
	QString value;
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
	OperatorDefineANode(const QString& opName, const QString& userName, StringIntHash&& configData = StringIntHash());
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QString opName;
	QString userName;
	StringIntHash configData;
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
	LossFuntionDefineANode(const QString& lossName, const QString& outputName);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QString lossName;
	QString outputName;
};

class LossFunctionCallANode : public ANode
{
public:
	LossFunctionCallANode(const QString& lossName, APointer pred, APointer real);
	virtual QJsonObject toJson() const override;
	QString lossName;
	APointer pred;
	APointer real;
};

class OptimizerDefineANode : public ANode
{
public:
	OptimizerDefineANode(const QString& optimizerName, QStringList&& operatorNames);
	virtual QJsonObject toJson() const override;
	virtual QVector<APointer> expand() override;
	QString optimizerName;
	QStringList operatorNames;
};

class OptimizerCallANode : public ANode
{
public:
	OptimizerCallANode(const QString& optimizerName);
	virtual QJsonObject toJson() const override;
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
	ObserveANode(const QStringList& stringlist) : ANode(ANodeType::Observe), stringlist(stringlist) {}
	virtual QVector<APointer> expand() override;
	virtual QJsonObject toJson() const override {
		QJsonObject ret;
		ret["type"] = "Observe";
		QJsonArray arr;
		for (const auto& name : stringlist)
			arr.append(name);
		ret["stringlist"] = arr;
		return ret;
	}
	QStringList stringlist;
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

namespace Algo {
	Q_NAMESPACE
	enum class InsertPoint
	{
		PHASE1_HEAD,		// before clear
		PHASE1_END,			// after clear and update dataset
		PHASE2_HEAD,		// after backward before update params
		PHASE2_END,			// after update params and get next batch
		INIT,				// before outer loop
		BODY_HEAD,			// head of outer loop body
		BODY_END,			// end of outer loop body
	};
	Q_ENUM_NS(InsertPoint);
	inline uint qHash(InsertPoint key, uint seed = 0) noexcept
	{
		return ::qHash(static_cast<int>(key), seed); 
	}
}
using Algo::InsertPoint;

struct TemplateHandle
{
	using APointer = QSharedPointer<ANode>;
public:
	APointer block;
	QSharedPointer<QHash<QString, APointer>> hooks;
	void on(const QString& name, APointer node) {
		(*hooks)[name] = node;
	}
};