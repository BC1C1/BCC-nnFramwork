#pragma once
#include <QSharedPointer>
#include "GNode.h"
#include "Utils.h"
#include "qvariant.h"
#include "qhash.h"
#include "qjsonobject.h"
#include "qjsonarray.h"
using StringIntHash = QHash<QString, int>;
Q_DECLARE_METATYPE(StringIntHash)
enum class ANodeType {
	Block, Assignment, Variable, OperatorCall, List, OperatorDefine, LossDefine, LossCall,
	InitOrAccumulate
};

class ANode {
public:
	using APointer = QSharedPointer<ANode>;
	ANode(ANodeType type);
	virtual ~ANode() = default;
	virtual QJsonObject toJson() const = 0;
	ANodeType type;
};

class BlockANode : public ANode {
public:
	BlockANode(QVector<APointer>&& statements);
	virtual QJsonObject toJson() const override;
public:
	QVector<APointer> statements;
};

class InitOrAccumulateANode : public ANode {
public:
	InitOrAccumulateANode(APointer left, APointer right);
	virtual QJsonObject toJson() const override;
	APointer right;
	APointer left;
};

class VariableANode : public ANode
{
public:
	VariableANode(const QString& name);
	virtual QJsonObject toJson() const override;
	QString name;
};

class OperatorCallANode : public ANode
{
public:
	OperatorCallANode(const QString& name, APointer list);
	virtual QJsonObject toJson() const override;
	QString name;
	APointer list;
};

class OperatorDefineANode : public ANode
{
public:
	OperatorDefineANode(const QString& opName, const QString& userName, StringIntHash&& configData = StringIntHash());
	virtual QJsonObject toJson() const override;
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

struct AstList
{
	using APointer = ANode::APointer;
	AstList() : define(nullptr), forward(nullptr), backward(nullptr), update(nullptr) {}
	APointer define;	// operator define
	APointer forward;	// forward + loss forward
	APointer backward;	// loss backwad + backward
	APointer update;
};