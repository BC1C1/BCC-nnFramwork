#pragma once
#include <qsharedpointer>
#include "GNode.h"
#include "Utils.h"
#include "qvariant.h"
#include "qhash.h"
using StringIntHash = QHash<QString, int>;
Q_DECLARE_METATYPE(StringIntHash)
enum class ANodeType {
	Block, Assignment, Variable, OperatorCall, List, OperatorDefine
};

class ANode {
public:
	ANode(ANodeType type) : type(type) {}

	ANodeType type;
};
using APointer = QSharedPointer<ANode>;

class BlockANode : public ANode {
public:
	BlockANode(const QVector<APointer>&& statements) : ANode(ANodeType::Block), statements(statements) {}
public:
	QVector<APointer> statements;
};

class AssignmentANode : public ANode {
public:
	AssignmentANode(APointer left, APointer right)
		: ANode(ANodeType::Assignment), left(left), right(right)
	{
	}
	APointer right;
	APointer left;
};

class VariableANode : public ANode
{
public:
	VariableANode(const QString& name)
		: ANode(ANodeType::Variable), name(name)
	{
	}
	QString name;
};

class OperatorCallANode : public ANode
{
public:
	OperatorCallANode(const QString& name, APointer list)
		: ANode(ANodeType::OperatorCall), name(name), list(list)
	{
	}
	QString name;
	APointer list;
};

class OperatorDefineANode : public ANode
{
public:
	OperatorDefineANode(const QString& opName, const QString& userName, StringIntHash&& configData = StringIntHash())
		: ANode(ANodeType::OperatorDefine), opName(opName), userName(userName), configData(configData) 
	{
	}
	QString opName;
	QString userName;
	StringIntHash configData;
};

class ListANode : public ANode {
public:
	ListANode(QVector<APointer>&& elements)
		: ANode(ANodeType::List), elements(elements)
	{
	}
	QVector<APointer> elements;
};