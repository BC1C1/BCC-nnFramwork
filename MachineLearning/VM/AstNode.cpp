#include "AstNode.h"

ANode::ANode(ANodeType type) : type(type) {}

BlockANode::BlockANode(QVector<APointer>&& statements) : ANode(ANodeType::Block), statements(statements) {}

QJsonObject BlockANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "Block";
	QJsonArray array;
	for (const auto& p : statements)
		array.append(p->toJson());
	ret["statements"] = array;
	return ret;
}

AssignmentANode::AssignmentANode(APointer left, APointer right)
	: ANode(ANodeType::Assignment), left(left), right(right)
{
}

QJsonObject AssignmentANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "Assignment";
	ret["left"] = left->toJson();
	ret["right"] = right->toJson();
	return ret;
}

VariableANode::VariableANode(const QString& name)
	: ANode(ANodeType::Variable), name(name)
{
}

QJsonObject VariableANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "Variable";
	ret["name"] = name;
	return ret;
}

OperatorCallANode::OperatorCallANode(const QString& name, APointer list)
	: ANode(ANodeType::OperatorCall), name(name), list(list)
{
}

QJsonObject OperatorCallANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "OperatorCall";
	ret["name"] = name;
	ret["params"] = list->toJson();
	return ret;
}

OperatorDefineANode::OperatorDefineANode(const QString& opName, const QString& userName, StringIntHash&& configData)
	: ANode(ANodeType::OperatorDefine), opName(opName), userName(userName), configData(configData)
{
}

QJsonObject OperatorDefineANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "OperatorDefine";
	ret["opName"] = opName;
	ret["userName"] = userName;
	QVariantHash vh;
	for (auto it = configData.constBegin(); it != configData.constEnd(); ++it)
		vh.insert(it.key(), it.value());
	QJsonObject obj = QJsonObject::fromVariantHash(vh);
	ret["config"] = obj;
	return ret;
}

QJsonObject ListANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "List";
	QJsonArray array;
	for (const auto& p : elements) {
		array.append(p->toJson());
	}
	ret["elements"] = array;
	return ret;
}

ListANode::ListANode(QVector<APointer>&& elements)
	: ANode(ANodeType::List), elements(elements)
{
}
