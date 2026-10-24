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

InitOrAccumulateANode::InitOrAccumulateANode(APointer left, APointer right)
	: ANode(ANodeType::InitOrAccumulate), left(left), right(right)
{
}

QJsonObject InitOrAccumulateANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "InitOrAccumulate";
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

LossFuntionDefineANode::LossFuntionDefineANode(const QString& lossName, const QString& outputName)
	: ANode(ANodeType::LossDefine), lossName(lossName), outputName(outputName)
{
}

QJsonObject LossFuntionDefineANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "LossDefine";
	ret["lossName"] = lossName;
	ret["outputName"] = outputName;
	return ret;
}

LossFunctionCallANode::LossFunctionCallANode(const QString& lossName, APointer pred, APointer real)
	: ANode(ANodeType::LossCall), lossName(lossName), pred(pred), real(real)
{
}

QJsonObject LossFunctionCallANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "LossCall";
	ret["lossName"] = lossName;
	ret["pred"] = pred->toJson();
	ret["real"] = real->toJson();
	return ret;
}
