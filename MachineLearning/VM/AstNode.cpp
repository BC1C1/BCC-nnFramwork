#include "AstNode.h"

QString BinaryOpToQString(BinaryOp binaryOp)
{
	switch (binaryOp)
	{
	//case BinaryOp::LT:		return QStringLiteral("LT"); 
	//case BinaryOp::LE:		return QStringLiteral("LE");
	//case BinaryOp::EQ:		return QStringLiteral("EQ");
	//case BinaryOp::GE:		return QStringLiteral("GE");
	//case BinaryOp::GT:		return QStringLiteral("GT");
	case BinaryOp::NE:		return QStringLiteral("NE");
	case BinaryOp::AND:		return QStringLiteral("AND");
	case BinaryOp::ADD:		return QStringLiteral("ADD");
	}
	return QStringLiteral("UNKNOWN");
}

ANode::ANode(ANodeType type) : type(type) {}

BlockANode::BlockANode(QVector<APointer>&& statements) : ANode(ANodeType::Block)
	, statements(std::move(statements)) {}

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

InitOrAccumulateANode::InitOrAccumulateANode(APointer left, APointer right, bool isNeedToUnpack)
	: ANode(ANodeType::InitOrAccumulate), left(left), right(right), isNeedToUnpack(isNeedToUnpack)
{
}

QJsonObject InitOrAccumulateANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "InitOrAccumulate";
	ret["left"] = left->toJson();
	ret["right"] = right->toJson();
	ret["isNeedToUnpack"] = isNeedToUnpack ? "true" : "false";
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
	: ANode(ANodeType::OperatorDefine), opName(opName), userName(userName), configData(std::move(configData))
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

OptimizerDefineANode::OptimizerDefineANode(const QString& optimizerName, QStringList&& operatorNames)
	: ANode(ANodeType::OptimizerDefine), optimizerName(optimizerName), operatorNames(std::move(operatorNames))
{
}

QJsonObject OptimizerDefineANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "OptimizerDefine";
	ret["optimizerName"] = optimizerName;
	QJsonArray arr;
	for (const auto& name : operatorNames) {
		arr.append(name);
	}
	ret["operatorList"] = arr;
	return ret;
}

TrainWhileANode::TrainWhileANode(APointer condition,
	APointer loadDataAndClear, APointer forward, APointer backward, APointer update) 
	: ANode(ANodeType::TrainWhileANode), condition(condition), 
	loadDataAndClear(loadDataAndClear), forward(forward), backward(backward), update(update)
{
}

QJsonObject TrainWhileANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "TrainWhile";
	ret["condition"] = condition->toJson();
	ret["loadDataAndClear"] = loadDataAndClear->toJson();
	ret["forward"] = forward->toJson();
	ret["backward"] = backward->toJson();
	ret["update"] = update->toJson();
	return ret;
}

Binary::Binary(BinaryOp op, APointer left, APointer right)
	: ANode(ANodeType::Binary), left(left), right(right), op(op)
{
}

QJsonObject Binary::toJson() const
{
	QJsonObject ret;
	ret["type"] = "Binary";
	ret["left"] = left->toJson();
	ret["right"] = right->toJson();
	ret["op"] = BinaryOpToQString(op);
	return ret;
}

AssignmentANode::AssignmentANode(APointer left, APointer right, bool isNeedToUnpack)
	: ANode(ANodeType::Assignment), left(left), right(right), isNeedToUnpack(isNeedToUnpack)
{
}

QJsonObject AssignmentANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "Assignment";
	ret["left"] = left->toJson();
	ret["right"] = right->toJson();
	ret["isNeedToUnpack"] = isNeedToUnpack ? "true" : "false";
	return ret;
}

QJsonObject NoneANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "None";
	return ret;
}

AttributeANode::AttributeANode(APointer caller, const QString& name)
	: ANode(ANodeType::Attribute), caller(caller), attributeName(name)
{
}

QJsonObject AttributeANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "Attribute";
	ret["caller"] = caller->toJson();
	ret["attribute"] = attributeName;
	return ret;
}

OptimizerCallANode::OptimizerCallANode(const QString& optimizerName) 
	: ANode(ANodeType::OptimizerCall), optimizerName(optimizerName)
{
}

QJsonObject OptimizerCallANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "OptimizerCall";
	ret["optimizerName"] = optimizerName;
	return ret;
}

ToUndefineANode::ToUndefineANode(const QString& varName) : ANode(ANodeType::ToUndefine), varName(varName)
{
}

QJsonObject ToUndefineANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "ToUndefine";
	ret["varName"] = varName;
	return ret;
}

WhileANode::WhileANode(APointer condition, APointer block) 
	: ANode(ANodeType::While), condition(condition), block(block)
{
}

QJsonObject WhileANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "While";
	ret["condition"] = condition->toJson();
	ret["block"] = block->toJson();
	return ret;
}

ForANode::ForANode(APointer init, APointer whileNode) 
	: ANode(ANodeType::For), init(init), whileNode(whileNode)
{
}

QJsonObject ForANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "for";
	ret["init"] = init->toJson();
	ret["while"] = whileNode->toJson();
	return ret;
}

QJsonObject IntANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "Int";
	ret["value"] = value;
	return ret;
}

IndexANode::IndexANode(APointer caller, APointer expression) 
	: ANode(ANodeType::Index), caller(caller), expression(expression)
{
}

QJsonObject IndexANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "Index";
	ret["caller"] = caller->toJson();
	ret["index"] = expression->toJson();
	return ret;
}

QJsonObject StringANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "String";
	ret["value"] = value;
	return ret;
}
