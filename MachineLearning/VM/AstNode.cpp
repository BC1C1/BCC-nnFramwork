#include "AstNode.h"
using APointer = QSharedPointer<ANode>;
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
	case BinaryOp::MUL:		return QStringLiteral("MUL");
	case BinaryOp::LE:		return QStringLiteral("LE");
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

QVector<APointer> BlockANode::expand()
{
	QVector<APointer> ret;
	for (auto s : statements)
		ret.append(s->expand());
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

QVector<APointer> InitOrAccumulateANode::expand()
{
	return QVector<APointer>{sharedFromThis()};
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

OperatorCallANode::OperatorCallANode(const QString& name, APointer list, bool isForward)
	: ANode(ANodeType::OperatorCall), name(name), list(list), isForward(isForward)
{
}

QJsonObject OperatorCallANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "OperatorCall";
	ret["name"] = name;
	ret["params"] = list->toJson();
	ret["isForward"] = isForward ? "true" : "false";
	return ret;
}

OperatorDefineANode::OperatorDefineANode(const QString& opName, const QString& userName, QVariantHash&& configData)
	: ANode(ANodeType::OperatorDefine), opName(opName), 
	userName(userName), 
	configData(std::move(configData))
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

QVector<APointer> OperatorDefineANode::expand()
{
	return QVector<APointer>{sharedFromThis()};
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

LossFuntionDefineANode::LossFuntionDefineANode(const QString& lossName, const QString& outputName, const QVariantHash& config)
	: ANode(ANodeType::LossDefine), lossName(lossName), config(config)
{
	this->config["outputName"] = outputName;
}

QJsonObject LossFuntionDefineANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "LossDefine";
	ret["lossName"] = lossName;
	ret["config"] = QJsonObject::fromVariantHash(config);
	return ret;
}

QVector<APointer> LossFuntionDefineANode::expand()
{
	return QVector<APointer>{sharedFromThis()};
}

LossFunctionCallANode::LossFunctionCallANode(const QString& lossName, APointer pred, APointer real, bool isForward)
	: ANode(ANodeType::LossCall), lossName(lossName), pred(pred), real(real), isForward(isForward)
{
}

QJsonObject LossFunctionCallANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "LossCall";
	ret["lossName"] = lossName;
	ret["pred"] = pred->toJson();
	ret["real"] = real->toJson();
	ret["isForward"] = isForward ? "true" : "false";
	return ret;
}

OptimizerDefineANode::OptimizerDefineANode(const QString& optimizerName, QStringList&& operatorNames, const QVariantHash& optimizerConfig)
	: ANode(ANodeType::OptimizerDefine), optimizerName(optimizerName), optimizerConfig(optimizerConfig)
{
	this->optimizerConfig["operators"] = operatorNames;
}

QJsonObject OptimizerDefineANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "OptimizerDefine";
	ret["optimizerName"] = optimizerName;
	ret["optimizerConfig"] = QJsonObject::fromVariantHash(optimizerConfig);
	return ret;
}

QVector<APointer> OptimizerDefineANode::expand()
{
	return QVector<APointer>{sharedFromThis()};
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

QVector<APointer> AssignmentANode::expand()
{
	return QVector<APointer>{sharedFromThis()};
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

QVector<APointer> OptimizerCallANode::expand()
{
	return QVector<APointer>{sharedFromThis()};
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

QVector<APointer> ToUndefineANode::expand()
{
	return QVector<APointer>{sharedFromThis()};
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

QVector<APointer> WhileANode::expand()
{
	auto expanded = block->expand();
	auto newBlock = makeShared<BlockANode>(std::move(expanded));
	return QVector<APointer>{makeShared<WhileANode>(condition, newBlock)};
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

QVector<APointer> ForANode::expand()
{
	auto ret = init->expand();
	ret.append(whileNode->expand());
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

InsertPointANode::InsertPointANode(int point) : ANode(ANodeType::InsertPoint), point(point)
{
}

QJsonObject InsertPointANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "InsertPoint";
	ret["pointname"] = point;
	return ret;
}

TemplateBlockANode::TemplateBlockANode(APointer block, QSharedPointer<QHash<int, APointer>> hooks)
	: ANode(ANodeType::TemplateBlock), block(block), hooks(hooks)
{
}

QJsonObject TemplateBlockANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "Template";
	ret["block"] = block->toJson();
	return ret;
}

QVector<APointer> TemplateBlockANode::expand()
{
	QVector<APointer> ret;
	assert(block->type == ANodeType::Block);
	for (auto s : ((BlockANode*)(block.get()))->statements) {
		if (s->type == ANodeType::InsertPoint) {
			int point = ((InsertPointANode*)(s.get()))->point;
			auto iter = (*hooks).find(point);
			if (iter == (*hooks).end()) {
				QString errmsg = QString("invalid insert point, no name: %1").arg(point);
				throw std::runtime_error(errmsg.toStdString());
			}
			ret.append(iter.value()->expand());
		}
		else {
			ret.append(s->expand());
		}
	}
	return ret;
}

ObserveANode::ObserveANode(const QString& id, const QStringList& stringlist) 
	: ANode(ANodeType::Observe), stringlist(stringlist), id(id) {}

QVector<APointer> ObserveANode::expand()
{
	return QVector<APointer>{sharedFromThis()};
}

QJsonObject ObserveANode::toJson() const {
	QJsonObject ret;
	ret["type"] = "Observe";
	ret["id"] = id;
	QJsonArray arr;
	for (const auto& name : stringlist)
		arr.append(name);
	ret["stringlist"] = arr;
	return ret;
}

QJsonObject FloatANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "Float";
	ret["value"] = value;
	return ret;
}

IfANode::IfANode(APointer condition, APointer block, APointer elseBlock)
	: ANode(ANodeType::If), condition(condition), block(block), elseBlock(elseBlock)
{
}

QJsonObject IfANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "If";
	ret["condition"] = condition->toJson();
	ret["block"] = block->toJson();
	if (elseBlock)
		ret["elseBlock"] = elseBlock->toJson();
	return ret;
}

QVector<APointer> IfANode::expand()
{
	auto blockexpanded = block->expand();
	auto b = ast::makeBlock(std::move(blockexpanded));
	APointer elseExpanded = nullptr;
	if (elseBlock) {
		auto e = elseBlock->expand();
		elseExpanded = ast::makeBlock(std::move(e));
	}
	return { makeShared<IfANode>(condition, b, elseExpanded) };
}

QJsonObject BoolANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "Bool";
	ret["value"] = value ? "True" : "False";
	return ret;
}

QJsonObject CallANode::toJson() const
{
	QJsonObject ret;
	ret["type"] = "Call";
	ret["caller"] = caller->toJson();
	ret["params"] = params->toJson();
	return ret;
}

QVector<APointer> CallANode::expand()
{
	return { sharedFromThis() };
}
