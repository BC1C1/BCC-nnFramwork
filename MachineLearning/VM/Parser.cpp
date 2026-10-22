#include "Parser.h"

using APointer = ANode::APointer;
void Parser::setData(const QPair<Graph, QHash<QString, GPointer>>& data) {
	graph = data.first;
	ops = data.second;
}

APointer Parser::parse(ParseMode mode) {
	if (mode == ParseMode::Forward) {
		auto block1 = parseOperatorDefines();
		auto block2 = parseForward();
		auto& b1s = ((BlockANode*)(block1.get()))->statements;
		auto& b2s = ((BlockANode*)(block2.get()))->statements;
		QVector<APointer> s(b1s);
		s.append(b2s);
		return makeShared<BlockANode>(std::move(s));
	}
	return nullptr; // temp
}

APointer Parser::parseForward() {
	QVector<APointer> statements;
	for (auto& node : graph.outputs) {
		QVector<GPointer> forwardStack;
		// 拿到一个节点，先塞入所有前向，深度优先
		QStack<GPointer> temp;
		temp.push(node);
		while (!temp.isEmpty()) {
			auto n = temp.pop();
			forwardStack.push_back(n);
			auto& in = n->getInputs();
			for (auto it = in.rbegin(); it != in.rend(); ++it)
				temp.push((*it).toStrongRef());
		}
		int idx = 0;
		parseAssignment(idx, statements, forwardStack); // 第一个一定是某个输出值
		assert(idx == forwardStack.size());
	}
	// 先不加要加载什么输出，到时候lossFunction块决定加载哪些
	return makeShared<BlockANode>(std::move(statements));
}

APointer Parser::parseAssignment(int& idx, QVector<APointer>& statements, QVector<GPointer>& forwardStack) {
	auto node = forwardStack[idx];
	idx++;
	assert(node->getType() == GNodeType::Variable);
	assert(graph.inputs.contains(node) == false);
	auto name = ((VariableNode*)(node.get()))->getName();
	auto left = makeShared<VariableANode>(name);
	auto right = parseExpression(idx, statements, forwardStack);
	// 做两件事情，返回的是左值名字，但是要加入新语句
	statements.append(makeShared<AssignmentANode>(left, right));
	return left;
}

APointer Parser::parseExpression(int& idx, QVector<APointer>& statements, QVector<GPointer>& forwardStack) {
	auto node = forwardStack[idx];
	auto type = node->getType();
	if (type == GNodeType::Variable) {
		auto name = ((VariableNode*)(node.get()))->getName();
		if (graph.inputs.contains(node)) {
			idx++;
			return makeShared<VariableANode>(name);
		}
		else {
			return parseAssignment(idx, statements, forwardStack);
		}
	}
	else {
		idx++;
		auto name = node->getName();
		QVector<APointer> list;
		auto obj = parseExpression(idx, statements, forwardStack);
		list.append(obj);
		auto l = makeShared<ListANode>(std::move(list));
		return makeShared<OperatorCallANode>(name, l);
	}// 以后有多输入算子，这里用switch展开
	return nullptr;
}

APointer Parser::parseOperatorDefines() {
	QVector<APointer> statements; // 收集所有语句
	// 1.收集所有定义
	for (const auto& op : ops) {
		auto type = op->getType();
		switch (type)
		{
		case GNodeType::LinearOp: {
			auto obj = (LinearOperatorNode*)(op.get());
			StringIntHash configData;
			configData["I"] = obj->I;
			configData["O"] = obj->O;
			QString name = "LinearOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::Conv2DOp: {
			auto obj = (Conv2DOperatorNode*)(op.get());
			StringIntHash configData;
			configData["H"] = obj->H;
			configData["W"] = obj->W;
			configData["OH"] = obj->OH;
			configData["OW"] = obj->OW;
			configData["I"] = obj->I;
			configData["O"] = obj->O;
			configData["K"] = obj->K;
			configData["stride"] = obj->stride;
			configData["padding"] = obj->padding;
			QString name = "Conv2DOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::ReLUOp: {
			auto obj = (ReluOperatorNode*)(op.get());
			QString name = "ReLUOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name);
			statements.append(d);
			break;
		}
		case GNodeType::MaxPool2DOp: {
			auto obj = (MaxPool2DOperatorNode*)(op.get());
			StringIntHash configData;
			configData["H"] = obj->H;
			configData["W"] = obj->W;
			configData["OH"] = obj->OH;
			configData["OW"] = obj->OW;
			configData["C"] = obj->C;
			configData["K"] = obj->K;
			configData["stride"] = obj->stride;
			configData["padding"] = obj->padding;
			QString name = "MaxPool2DOperator";
			auto d = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
			statements.append(d);
			break;
		}
		case GNodeType::Variable:
		default:
			break;
		}
	}
	return makeShared<BlockANode>(std::move(statements));
}
