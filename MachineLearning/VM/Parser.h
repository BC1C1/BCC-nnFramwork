#pragma once

#include <qsharedpointer>
#include "GNode.h"
#include "AstNode.h"
#include "qhash.h"
#include "qset.h"
#include "qstack.h"

class Parser
{
public:
	Parser() {}
	void setGraph(const QPair<Graph, QHash<QString, GPointer>>& graph) {
		this->graph = graph.first;
		this->ops = graph.second;
	}
	APointer parseForward() {
		return parseForwardExpressions();
	}
	APointer parseTrain() { return nullptr; } // 其实是三棵树，第一颗是前向，第二颗是反向，第三颗是更新参数
private:
	APointer parseForwardExpressions() {
		QVector<APointer> statements;
		// 1. operator define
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
				auto op = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
				statements.append(op);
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
				auto op = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
				statements.append(op);
				break;
			}
			case GNodeType::ReLUOp: {
				auto obj = (ReluOperatorNode*)(op.get());
				QString name = "ReLUOperator";
				auto op = makeShared<OperatorDefineANode>(name, obj->name);
				statements.append(op);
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
				auto op = makeShared<OperatorDefineANode>(name, obj->name, std::move(configData));
				statements.append(op);
				break;
			}
			case GNodeType::Variable:
			default:
				break;
			}
		}

		// 2. graph
		auto& inputs = graph.inputs;
		auto& outputs = graph.outputs;
		QStack<APointer> pointerStack;
		QStack<GPointer> nexts;
		for (auto& node : outputs) {
			// 拿到一个节点，先塞入所有前向，深度优先
			QStack<GPointer> temp;
			temp.push(node);
			while (!temp.isEmpty()) {
				auto n = temp.pop();
				nexts.push(n);
				for (auto n_ : n->getInputs())
					temp.push(n_->sharedFromThis());
			}
		}
		while (!nexts.isEmpty()) {
			auto node = nexts.pop();
			auto type = node->getType();
			switch (type)
			{
			// 遇到一个在输入列表里的变量，说明这是一个新路径的起点
			// 遇到一个在输出列表里的变量，说明这是一个路径的终点
			// 其它情况暂时啥也不用做，后面可以缓存一些东西
			case GNodeType::Variable:
			{
				auto name = ((VariableNode*)(node.get()))->getName();
				if (inputs.contains(node)) {
					pointerStack.push(makeShared<VariableANode>(name));
				}
				else if (outputs.contains(node)) {
					auto obj = makeShared<VariableANode>(name);
					auto assign = makeShared<AssignmentANode>(obj, pointerStack.pop());
					pointerStack.push(assign);
				}
				else {

				}
				break;
			}
			// 遇到算子，看一眼栈，操作数其实一定够，不够就爆炸，有缓存可能要稍微改一下，先不加缓存
			case GNodeType::LinearOp:
			{
				auto obj = (LinearOperatorNode*)(node.get());
				QVector<APointer> list;
				list.append(pointerStack.pop());
				auto l = makeShared<ListANode>(std::move(list));
				auto op = makeShared<OperatorCallANode>(obj->name, l);
				pointerStack.push(op);
				break;
			}
			case GNodeType::Conv2DOp:
			{
				auto obj = (Conv2DOperatorNode*)(node.get());
				QVector<APointer> list;
				list.append(pointerStack.pop());
				auto l = makeShared<ListANode>(std::move(list));
				auto op = makeShared<OperatorCallANode>(obj->name, l);
				pointerStack.push(op);
				break;
			}
			case GNodeType::ReLUOp:
			{
				auto obj = (ReluOperatorNode*)(node.get());
				QVector<APointer> list;
				list.append(pointerStack.pop());
				auto l = makeShared<ListANode>(std::move(list));
				auto op = makeShared<OperatorCallANode>(obj->name, l);
				pointerStack.push(op);
				break;
			}
			case GNodeType::MaxPool2DOp:
			{
				auto obj = (MaxPool2DOperatorNode*)(node.get());
				QVector<APointer> list;
				list.append(pointerStack.pop());
				auto l = makeShared<ListANode>(std::move(list));
				auto op = makeShared<OperatorCallANode>(obj->name, l);
				pointerStack.push(op);
				break;
			}
			default:
			{
				throw;
			}
			}
		}

		for (auto& p : pointerStack) {
			statements.append(p);
		}
		return makeShared<BlockANode>(std::move(statements));
	}
private:
	Graph graph;
	QHash<QString, GPointer> ops;
};

