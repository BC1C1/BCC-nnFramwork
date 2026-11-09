#include "GNode.h"


int VariableNode::nameCnt = 1;

GPointer GNode::forward(GPointer input) {
	// auto ret = this->forward(input)
	if (getType() == GNodeType::Variable) throw;
	auto obj = sharedFromThis();
	auto result = makeShared<VariableNode>();
	input->addNext(obj);
	this->addInput(input);
	this->addNext(result);
	result->addInput(obj);
	return result;
}

void GNode::addNext(GPointer next) {
	nexts.push_back(next);
}

void GNode::addInput(GPointer input) {
	inputs.push_back(input.toWeakRef());
}

VariableNode::VariableNode(const QString& n) : GNode(GNodeType::Variable) {
	if (n.isEmpty()) {
		name = QString("name_%1").arg(nameCnt);
		nameCnt++;
	}
	else
		name = n;
}

LinearOperatorNode::LinearOperatorNode(size_t I, size_t O) : GNode(GNodeType::LinearOp), I(I), O(O) {}

Conv2DOperatorNode::Conv2DOperatorNode(size_t H, size_t W, size_t I, size_t O, size_t K, size_t stride, size_t padding)
	: GNode(GNodeType::Conv2DOp), H(H), W(W), I(I), O(O),
	OH((H + 2 * padding - K) / stride + 1),
	OW((W + 2 * padding - K) / stride + 1), K(K), stride(stride), padding(padding)
{
}

MaxPool2DOperatorNode::MaxPool2DOperatorNode(size_t H, size_t W, size_t C, size_t K, size_t stride, size_t padding)
	: GNode(GNodeType::MaxPool2DOp), H(H), W(W), C(C),
	OH((H + 2 * padding - K) / stride + 1),
	OW((W + 2 * padding - K) / stride + 1), K(K), stride(stride), padding(padding)
{
}

FlattenOperatorGNode::FlattenOperatorGNode()
	: GNode(GNodeType::FlattenOp)
{
}
