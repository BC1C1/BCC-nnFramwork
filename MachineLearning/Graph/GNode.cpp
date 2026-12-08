#include "GNode.h"


int VariableNode::nameCnt = 1;

GPointer GNode::forward(const QVector<GPointer>& inputs)
{
	if (getType() == GNodeType::Variable) throw;
	auto obj = sharedFromThis();
	auto result = makeShared<VariableNode>(); // 以后换成返回值节点，认为是VariableNode的子类有一定道理
	for (const auto& p : inputs) {
		p->addNext(obj);
		this->addInput(p);
	}
	this->addNext(result);
	result->addInput(obj);
	return result;
}

GPointer GNode::forward(GPointer input) {
	return forward(QVector<GPointer>{ input });
}

GPointer GNode::forward(GPointer inputA, GPointer inputB)
{
	return forward(QVector<GPointer>{ inputA, inputB });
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

Conv2DOperatorNode::Conv2DOperatorNode(size_t O, size_t K, size_t stride, size_t padding)
	: GNode(GNodeType::Conv2DOp, FusionRole::Producer), O(O), K(K), stride(stride), padding(padding)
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

AddOpGNode::AddOpGNode() : GNode(GNodeType::AddOp)
{
}

BatchNormGNode::BatchNormGNode(size_t C, float m, float eps)
	: GNode(GNodeType::BatchNorm, FusionRole::Normalizer), C(C), m(m), eps(eps)
{
}

AvgPool2DOperatorNode::AvgPool2DOperatorNode(size_t H, size_t W, size_t C, size_t K, size_t stride, size_t padding, bool isCountPad)
	: GNode(GNodeType::AvgPool2DOp), H(H), W(W), C(C),
	OH((H + 2 * padding - K) / stride + 1),
	OW((W + 2 * padding - K) / stride + 1), K(K), stride(stride), padding(padding),
	isCountPad(isCountPad)
{
}

EmbeddingGNode::EmbeddingGNode(size_t V, size_t D)
	: GNode(GNodeType::Embedding), V(V), D(D)
{
}

AttentionGNode::AttentionGNode(size_t H)
	: GNode(GNodeType::Attention), H(H)
{
}

ParamOperatorNode::ParamOperatorNode(OptimizerConfig type, ParamInitConfig config)
	: GNode(GNodeType::Param), type(type), config(config)
{
}

MatmulOperatorNode::MatmulOperatorNode()
	: GNode(GNodeType::Matmul)
{
}

MatTransposeNode::MatTransposeNode()
	: GNode(GNodeType::MatTranspose)
{
}

DropoutGNode::DropoutGNode(float p)
	: GNode(GNodeType::Dropout), p(p)
{
}

LayerNormGNode::LayerNormGNode(float eps)
	: GNode(GNodeType::LayerNorm), eps(eps)
{
}
