#include "FakeTensor.h"
#include "GNode.h"
#include "GraphContext.h"

FakeTensor::FakeTensor(GraphContext* ctx, GPointer active) : ctx(ctx), active(active)
{
}

FakeTensor FakeTensor::ffn(size_t I, size_t D, size_t O)
{
	return this->linear(I, D).gelu().linear(D, O);
}

FakeTensor FakeTensor::linear(size_t I, size_t O)
{
	static int a = 0;
	QString wname = QString("linear_w_%1").arg(a);
	QString bname = QString("linear_b_%1").arg(a);
	a++;
	InitConfig wconfig;
	wconfig.scale = sqrt(2.0f / I);
	wconfig.type = InitType::Randn;
	auto W = ctx->makeParam(wname, { O, I }, wconfig, OptimizerConfig::ADAMW);
	InitConfig bconfig;
	bconfig.type = InitType::Zero;
	auto b = ctx->makeParam(bname, { O }, bconfig, OptimizerConfig::ADAMW);
	return this->matmul(W.transpose()) + b;
}

FakeTensor FakeTensor::conv2D(size_t O, size_t K, size_t stride, size_t padding)
{
	static int a = 0;
	QString name = QString("conv2D_%1").arg(a++);
	auto op = makeShared<Conv2DOperatorNode>(O, K, stride, padding);
	ctx->registerOperator(op, name);
	auto result = op->forward(active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::maxPool2D(size_t H, size_t W, size_t C, size_t K, size_t stride, size_t padding)
{
	static int a = 0;
	QString name = QString("maxPool2D_%1").arg(a++);
	auto op = makeShared<MaxPool2DOperatorNode>(H, W, C, K, stride, padding);
	ctx->registerOperator(op, name);
	auto result = op->forward(active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::avgPool2D(size_t H, size_t W, size_t C, size_t K, size_t stride, size_t padding, bool isCountPad)
{
	static int a = 0;
	QString name = QString("avgPool2D_%1").arg(a++);
	auto op = makeShared<AvgPool2DOperatorNode>(H, W, C, K, stride, padding, isCountPad);
	ctx->registerOperator(op, name);
	auto result = op->forward(active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::flatten()
{
	static int a = 0;
	QString name = QString("flatten_%1").arg(a++);
	auto op = makeShared<FlattenOperatorGNode>();
	ctx->registerOperator(op, name);
	auto result = op->forward(active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::batchNorm(size_t C, float momentum, float eps)
{
	static int a = 0;
	QString name = QString("batchNorm_%1").arg(a++);
	auto op = makeShared<BatchNormGNode>(C, momentum, eps);
	ctx->registerOperator(op, name);
	auto result = op->forward(active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::layerNorm(float eps)
{
	static int a = 0;
	QString name = QString("layerNorm_%1").arg(a++);
	auto op = makeShared<LayerNormGNode>(eps);
	ctx->registerOperator(op, name);
	auto result = op->forward(active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::embedding(size_t V, size_t D)
{
	static int a = 0;
	QString name = QString("embedding_%1").arg(a++);
	auto op = makeShared<EmbeddingGNode>(V, D);
	ctx->registerOperator(op, name);
	auto result = op->forward(active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::attention(size_t H)
{
	static int a = 0;
	QString name = QString("attention_%1").arg(a++);
	auto op = makeShared<AttentionGNode>(H);
	ctx->registerOperator(op, name);
	auto result = op->forward(active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::relu()
{
	static int a = 0;
	QString name = QString("relu_%1").arg(a++);
	auto op = makeShared<ReluOperatorNode>();
	ctx->registerOperator(op, name);
	auto result = op->forward(active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::gelu()
{
	static int a = 0;
	QString name = QString("gelu_%1").arg(a++);
	auto op = makeShared<GeluOperatorNode>();
	ctx->registerOperator(op, name);
	auto result = op->forward(active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::matmul(const FakeTensor& r)
{
	throwDiffCtx(r);
	auto matmulOp = makeShared<MatmulOperatorNode>();
	static int a = 0;
	QString name = QString("matmul_%1").arg(a++);
	ctx->registerOperator(matmulOp, name);
	auto result = matmulOp->forward(active, r.active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::add(const FakeTensor& r)
{
	throwDiffCtx(r);
	auto addOp = makeShared<AddOpGNode>();
	static int a = 0;
	QString name = QString("add_%1").arg(a++);
	ctx->registerOperator(addOp, name);
	auto result = addOp->forward(active, r.active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::transpose()
{
	auto mtOp = makeShared<MatTransposeNode>();
	static int a = 0;
	QString name = QString("mt_%1").arg(a++);
	ctx->registerOperator(mtOp, name);
	auto result = mtOp->forward(active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::operator+(const FakeTensor& r)
{
	return add(r);
}

FakeTensor FakeTensor::dropout(float p)
{
	auto drOp = makeShared<DropoutGNode>(p);
	static int a = 0;
	QString name = QString("dropout_%1").arg(a++);
	ctx->registerOperator(drOp, name);
	auto result = drOp->forward(active);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::forward(const QVector<FakeTensor>& tensors)
{
	QVector<GPointer> pointers;
	for (const auto& t : tensors) {
		throwDiffCtx(t);
		pointers.push_back(t.active);
	}
	auto result = active->forward(pointers);
	return FakeTensor(ctx, result);
}

FakeTensor FakeTensor::forward(const FakeTensor& other)
{
	return forward(QVector<FakeTensor>{ other });
}

FakeTensor FakeTensor::forward(const FakeTensor& l, const FakeTensor& r)
{
	return forward(QVector<FakeTensor>{ l, r });
}

void FakeTensor::throwDiffCtx(const FakeTensor& r) const
{
	if (r.ctx != ctx) throw std::runtime_error("different graph");
}


