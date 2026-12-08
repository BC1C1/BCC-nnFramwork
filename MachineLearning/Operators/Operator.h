#pragma once

#include <qvector.h>
#include "Tensor.h"
#include "qsharedpointer.h"
#include "OptimizerConfig.h"

struct OperatorParam {
	Tensor* w, *g, *m, *v;
	OptimizerConfig type;
};

class Operator
{
public:
	Operator() = default;
	Operator(const Operator&) = delete;
	Operator& operator=(const Operator&) = delete;
public:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) = 0;
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) = 0;
	virtual QVector<OperatorParam> getParams() = 0;
	virtual int getInputCount() const = 0;
	virtual int getOutputCount() const = 0;

	virtual ~Operator() = default;
public:
	QString name;
};

class ParamsOp : public Operator
{
public:
	ParamsOp(OptimizerConfig type, ParamInitConfig config, const QString& username) 
		: type(type), whash(qHash(username)) {
		w = Tensor();
		auto t = config.config.type;
		switch (t)
		{
		case ParamInitType::InitType::Zero:
			w = Tensor::zero(config.shape);
			break;
		case ParamInitType::InitType::One:
			w = Tensor(config.shape);
			w.fill(1);
			break;
		case ParamInitType::InitType::Randn:
			w = Tensor::randn(config.shape, config.config.scale, whash);
			break;
		default:
			throw std::runtime_error("Unclear ParamInitType");
			break;
		}
		d = Tensor::zeroLike(w);
		m = Tensor::zeroLike(w);
		v = Tensor::zeroLike(w);
	}
public:
	virtual QVector<OperatorParam> getParams() override {
		return {
			OperatorParam{ &w, &d, &m, &v, type },
		};
	}
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == getInputCount());
		return { w };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == getOutputCount());
		d = matrixes[0];
		return { Tensor() };
	}
private:
	Tensor w, d, m, v;
	OptimizerConfig type;
	size_t whash;
};

class MatTransposeOp : public Operator
{
public:
	MatTransposeOp() {}
public:
	virtual QVector<OperatorParam> getParams() override { return {}; }
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == getInputCount());
		return { matrixes[0].transpose() };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == getOutputCount());
		return { matrixes[0].transpose() };
	}
};

class MatmulOp : public Operator
{
public:
	MatmulOp() {}
public:
	virtual QVector<OperatorParam> getParams() override { return {}; }
	virtual int getInputCount() const override { return 2; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == getInputCount());
		A = matrixes[0];
		B = matrixes[1];
		return { A.matmul(B) };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == getOutputCount());
		auto& dC = matrixes[0];
		auto dA = dC.matmul(B.transpose());
		auto dB = A.transpose().matmul(dC);
		return { dA.reduceTo(A.getView()), dB.reduceTo(B.getView()) };
	}
private:
	Tensor A, B;
};

class AddOp : public Operator
{
public:
	AddOp() {}
	virtual ~AddOp() {}
	virtual QVector<OperatorParam> getParams() override { return {}; }
	virtual int getInputCount() const override { return 2; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == 2);
		const Tensor& x1 = matrixes[0];
		const Tensor& x2 = matrixes[1];
		x1View = x1.getView();
		x2View = x2.getView();
		return { x1 + x2 };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = matrixes[0];
		return { grad.reduceTo(x1View), grad.reduceTo(x2View) };
	}
private:
	Basic::View x1View, x2View;
};

class DropoutOp : public Operator
{
public:
	struct DropoutConfig { float p; };
public:
	DropoutOp(const DropoutConfig& config, const QString& username) 
		: p(config.p), layerhash(qHash(username)) {}
public:
	virtual QVector<OperatorParam> getParams() override { return {}; }
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == getInputCount());
		auto x = matrixes[0];
		if (!isTrain) return { x };
		if (!rand.isSameShape(x)) rand = Tensor::noInitLike(x);
		launchFillByHash(rand.data(), rand.size(), 42, layerhash, step);
		step++;
		return { x.drop_inplace(rand, p) };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == getOutputCount());
		auto grad = matrixes[0];
		return { grad.drop_inplace(rand, p) };
	}
private:
	Tensor rand;
	float p;
	size_t layerhash, step = 0;
};

class Conv2DOp : public Operator
{
public:
	struct Conv2DConfigData {
		size_t O, K, stride, padding;
	};
public:
	Conv2DOp() {}
	Conv2DOp(const Conv2DConfigData& data, const QString& username) 
		: data(data), whash(qHash(username)) {}
public:
	virtual QVector<OperatorParam> getParams() override {
		return QVector<OperatorParam>{
			OperatorParam{ &W, &dW, &mW, &vW, OptimizerConfig::ADAMW },
			OperatorParam{ &b, &db, &mb, &vb, OptimizerConfig::ADAM }
		};
	}
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		// A is ((N OH OW), (I K K)), kernel is (O, (I K K)), bias is (1, O), 
		// out is (N, (O OH OW))
		assert(matrixes.size() == 1);
		const Tensor& x = matrixes[0];
		reshape(x);
		auto N = x.dim(0);
		H_ = x.dim(2);
		W_ = x.dim(3);
		OH = (H_ + 2 * data.padding - data.K) / data.stride + 1;
		OW = (W_ + 2 * data.padding - data.K) / data.stride + 1;
		A = x.view({ N, I * H_ * W_ })
			.im2col(N, I, H_, W_, data.K, data.stride, data.padding);
		Tensor ret(N, data.O * OH * OW);
		launchConv2DGemmKernel(A.data(), W.data(), b.data(), ret.data(), N, OH, OW,
			I, data.O, data.K);
		return { ret.view({ N, data.O, OH, OW }) };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = matrixes[0];
		auto N = grad.dim(0);
		auto dP = grad.view({ N, data.O, OH, OW });
		dP = dP.permute({ 0, 2, 3, 1 }).contiguous();
		dP = dP.view({ N * OH * OW, data.O });
		dW = dP.transpose().matmul(A);
		db = dP.sumCols();
		auto dA = dP.matmul(W);
		auto ret = dA.col2im(N, I, H_, W_, data.K, data.stride, data.padding);
		return { ret.view({ N, I, H_, W_ }) };
	}
private:
	void reshape(const Tensor& x) {
		auto I = x.dim(1);
		if (I != this->I) {
			W = Tensor::randn({ data.O, I * data.K * data.K },
				std::sqrt(2.0 / (I * data.K * data.K)), whash);
			b = Tensor::zero(1, data.O);
			dW = Tensor::zero(data.O, I * data.K * data.K);
			db = Tensor::zero(1, data.O);
			mW = Tensor::zero(data.O, I * data.K * data.K);
			mb = Tensor::zero(1, data.O);
			vW = Tensor::zero(data.O, I * data.K * data.K);
			vb = Tensor::zero(1, data.O);
			this->I = I;
		}
	}
private:
	size_t I = 0;
	size_t H_, W_, OH, OW;
	Conv2DConfigData data;
	Tensor A;
	Tensor dW, db, mW, mb, vW, vb;
	Tensor W, b;
	size_t whash;
};

class LinearOp : public Operator
{
public:
	struct LinearConfitData { size_t I, O; };
public:
	LinearOp() {}
	LinearOp(const LinearConfitData& data, const QString& username) : data(data), whash(qHash(username)) {
		W = Tensor::randn({ data.O, data.I }, sqrt(2.0f / data.I), whash);
		b = Tensor::zero(1, data.O);
		dW = Tensor::zero(data.O, data.I);
		db = Tensor::zero(1, data.O);
		mW = Tensor::zero(data.O, data.I);
		mb = Tensor::zero(1, data.O);
		vW = Tensor::zero(data.O, data.I);
		vb = Tensor::zero(1, data.O);
	}
public:
	virtual QVector<OperatorParam> getParams() override {
		return QVector<OperatorParam>{
			OperatorParam{ &W, &dW, &mW, &vW, OptimizerConfig::ADAMW },
				OperatorParam{ &b, &db, &mb, &vb, OptimizerConfig::ADAM }
		};
	}
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == 1);
		const Tensor& x = matrixes[0];
		this->x = x;
		return { x.matmul(W.transpose()) + b };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = matrixes[0];
		dW = grad.transpose().matmul(x);
		db = grad.sumCols();
		return { grad.matmul(W) };
	}
private:
	LinearConfitData data;
	Tensor x;
	Tensor W, b;
	Tensor dW, db, mW, mb, vW, vb;
	size_t whash;
};

// see dim(1) as feature
class BatchNormOp : public Operator
{
public:
	struct BatchNormConfig { size_t C; float momentum, epsilon; };
public:
	BatchNormOp(const BatchNormConfig& config) : config(config) {
		gamma = Tensor(1, config.C);
		gamma.fill(1);
		beta = Tensor::zero(1, config.C);
		dW = Tensor::zero(1, config.C);
		db = Tensor::zero(1, config.C);
		mW = Tensor::zero(1, config.C);
		mb = Tensor::zero(1, config.C);
		vW = Tensor::zero(1, config.C);
		vb = Tensor::zero(1, config.C);
		running_miu = Tensor::zero(1, config.C);
		running_sigma = Tensor(1, config.C);
		running_sigma.fill(1);
		sigma = Tensor(1, config.C);
		sigma.fill(1);
	}
	virtual ~BatchNormOp() {}
	virtual QVector<OperatorParam> getParams() override {
		return QVector<OperatorParam>{
			OperatorParam{ &gamma, &dW, &mW, &vW, OptimizerConfig::ADAM },
			OperatorParam{ &beta, &db, &mb, &vb, OptimizerConfig::ADAM }
		};
	}
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == 1);
		const Tensor& x = matrixes[0];
		assert(x.dim(1) == config.C);

		std::vector<size_t> list(x.rank());
		std::iota(list.begin(), list.end(), 0);
		for (int i = 1; i < x.rank() - 1; i++) list[i]++;
		list[x.rank() - 1] = 1;

		auto N = x.dim(0);
		auto M = x.size() / x.dim(1);
		auto T = M / x.dim(0);
		auto t = x;
		if (T != 1) {
			t = x.view({ N, config.C, T }).permute({ 0, 2, 1 });
		}
		else {
			t = x.permute(list);
		}
		auto x_ = t.reshape({ M, config.C });
		const size_t K = 128;
		Tensor y(M, config.C);

		if (isTrain) {
			Tensor miu(1, config.C);
			launchSumOneDim(x_.data(), miu.data(), M, config.C, 1.0f / M, K);
			launchSigmaOneDim(x_.data(), sigma.data(), miu.data(), M, config.C, 1.0f / M, K);
			xhat = Tensor(M, config.C);
			launchBNOutAndCacheKernel(x_.data(), miu.data(), sigma.data(), y.data(), xhat.data(),
				gamma.data(), beta.data(), config.epsilon, M, config.C, K);
			launchUpdateRunningMiuAndVar(miu.data(), sigma.data(), running_miu.data(), running_sigma.data(),
				config.momentum, M, config.C);
		}
		else {
			// xhat = Tensor();
			launchBNOutKernel(x_.data(), running_miu.data(), running_sigma.data(), y.data(),
				gamma.data(), beta.data(), config.epsilon, M, config.C, K);
		}

		if (T != 1) {
			y = y.view({ N, T, config.C }).permute({ 0, 2, 1 }).contiguous();
			// 接着还要展开, T 来自x从dim(2)开始一直到dim(rank - 1)
			auto temp_s = y.shape();
			std::vector<size_t> s(temp_s.begin(), temp_s.begin() + 2);
			auto temp_xs = x.shape();
			s.insert(s.end(), temp_xs.begin() + 2, temp_xs.begin() + x.rank());
			return { y.view(s) };
		}
		else {
			// 此时y只是M, C和输入的N, C完全一样
			return { y };
		}
	}

	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = matrixes[0];
		assert(grad.dim(1) == config.C);

		std::vector<size_t> list(grad.rank());
		std::iota(list.begin(), list.end(), 0);
		for (int i = 1; i < grad.rank() - 1; i++) {
			list[i]++;
		}
		list[grad.rank() - 1] = 1;

		auto N = grad.dim(0);
		auto M = grad.size() / grad.dim(1);
		auto T = M / N;

		auto t = grad;
		if (T != 1) {
			t = grad.view({ N, config.C, T }).permute({ 0, 2, 1 });
		}
		else {
			t = grad.permute(list);
		}
		auto grad_ = t.reshape({ M, config.C });

		const size_t K = 128;
		db = grad_.sumCols();
		dW = (grad_ * xhat).sumCols();
		Tensor dxhat = grad_ * gamma; // (M, C) * (1, C)
		Tensor dxhat_mean(1, config.C);
		launchSumOneDim(dxhat.data(), dxhat_mean.data(), M, config.C, (float)1 / M, K);

		Tensor dxhat_xhat_mean(1, config.C);
		launchSumElementwiseMulOneDim(xhat.data(), dxhat.data(), dxhat_xhat_mean.data(), M, config.C,
			(float)1 / M, K);

		Tensor dx(M, config.C);
		launchBNBackward(grad_.data(), gamma.data(), xhat.data(), sigma.data(), dxhat_mean.data(),
			dxhat_xhat_mean.data(), dx.data(), config.epsilon, M, config.C, K);
		if (T != 1) {
			dx = dx.view({ N, T, config.C }).permute({ 0, 2, 1 }).contiguous();
			auto temp_dx_shape = dx.shape();
			std::vector<size_t> s(temp_dx_shape.begin(), temp_dx_shape.begin() + 2);
			auto temp_grad_shape = grad.shape();
			s.insert(s.end(), temp_grad_shape.begin() + 2, temp_grad_shape.begin() + grad.rank());

			return { dx.view(s) };
		}
		else {
			return { dx };
		}
	}

private:
	BatchNormConfig config;
	Tensor gamma, beta;
	Tensor dW, mW, vW, db, mb, vb;
	Tensor running_miu, running_sigma;
	Tensor xhat, sigma;
};

class ReLUOp : public Operator
{
public:
	ReLUOp() {}
	virtual QVector<OperatorParam> getParams() override { return {}; }
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == 1);
		const Tensor& x = matrixes[0];
		forwardCache = Tensor::relu(x);
		return { forwardCache };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = matrixes[0];
		return { Tensor::relu_b(grad, forwardCache) };
	}
private:
	Tensor forwardCache;
};

class GeLUOp : public Operator
{
public:
	GeLUOp() {}
	virtual QVector<OperatorParam> getParams() override { return {}; }
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == getInputCount());
		x = matrixes[0];
		return { Tensor::gelu(x) };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == getOutputCount());
		auto& dy = matrixes[0];
		return { Tensor::gelu_b(x, dy) };
	}
private:
	Tensor x;
};

class MaxPool2DOp : public Operator
{
public:
	struct MaxPoolConfigData { size_t H, W, OH, OW, C, K, stride; };
public:
	MaxPool2DOp() {}
	MaxPool2DOp(const MaxPoolConfigData& data) : data(data) {}
	virtual ~MaxPool2DOp() override {
		if (maxIndex) cudaFreeAsync_throw(maxIndex);
	}
	virtual QVector<OperatorParam> getParams() override { return {}; }
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == 1);
		const Tensor& x = matrixes[0];
		if (x.rank() != 4)
			throw std::runtime_error("The 2D pooling layer doesn't accept parameters that aren't four-dimensional.");
		auto N = x.dim(0);
		if (N != N_) {
			if (maxIndex) {
				cudaFreeAsync_throw(maxIndex); 
				maxIndex = nullptr;
			}
			cudaMallocAsync_throw(&maxIndex, sizeof(size_t) * N * data.C * data.OH * data.OW);
			N_ = N;
		}
		Tensor ret(N, data.C * data.OH * data.OW);
		launchMaxPool2DForward(x.data_gpu(), ret.data_gpu(), 
			N, data.C, data.H, data.W, data.K, data.stride, maxIndex);
		return { ret.view({N, data.C, data.OH, data.OW}) };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = matrixes[0];
		if (grad.rank() != 4)
			throw std::runtime_error("The 2D pooling layer doesn't accept parameters that aren't four-dimensional.");
		auto N = grad.dim(0);
		Tensor ret = Tensor::zero(N, data.C * data.H * data.W);
		launchMaxPool2DBackward(grad.data_gpu(), ret.data_gpu(), 
			N, data.C, data.H, data.W, data.K, data.stride, maxIndex);
		return { ret.view({ N, data.C, data.H, data.W }) };
	}
private:
	MaxPoolConfigData data;
	size_t* maxIndex = nullptr; // gpu ptr
	size_t N_ = 0;
};

class AvgPool2DOp : public Operator
{
public:
	struct AvgPool2DConfig { size_t C, H, W, OH, OW, ksize, stride, padding; bool isCountPad; };
public:
	AvgPool2DOp() {}
	AvgPool2DOp(const AvgPool2DConfig& config) : config(config) {}
	virtual ~AvgPool2DOp() override = default;
	virtual QVector<OperatorParam> getParams() override { return {}; }
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == 1);
		const Tensor& x = matrixes[0];
		if (x.rank() != 4)
			throw std::runtime_error(
				"The 2D pooling layer doesn't accept parameters that aren't four-dimensional.");
		auto N = x.dim(0), C = x.dim(1);
		Tensor ret({ N, C, config.OH, config.OW });
		launchAvgPool2DForward(x.data(), ret.data(), N, C, config.H, config.W, config.ksize, config.stride,
			config.padding, config.isCountPad);
		return { ret };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = matrixes[0];
		if (grad.rank() != 4)
			throw std::runtime_error("The 2D pooling layer doesn't accept parameters that aren't four-dimensional.");
		auto N = grad.dim(0), C = grad.dim(1);
		Tensor ret({ N, C, config.H, config.W });
		launchAvgPool2DBackward(grad.data(), ret.data(), N, C, config.H, config.W, config.ksize,
			config.stride, config.padding, config.isCountPad);
		return { ret };
	}
private:
	AvgPool2DConfig config;
};

class FlattenOperator : public Operator
{
public:
	FlattenOperator() {}
	virtual ~FlattenOperator() {}
	virtual QVector<OperatorParam> getParams() override { return {}; }
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == 1);
		const Tensor& x = matrixes[0];
		shape = x.shape();
		std::copy(shape.begin(), shape.end(), this->shape.begin());
		if (shape.size() < 2) throw std::runtime_error("Tensors with a rank less than two can't be flattened");
		size_t c = 1;
		for (int i = 1; i < x.rank(); i++) {
			c *= x.dim(i);
		}
		return { x.view({ x.dim(0), c }) };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = matrixes[0];
		std::vector<int> s(shape.size());
		for (int i = 0; i < shape.size(); i++)
			s[i] = shape[i];
		return { grad.view(shape) };
	}
private:
	std::vector<size_t> shape;
};

class CompositeOp : public Operator
{
public:
	CompositeOp() {}
public:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == externalSlots.size());
		QVector<Tensor> slots_(slotCount);
		for (int i = 0; i < matrixes.size(); i++)
			slots_[externalSlots[i]] = matrixes[i];
		for (const Step& s : steps) {
			QVector<Tensor> ins;
			for (const InputRef& r : s.inputs) {
				ins.append(r.external ? slots_[externalSlots[r.index]] : slots_[steps[r.index].outputs[r.port]]);
			}
			auto outs = s.op->forward(ins, isTrain);
			for (int j = 0; j < outs.size(); j++)
				slots_[s.outputs[j]] = outs[j];
		}
		QVector<Tensor> ret;
		for (int slot : resultSlots)
			ret.append(slots_[slot]);
		return ret;
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == resultSlots.size());
		QVector<Tensor> slots_(slotCount);
		QVector<bool> has(slotCount, false);

		auto accum = [&](int slot, const Tensor& t) {
			if (has[slot]) { slots_[slot] += t; }
			else { slots_[slot] = t; has[slot] = true; }
			};

		// 还是把变量加载进来
		for (int i = 0; i < resultSlots.size(); i++) {
			accum(resultSlots[i], matrixes[i]);
		}
		// 反向要反过来执行
		for (auto iter = steps.rbegin(); iter != steps.rend(); ++iter) {
			auto& step = (*iter);
			QVector<Tensor> ins;
			for (const auto& ou : step.outputs) {
				ins.append(slots_[ou]);
			}
			auto outs = step.op->backward(ins);
			for (int j = 0; j < step.inputs.size(); j++) {
				auto& inputref = step.inputs[j];
				int idx = inputref.external ? externalSlots[inputref.index] : steps[inputref.index].outputs[inputref.port];
				accum(idx, outs[j]);
			}
		}
		QVector<Tensor> ret;
		for (int slot : externalSlots)
			ret.append(slots_[slot]);
		return ret;
	}
	;
public:
	struct InputRef {
		bool external;
		int index;
		int port;
	};
	struct Step {
		QSharedPointer<Operator> op;
		QVector<InputRef> inputs;
		QVector<int> outputs;
	};
	QVector<Step> steps;
	QVector<int> externalSlots;
	QVector<int> resultSlots;
	int slotCount = 0;
};

class EmbeddingOp : public Operator
{
public:
	struct EmbeddingConfig { size_t V, D; };
public:
	EmbeddingOp() {}
	EmbeddingOp(const EmbeddingConfig& config, const QString& username) 
		: V(config.V), D(config.D), whash(qHash(username)) {
		wordList = Tensor::randn({ V, D }, 1.0f, whash);
		dw = Tensor::zero(V, D);
		mw = Tensor::zero(V, D);
		vw = Tensor::zero(V, D);
	}
	virtual QVector<OperatorParam> getParams() override { 
		return {
			OperatorParam{ &wordList, &dw, &mw, &vw, OptimizerConfig::ADAMW }
		};
	}
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == getInputCount());
		auto& x = matrixes[0];
		// x is (B, S) wordlist is (V, D)
		x_ = x;
		auto B = x.dim(0), S = x.dim(1);
		Tensor result({ B, S, D });
		launchEmbeddingForward(x.data(), wordList.data(), result.data(), B, S, D);
		return { result };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == getOutputCount());
		auto& grad = matrixes[0];
		// grad is (B, S, D), wordList is (V, D)
		auto B = grad.dim(0), S = grad.dim(1);
		launchEmbeddingBackward(grad.data(), x_.data(), dw.data(), B, S, D, V);
		return { Tensor() }; // 注意这里返回空，这里dx也没意义
	}
private:
	Tensor wordList;
	Tensor dw, mw, vw;
	Tensor x_;
	size_t V, D;
	size_t whash;
};

class AttentionOp : public Operator
{
public:
	struct AttentionConfig {};
public:
	AttentionOp(const AttentionConfig& config) : 
		qhash_(qHash(name + "q")),
		khash(qHash(name + "k")),
		vhash(qHash(name + "v"))
		{}
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
	virtual QVector<OperatorParam> getParams() override {
		return {
			{ &Wq, &dq, &mq, &vq, OptimizerConfig::ADAMW },
			{ &Wk, &dk, &mk, &vk, OptimizerConfig::ADAMW },
			{ &Wv, &dv, &mv, &vv, OptimizerConfig::ADAMW }
		};
	}
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == getInputCount());
		x = matrixes[0];
		auto B = x.dim(0), S = x.dim(1), D = x.dim(2);
		reshape(D);
		// x is (B, S, D)
		Q = x.matmul(Wq);
		K = x.matmul(Wk);
		V = x.matmul(Wv);
		auto Z_raw = Q.matmul(K.transpose());
		launchMaskWithScaleInplace(Z_raw.data(), 1.0f / sqrtf(D), S, S, B);
		launchSoftmaxInplace(Z_raw.data(), B * S, S);
		P = Z_raw;
		return { P.matmul(V) };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == getOutputCount());
		auto& grad = matrixes[0];
		auto B = grad.dim(0), S = grad.dim(1);
		auto dV = P.transpose().matmul(grad);
		auto dP = grad.matmul(V.transpose());
		auto dZ = P * (dP - (dP * P).view({ B * S, S }).sumRows().view({ B, S, 1 }));
		dZ = dZ * (1.0f / sqrtf(D));
		auto dQ = dZ.matmul(K);
		auto dK = dZ.transpose().matmul(Q);
		auto dx = dQ.matmul(Wq.transpose()) + dK.matmul(Wk.transpose()) + dV.matmul(Wv.transpose());
		//dq = x.transpose().matmul(dQ).view({ B, D * D }).sumCols().view({ D, D });
		//dk = x.transpose().matmul(dK).view({ B, D * D }).sumCols().view({ D, D });
		//dv = x.transpose().matmul(dV).view({ B, D * D }).sumCols().view({ D, D });
		auto x_ = x.view({ B * S, D }).transpose();
		dq = x_.matmul(dQ.view({ B * S, D }));
		dk = x_.matmul(dK.view({ B * S, D }));
		dv = x_.matmul(dV.view({ B * S, D }));
		return { dx };
	}
private:
	void reshape(size_t D) {
		if (this->D != D) {
			this->D = D;
			Wq = Tensor::randn({ D, D }, 1.0f, qhash_);
			Wk = Tensor::randn({ D, D }, 1.0f, khash);
			Wv = Tensor::randn({ D, D }, 1.0f, vhash);
			dq = Tensor::zero({ D, D });
			dk = Tensor::zero({ D, D });
			dv = Tensor::zero({ D, D });
			mq = Tensor::zero({ D, D });
			mk = Tensor::zero({ D, D });
			mv = Tensor::zero({ D, D });
			vq = Tensor::zero({ D, D });
			vk = Tensor::zero({ D, D });
			vv = Tensor::zero({ D, D });
		}
	}
private:
	size_t D = 0;
	Tensor Wq, Wk, Wv;
	Tensor dq, dk, dv, mq, mk, mv, vq, vk, vv;
	Tensor x, P, Q, K, V;
	size_t qhash_, khash, vhash;
};

class MultiHeadAttentionOp : public Operator
{
public:
	struct MultiHeadAttentionConfig { size_t H; };
public:
	MultiHeadAttentionOp(const MultiHeadAttentionConfig& config, const QString& username) : H(config.H),
		qhash_(qHash(username + "q")),
		khash(qHash(username + "k")),
		vhash(qHash(username + "v")),
		ohash(qHash(username + "o"))
		{}
public:
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
	virtual QVector<OperatorParam> getParams() override {
		return {
			{ &Wq, &dq, &mq, &vq, OptimizerConfig::ADAMW },
			{ &Wk, &dk, &mk, &vk, OptimizerConfig::ADAMW },
			{ &Wv, &dv, &mv, &vv, OptimizerConfig::ADAMW },
			{ &Wo, &do_, &mo, &vo, OptimizerConfig::ADAMW }
		};
	}
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == getInputCount());
		x = matrixes[0];
		auto B = x.dim(0), S = x.dim(1), D = x.dim(2);
		reshape(D);
		auto dh = D / H;
		// x is (B, S, D), W is (D, D), Q is (B, S, D), view to (B, S, H, dh), permute to (B, H, S, dh)
		std::vector<size_t> temp1 = { B, S, H, dh };
		std::vector<size_t> temp2 = { 0, 2, 1, 3 };
		Q = x.matmul(Wq); Q = Q.view(temp1).permute(temp2).contiguous();
		K = x.matmul(Wk); K = K.view(temp1).permute(temp2).contiguous();
		V = x.matmul(Wv); V = V.view(temp1).permute(temp2).contiguous();
		auto Z_raw = Q.matmul(K.transpose()); // Z is (B, H, S, S)
		launchMaskWithScaleInplace(Z_raw.data(), 1.0f / sqrtf(dh), S, S, B * H);
		launchSoftmaxInplace(Z_raw.data(), B * H * S, S);
		P = Z_raw;
		C = P.matmul(V).permute(temp2).reshape({ B, S, D }); // C is (B, S, D)
		return { C.matmul(Wo) };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == getOutputCount());
		auto& grad = matrixes[0];
		auto B = grad.dim(0), S = grad.dim(1);
		auto dh = D / H;
		// gard is (B, S, D)
		std::vector<size_t> temp1 = { B, S, H, dh };
		std::vector<size_t> temp2 = { 0, 2, 1, 3 };
		do_ = C.view({ B * S, D }).transpose().matmul(grad.view({B * S, D})); // (D, D)
		auto dC = grad.matmul(Wo.transpose()).view(temp1).permute(temp2).contiguous(); // (B, H, S, dk)
		auto dV = P.transpose().matmul(dC); // (B, H, S, dk)
		auto dP = dC.matmul(V.transpose()); // (B, H, S, S)
		auto dZ = P * (dP - (dP * P).view({ B * H * S, S }).sumRows().view({ B, H, S, 1 })); // (B, H, S, S)
		dZ = dZ * (1.0f / sqrtf(dh));
		auto dQ = dZ.matmul(K); // (B, H, S, dk)
		auto dK = dZ.transpose().matmul(Q); // (B, H, S, dk)
		dQ = dQ.permute(temp2).reshape({ B, S, D });
		dK = dK.permute(temp2).reshape({ B, S, D });
		dV = dV.permute(temp2).reshape({ B, S, D });
		auto x_ = x.view({ B * S, D }).transpose();
		dq = x_.matmul(dQ.view({ B * S, D }));
		dk = x_.matmul(dK.view({ B * S, D }));
		dv = x_.matmul(dV.view({ B * S, D }));
		//dq = x.transpose().matmul(dQ).view({ B, D * D }).sumCols().view({ D, D });
		//dk = x.transpose().matmul(dK).view({ B, D * D }).sumCols().view({ D, D });
		//dv = x.transpose().matmul(dV).view({ B, D * D }).sumCols().view({ D, D });
		auto dx = dQ.matmul(Wq.transpose()) + dK.matmul(Wk.transpose()) + dV.matmul(Wv.transpose());
		return { dx };
	}

private:
	void reshape(size_t D) {
		if (D % H != 0) throw std::runtime_error("unexceped num for head");
		if (this->D != D) {
			this->D = D;
			Wq = Tensor::randn({ D, D }, 1.0f, qhash_);
			Wk = Tensor::randn({ D, D }, 1.0f, khash);
			Wv = Tensor::randn({ D, D }, 1.0f, vhash);
			Wo = Tensor::randn({ D, D }, 1.0f, ohash);
			dq = Tensor::zero({ D, D });
			dk = Tensor::zero({ D, D });
			dv = Tensor::zero({ D, D });
			do_ = Tensor::zero({ D, D });
			mq = Tensor::zero({ D, D });
			mk = Tensor::zero({ D, D });
			mv = Tensor::zero({ D, D });
			mo = Tensor::zero({ D, D });
			vq = Tensor::zero({ D, D });
			vk = Tensor::zero({ D, D });
			vv = Tensor::zero({ D, D });
			vo = Tensor::zero({ D, D });
		}
	}
private:
	size_t D = 0, H = 0;
	Tensor Wq, Wk, Wv, Wo;
	Tensor dq, dk, dv, do_, mq, mk, mv, mo, vq, vk, vv, vo;
	Tensor x, Q, K, V, P, C;
	size_t qhash_, khash, vhash, ohash;
};

class LayerNormOp : public Operator
{
public:
	struct LayerNormConfig { float eps; };
public:
	LayerNormOp(const LayerNormConfig& config) : eps(config.eps) {}
	virtual int getInputCount() const override { return 1; }
	virtual int getOutputCount() const override { return 1; }
	virtual QVector<OperatorParam> getParams() override {
		return {
			{ &gamma, &dw, &mw, &vw, OptimizerConfig::ADAMW },
			{ &beta, &db, &mb, &vb, OptimizerConfig::ADAMW }
		};
	}
private:
	virtual QVector<Tensor> forward(const QVector<Tensor>& matrixes, bool isTrain) override {
		assert(matrixes.size() == getInputCount());
		auto& x = matrixes[0];
		reshape(x);
		auto D = x.dim(-1);
		auto miu = x.mean(-1, true);			// (... 1)
		auto t = x - miu;					// (... D)
		auto var = (t * t).mean(-1, true);	// (... 1)
		sd = (var + eps).sqrt();	// sqrt elementwise and inplace, here is the result of add
		xhat = t / sd;
		return { xhat * gamma + beta };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == getOutputCount());
		auto& dy = matrixes[0];
		auto D = xhat.dim(-1);
		auto else_ = xhat.size() / D;
		std::vector<size_t> temp = { else_, D };
		dw = (dy * xhat).view(temp).sum(0);
		db = dy.view(temp).sum(0);
		auto dxhat = dy * gamma;
		auto sum_dxhat = dxhat.sum(/*dim = */ -1, /*keepdim = */true);
		auto sum_dxhat_xhat = (dxhat * xhat).sum(/*dim = */ -1, /*keepdim = */true);
		auto dx = (D * dxhat - sum_dxhat - xhat * sum_dxhat_xhat) / (D * sd);
		return { dx };
	}
private:
	void reshape(const Tensor& x) {
		auto D = x.dim(-1);
		if (gamma.size() != D) { 
			std::vector<size_t> shape = { static_cast<size_t>(D) };
			gamma = Tensor(shape);
			gamma.fill(1);
			beta = Tensor::zeroLike(shape);
			dw = Tensor::zeroLike(gamma);
			db = Tensor::zeroLike(beta);
			mw = Tensor::zeroLike(gamma);
			mb = Tensor::zeroLike(beta);
			vw = Tensor::zeroLike(gamma);
			vb = Tensor::zeroLike(beta);
		}
	}
private:
	float eps = 1e-5;
	Tensor gamma, beta;
	Tensor dw, db, mw, mb, vw, vb;
	Tensor xhat, sd;
};