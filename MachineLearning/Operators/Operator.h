#pragma once

#include <qvector.h>
#include "Tensor.h"
#include "qsharedpointer.h"

enum class OptimizerConfig {
	ADAM, ADAMW
};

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
};

class Conv2DOp : public Operator
{
public:
	struct Conv2DConfigData {
		int H, W, OH, OW, I, O, K, stride, padding;
	};
public:
	Conv2DOp() {}
	Conv2DOp(const Conv2DConfigData& data) : data(data) {
		W = Tensor::randn({ data.O, data.I * data.K * data.K },
			std::sqrt(2.0 / (data.I * data.K * data.K)));
		b = Tensor::zero(1, data.O);
		dW = Tensor::zero(data.O, data.I * data.K * data.K);
		db = Tensor::zero(1, data.O);
		mW = Tensor::zero(data.O, data.I * data.K * data.K);
		mb = Tensor::zero(1, data.O);
		vW = Tensor::zero(data.O, data.I * data.K * data.K);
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
		// A is ((N OH OW), (I K K)), kernel is (O, (I K K)), bias is (1, O), 
		// out is (N, (O OH OW))
		assert(matrixes.size() == 1);
		const Tensor& x = matrixes[0];
		int N = x.dim(0);
		//if (x.dim(1) != data.I || x.dim(2) != data.H || x.dim(3) != data.W)
		//	throw std::runtime_error("The shape of tensor x doesn't match what's expected");
		//A = x.im2col(N, data.I, data.H, data.W, data.K, data.stride, data.padding);// ((N OH OW), (I K K))
		//auto ret = A.matmul(W.transpose()) + b;
		//ret = ret.reshape({ N, data.OH, data.OW, data.O });
		//ret = ret.permute({ 0, 3, 1, 2 });
		//ret = ret.reshape({ N, data.O, data.OH, data.OW });
		A = x.view({ N, data.I * data.H * data.W })
			.im2col(N, data.I, data.H, data.W, data.K, data.stride, data.padding);
		Tensor ret(N, data.O * data.OH * data.OW);
		launchConv2DGemmKernel(A.data(), W.data(), b.data(), ret.data(), N, data.OH, data.OW,
			data.I, data.O, data.K);
		return { ret.view({ N, data.O, data.OH, data.OW }) };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = matrixes[0];
		int N = grad.dim(0);
		auto dP = grad.view({ N, data.O, data.OH, data.OW });
		dP = dP.permute({ 0, 2, 3, 1 }).contiguous();
		dP = dP.view({ N * data.OH * data.OW, data.O });
		dW = dP.transpose().matmul(A);
		db = dP.sumCols();
		auto dA = dP.matmul(W);
		auto ret = dA.col2im(N, data.I, data.H, data.W, data.K, data.stride, data.padding);
		return { ret.view({ N, data.I, data.H, data.W }) };
	}
private:
	Conv2DConfigData data;
	Tensor A;
	Tensor dW, db, mW, mb, vW, vb;
	Tensor W, b;
};

class LinearOp : public Operator
{
public:
	struct LinearConfitData { int I, O; };
public:
	LinearOp() {}
	LinearOp(const LinearConfitData& data) : data(data) {
		W = Tensor::randn({ data.O, data.I }, sqrt(2.0f / data.I));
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
};

// see dim(1) as feature
class BatchNormOp : public Operator
{
public:
	struct BatchNormConfig { int C; float momentum, epsilon; };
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

		std::vector<int> list(x.rank());
		std::iota(list.begin(), list.end(), 0);
		for (int i = 1; i < x.rank() - 1; i++) list[i]++;
		list[x.rank() - 1] = 1;

		int N = x.dim(0);
		const int M = x.size() / x.dim(1);
		const int T = M / x.dim(0);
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
			std::vector<int> s(temp_s.begin(), temp_s.begin() + 2);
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

		std::vector<int> list(grad.rank());
		std::iota(list.begin(), list.end(), 0);
		for (int i = 1; i < grad.rank() - 1; i++) {
			list[i]++;
		}
		list[grad.rank() - 1] = 1;

		int N = grad.dim(0);
		const int M = grad.size() / grad.dim(1);
		const int T = M / N;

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
			std::vector<int> s(temp_dx_shape.begin(), temp_dx_shape.begin() + 2);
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

class MaxPool2DOp : public Operator
{
public:
	struct MaxPoolConfigData { int H, W, OH, OW, C, K, stride; };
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
		int N = x.dim(0);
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
		int N = grad.dim(0);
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
	struct AvgPool2DConfig { int C, H, W, OH, OW, ksize, stride, padding; bool isCountPad; };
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
		int N = x.dim(0), C = x.dim(1);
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
		int N = grad.dim(0), C = grad.dim(1);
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
		rank = x.rank();
		if (rank < 2) throw std::runtime_error("Tensors with a rank less than two can't be flattened");
		int c = 1;
		for (int i = 1; i < x.rank(); i++) {
			c *= x.dim(i);
		}
		return { x.view({ (int)x.dim(0), c }) };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = matrixes[0];
		std::vector<int> s(rank);
		for (int i = 0; i < rank; i++)
			s[i] = shape[i];
		return { grad.view(s) };
	}
private:
	std::array<int, 8> shape = {};
	int rank = 0;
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
		return { x1 + x2 };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = matrixes[0];
		return { grad.clone(), grad.clone() };
	}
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