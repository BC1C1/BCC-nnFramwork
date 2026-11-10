#pragma once

#include <qvector.h>
#include "Tensor.h"

class Operator
{
public:
	Operator() = default;
	Operator(const Operator&) = delete;
	Operator& operator=(const Operator&) = delete;
public:
	virtual QVector<Tensor> forward(const QVector<Tensor*>& matrixes) = 0;
	virtual QVector<Tensor> backward(const QVector<Tensor*>& matrixes) = 0;
	virtual QVector<QVector<Tensor*>> getParams() = 0;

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
	QVector<QVector<Tensor*>> getParams() {
		return QVector<QVector<Tensor*>>{ { &W, &dW, &mW, &vW }, { &b, &db, &mb, &vb } };
	}
private:
	virtual QVector<Tensor> forward(const QVector<Tensor*>& matrixes) override {
		// A is ((N OH OW), (I K K)), kernel is (O, (I K K)), bias is (1, O), 
		// out is (N, (O OH OW))
		assert(matrixes.size() == 1);
		const Tensor& x = *matrixes[0];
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
	virtual QVector<Tensor> backward(const QVector<Tensor*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = *matrixes[0];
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
		W = Tensor::randn({ data.O, data.I }, 1.0f / sqrt(data.I * data.O));
		b = Tensor::zero(1, data.O);
		dW = Tensor::zero(data.O, data.I);
		db = Tensor::zero(1, data.O);
		mW = Tensor::zero(data.O, data.I);
		mb = Tensor::zero(1, data.O);
		vW = Tensor::zero(data.O, data.I);
		vb = Tensor::zero(1, data.O);
	}
public:
	QVector<QVector<Tensor*>> getParams() override {
		return QVector<QVector<Tensor*>>{ { &W, &dW, &mW, &vW }, { &b, &db, &mb, &vb } };
	}

private:
	virtual QVector<Tensor> forward(const QVector<Tensor*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& x = *matrixes[0];
		this->x = x;
		return { x.matmul(W.transpose()) + b };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = *matrixes[0];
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

class ReLUOp : public Operator
{
public:
	ReLUOp() {}
	virtual QVector<QVector<Tensor*>> getParams() override { return {}; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& x = *matrixes[0];
		forwardCache = Tensor::relu(x);
		return { forwardCache };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = *matrixes[0];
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
	virtual QVector<QVector<Tensor*>> getParams() override { return {}; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& x = *matrixes[0];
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
	virtual QVector<Tensor> backward(const QVector<Tensor*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = *matrixes[0];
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

class FlattenOperator : public Operator
{
public:
	FlattenOperator() {}
	virtual ~FlattenOperator() {}
	virtual QVector<QVector<Tensor*>> getParams() override { return {}; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& x = *matrixes[0];
		shape = x.shape();
		rank = x.rank();
		if (rank < 2) throw std::runtime_error("Tensors with a rank less than two can't be flattened");
		int c = 1;
		for (int i = 1; i < x.rank(); i++) {
			c *= x.dim(i);
		}
		return { x.view({ (int)x.dim(0), c }) };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = *matrixes[0];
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
	virtual QVector<QVector<Tensor*>> getParams() override { return {}; }
private:
	virtual QVector<Tensor> forward(const QVector<Tensor*>& matrixes) override {
		assert(matrixes.size() == 2);
		const Tensor& x1 = *matrixes[0];
		const Tensor& x2 = *matrixes[1];
		return { x1 + x2 };
	}
	virtual QVector<Tensor> backward(const QVector<Tensor*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Tensor& grad = *matrixes[0];
		return { grad.clone(), grad.clone() };
	}
};