#pragma once

#include "TypeDefine.h"

class Operator
{
public:
	Operator() = default;
	Operator(const Operator&) = delete;
	Operator& operator=(const Operator&) = delete;
public:
	virtual Matrix forward(const Matrix** matrixes, size_t n) = 0;
	virtual Matrix backward(const Matrix** matrixes, size_t n) = 0;

	virtual ~Operator() = default;
};

class MatmulOp : public Operator
{
public:
	Matrix forward(const Matrix& A, const Matrix& B) {
		const Matrix* container[2] = { &A, &B }; // 执行结束之前这两个地址连续，应该没啥问题
		return forward(container, 2);
	}
	
private:
	virtual Matrix forward(const Matrix** matrixes, size_t n) override {
		// 解包
		assert(n == 2);
		const Matrix& A = *matrixes[0], &B = *matrixes[1];
		size_t M = A.isTransposed() ? A.cols() : A.rows();
		size_t N = B.isTransposed() ? B.rows() : B.cols();
		size_t K = A.isTransposed() ? A.rows() : A.cols();
		// 参数校验
		size_t K_ = B.isTransposed() ? B.cols() : B.rows();
		if (K != K_)
			throw std::runtime_error("Dimension mismatch");
		// shape fit
		// do something, now float4 isn’t being used, so do nothing
		// calculate
		Matrix C(M, N);
		if (A.isTransposed()) {
			if (B.isTransposed()) {
				throw std::runtime_error("Hasn't been implemented: matmulTT");
			}
			else {
				launchMatmulTN(A.data_gpu(), B.data_gpu(), C.data_gpu(), M, N, K);
			}
		}
		else {
			if (B.isTransposed()) {
				launchMatmulNT(A.data_gpu(), B.data_gpu(), C.data_gpu(), M, N, K);
			}
			else {
				launchMatmulNN(A.data_gpu(), B.data_gpu(), C.data_gpu(), M, N, K, 64, 64, 16);
			}
		}
		return C;
	}

	virtual Matrix backward(const Matrix** matrixes, size_t n) override {
		return Matrix();
	}
};

class Conv2DOp : public Operator 
{
public:
	struct Conv2DConfigData {
		size_t H, W, OH, OW, I, O, K, stride, padding;
	};
public:
	Conv2DOp() {}
	Conv2DOp(const Conv2DConfigData& data) : data(data) {
		W = Matrix::randnMatrix(data.O, data.I * data.K * data.K,
			std::sqrt(2.0 / (data.I * data.K * data.K)));
		b = Matrix::zeroMatrix(1, data.O);
		dW = Matrix::zeroMatrix(data.O, data.I * data.K * data.K);
		db = Matrix::zeroMatrix(1, data.O);
		mW = Matrix::zeroMatrix(data.O, data.I * data.K * data.K);
		mb = Matrix::zeroMatrix(1, data.O);
		vW = Matrix::zeroMatrix(data.O, data.I * data.K * data.K);
		vb = Matrix::zeroMatrix(1, data.O);
	}
public:
	Matrix forward(const Matrix& x, const Matrix& kernel, const Matrix& bias) {
		const Matrix* container[3] = { &x, &kernel, &bias };
		return forward(container, 3);
	}
	Matrix backward(const Matrix& grad, const Matrix& kernel) {
		const Matrix* container[2] = { &grad, &kernel };
		return backward(container, 2);
	}
public:
	std::vector<ParamPtr> getParams() {
		return { { &W, &dW, &mW, &vW }, { &b, &db, &mb, &vb } };
	}
private:
	virtual Matrix forward(const Matrix** matrixes, size_t n) override {
		// A is ((N OH OW), (I K K)), kernel is (O, (I K K)), bias is (1, O), 
		// out is (N, (O OH OW)) （kernel内部完成重整）
		assert(n == 3);
		const Matrix& x = *matrixes[0], & kernel = *matrixes[1], & bias = *matrixes[2];
		size_t N = x.rows();
		size_t O = kernel.rows();
		bool is_right = x.cols() == data.I * data.H * data.W;
		bool is_valid = is_right && data.I * data.K * data.K == kernel.cols() && O == bias.cols();
		if (!is_valid) throw std::runtime_error("Dimension mismatch");
		W = kernel; b = bias;
		A = Matrix(N * data.OH * data.OW, data.I * data.K * data.K);
		launchIm2col(x.data_gpu(), A.data_gpu(),
			N, data.I, data.H, data.W, data.OH, data.OW, data.K, data.stride, data.padding);
		Matrix ret(N, O * data.OH * data.OW);
		launchConv2DGemmKernel(A.data_gpu(), kernel.data_gpu(), bias.data_gpu(), ret.data_gpu(),
			N, data.OH, data.OW, data.I, data.O, data.K);
		return ret;
	}
	virtual Matrix backward(const Matrix** matrixes, size_t n) override {
		assert(n == 2);
		const Matrix& grad = *matrixes[0], & kernel = *matrixes[1];
		size_t N = grad.rows();
		// 校验
		dP = Matrix(N * data.OH * data.OW, data.O);
		launchConv2DBackwardReshape(grad.data_gpu(), dP.data_gpu(), grad.rows(), data.O, data.OH, data.OW);
		// dW 已分配
		launchMatmulTN(dP.data_gpu(), A.data_gpu(), dW.data_gpu(), dW.rows(), dW.cols(), A.rows());
		launchSumCols(dP.data_gpu(), db.data_gpu(), dP.rows(), data.O);
		dA = Matrix(N * data.OH * data.OW, data.I * data.K * data.K);
		launchMatmulNN(dP.data_gpu(), kernel.data_gpu(), dA.data_gpu(), 
			dA.rows(), dA.cols(), kernel.rows(), 64, 64, 16);
		Matrix ret(N, data.I * data.H * data.W);
		launchFillInplace(ret.data_gpu(), ret.size(), 0.0f);
		launchCol2im(dA.data_gpu(), ret.data_gpu(),
			N, data.I, data.H, data.W, data.OH, data.OW, data.K, data.stride, data.padding);
		return ret;
	}
private:
	Conv2DConfigData data;
	Matrix A;
	Matrix dP, dA;
	Matrix dW, db, mW, mb, vW, vb;
	Matrix W, b;// 仅做保存
};

class LinearOp : public Operator
{
public:
	struct LinearConfitData { size_t I, O; };
public:
	LinearOp() {}
	LinearOp(const LinearConfitData& data) : data(data) {
		W = Matrix::zeroMatrix(data.O, data.I);
		b = Matrix::zeroMatrix(1, data.O);
		dW = Matrix::zeroMatrix(data.O, data.I);
		db = Matrix::zeroMatrix(1, data.O);
		mW = Matrix::zeroMatrix(data.O, data.I);
		mb = Matrix::zeroMatrix(1, data.O);
		vW = Matrix::zeroMatrix(data.O, data.I);
		vb = Matrix::zeroMatrix(1, data.O);
	}
public:
	Matrix forward(const Matrix& x, const Matrix& W, const Matrix& b) {
		const Matrix* container[3] = { &x, &W, &b };
		return forward(container, 3);
	}

	Matrix backward(const Matrix& grad, const Matrix& W) {
		const Matrix* container[2] = { &grad, &W };
		return backward(container, 2);
	}
public:
	std::vector<ParamPtr> getParams() {
		return { { &W, &dW, &mW, &vW }, { &b, &db, &mb, &vb } };
	}

private:
	virtual Matrix forward(const Matrix** matrixes, size_t n) override {
		assert(n == 3);
		const Matrix& x = *matrixes[0], & W = *matrixes[1], & b = *matrixes[2];
		this->W = W; this->b = b; this->x = x;
		bool is_valid = (x.cols() == data.I) && 
						(W.rows() == data.O) && 
						(W.cols() == data.I) && 
						(b.cols() == data.O);
		if (!is_valid) throw std::runtime_error("Dimension mismatch");
		Matrix ret(x.rows(), data.O);
		launchLinearForward(x.data_gpu(), W.data_gpu(), b.data_gpu(), ret.data_gpu(), data.I, data.O, x.rows());
		return ret;
	}
	virtual Matrix backward(const Matrix** matrixes, size_t n) override {
		assert(n == 2);
		const Matrix& grad = *matrixes[0], & W = *matrixes[1];
		MatmulOp op;
		auto ret = op.forward(grad, W);
		dW = op.forward(grad.transpose(), x);
		launchSumCols(grad.data_gpu(), db.data_gpu(), grad.rows(), data.O);
		return ret;
	}
private:
	LinearConfitData data;
	Matrix x;
	Matrix W, b;
	Matrix dW, db, mW, mb, vW, vb;
};

class ReLUOp : public Operator
{
public:
	ReLUOp() {}
public:
	Matrix forward(const Matrix& x) {
		const Matrix* container[1] = { &x, };
		return forward(container, 1);
	}
	Matrix backward(const Matrix& grad) {
		const Matrix* container[1] = { &grad, };
		return backward(container, 1);
	}
private:
	virtual Matrix forward(const Matrix** matrixes, size_t n) override {
		assert(n == 1);
		const Matrix& x = *matrixes[0];
		forwardCache = Matrix(x.rows(), x.cols());
		launchReLUForward(x.data_gpu(), forwardCache.data_gpu(), x.rows(), x.cols());
		return forwardCache;
	}
	virtual Matrix backward(const Matrix** matrixes, size_t n) override {
		assert(n == 1);
		const Matrix& grad = *matrixes[0];
		Matrix ret(grad.rows(), grad.cols());
		launchReLUBackward(grad.data_gpu(), forwardCache.data_gpu(), ret.data_gpu(),
			grad.rows(), grad.cols());
		return ret;
	}
private:
	Matrix forwardCache;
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
public:
	Matrix forward(const Matrix& x) {
		const Matrix* container[1] = { &x, };
		return forward(container, 1);
	}
	Matrix backward(const Matrix& grad) {
		const Matrix* container[1] = { &grad, };
		return backward(container, 1);
	}
private:
	virtual Matrix forward(const Matrix** matrixes, size_t n) override {
		assert(n == 1);
		const Matrix& x = *matrixes[0];
		size_t N = x.rows();
		if (N != N_) {
			if (maxIndex) {
				cudaFreeAsync_throw(maxIndex); 
				maxIndex = nullptr;
			}
			cudaMallocAsync_throw(&maxIndex, sizeof(size_t) * N * data.C * data.OH * data.OW);
			N_ = N;
		}
		Matrix ret(N, data.C * data.OH * data.OW);
		launchMaxPool2DForward(x.data_gpu(), ret.data_gpu(), 
			x.rows(), data.C, data.H, data.W, data.K, data.stride, maxIndex);
		return ret;
	}
	virtual Matrix backward(const Matrix** matrixes, size_t n) override {
		assert(n == 1);
		const Matrix& grad = *matrixes[0];
		size_t N = grad.rows();
		Matrix ret = Matrix::zeroMatrix(N, data.C * data.H * data.W);
		launchMaxPool2DBackward(grad.data_gpu(), ret.data_gpu(), 
			N, data.C, data.H, data.W, data.K, data.stride, maxIndex);
		return ret;
	}
private:
	MaxPoolConfigData data;
	size_t* maxIndex = nullptr; // gpu ptr
	size_t N_ = 0;
};