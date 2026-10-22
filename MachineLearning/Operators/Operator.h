#pragma once

#include "TypeDefine.h"
#include <qvector.h>

class Operator
{
public:
	Operator() = default;
	Operator(const Operator&) = delete;
	Operator& operator=(const Operator&) = delete;
public:
	virtual QVector<Matrix> forward(const QVector<Matrix*>& matrixes) = 0;
	virtual QVector<Matrix> backward(const QVector<Matrix*>& matrixes) = 0;
	virtual QVector<QVector<Matrix*>> getParams() = 0;

	virtual ~Operator() = default;
};

class MatmulOp : public Operator
{
public:
	QVector<Matrix> forward(const Matrix& A, const Matrix& B) {
		return forward(QVector<Matrix*>{ const_cast<Matrix*>(&A), const_cast<Matrix*>(&B) });
	}
	
private:
	virtual QVector<Matrix> forward(const QVector<Matrix*>& matrixes) override {
		// 解包
		assert(matrixes.size() == 2);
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
		return { C };
	}

	virtual QVector<Matrix> backward(const QVector<Matrix*>& matrixes) override {
		return QVector<Matrix>();
	}
	virtual QVector<QVector<Matrix*>> getParams() override { return {}; }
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
	QVector<QVector<Matrix*>> getParams() {
		return QVector<QVector<Matrix*>>{ { &W, &dW, &mW, &vW }, { &b, &db, &mb, &vb } };
	}
private:
	virtual QVector<Matrix> forward(const QVector<Matrix*>& matrixes) override {
		// A is ((N OH OW), (I K K)), kernel is (O, (I K K)), bias is (1, O), 
		// out is (N, (O OH OW)) （kernel内部完成重整）
		assert(matrixes.size() == 1);
		const Matrix& x = *matrixes[0];
		size_t N = x.rows();
		size_t O = W.rows();
		bool is_right = x.cols() == data.I * data.H * data.W;
		bool is_valid = is_right && data.I * data.K * data.K == W.cols() && O == b.cols();
		if (!is_valid) throw std::runtime_error("Dimension mismatch");
		A = Matrix(N * data.OH * data.OW, data.I * data.K * data.K);
		launchIm2col(x.data_gpu(), A.data_gpu(),
			N, data.I, data.H, data.W, data.OH, data.OW, data.K, data.stride, data.padding);
		Matrix ret(N, O * data.OH * data.OW);
		launchConv2DGemmKernel(A.data_gpu(), W.data_gpu(), b.data_gpu(), ret.data_gpu(),
			N, data.OH, data.OW, data.I, data.O, data.K);
		return { ret };
	}
	virtual QVector<Matrix> backward(const QVector<Matrix*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Matrix& grad = *matrixes[0];
		size_t N = grad.rows();
		// 校验
		dP = Matrix(N * data.OH * data.OW, data.O);
		launchConv2DBackwardReshape(grad.data_gpu(), dP.data_gpu(), grad.rows(), data.O, data.OH, data.OW);
		launchMatmulTN(dP.data_gpu(), A.data_gpu(), dW.data_gpu(), dW.rows(), dW.cols(), A.rows());
		launchSumCols(dP.data_gpu(), db.data_gpu(), dP.rows(), data.O);
		dA = Matrix(N * data.OH * data.OW, data.I * data.K * data.K);
		launchMatmulNN(dP.data_gpu(), W.data_gpu(), dA.data_gpu(), 
			dA.rows(), dA.cols(), W.rows(), 64, 64, 16);
		Matrix ret(N, data.I * data.H * data.W);
		launchFillInplace(ret.data_gpu(), ret.size(), 0.0f);
		launchCol2im(dA.data_gpu(), ret.data_gpu(),
			N, data.I, data.H, data.W, data.OH, data.OW, data.K, data.stride, data.padding);
		return { ret };
	}
private:
	Conv2DConfigData data;
	Matrix A;
	Matrix dP, dA;
	Matrix dW, db, mW, mb, vW, vb;
	Matrix W, b;
};

class LinearOp : public Operator
{
public:
	struct LinearConfitData { size_t I, O; };
public:
	LinearOp() {}
	LinearOp(const LinearConfitData& data) : data(data) {
		W = Matrix::randnMatrix(data.O, data.I, 1.0f / sqrt(data.I * data.O));
		b = Matrix::zeroMatrix(1, data.O);
		dW = Matrix::zeroMatrix(data.O, data.I);
		db = Matrix::zeroMatrix(1, data.O);
		mW = Matrix::zeroMatrix(data.O, data.I);
		mb = Matrix::zeroMatrix(1, data.O);
		vW = Matrix::zeroMatrix(data.O, data.I);
		vb = Matrix::zeroMatrix(1, data.O);
	}
public:
	QVector<QVector<Matrix*>> getParams() override {
		return QVector<QVector<Matrix*>>{ { &W, &dW, &mW, &vW }, { &b, &db, &mb, &vb } };
	}

private:
	virtual QVector<Matrix> forward(const QVector<Matrix*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Matrix& x = *matrixes[0];
		bool is_valid = (x.cols() == data.I) && 
						(W.rows() == data.O) && 
						(W.cols() == data.I) && 
						(b.cols() == data.O);
		if (!is_valid) throw std::runtime_error("Dimension mismatch");
		this->x = x;
		Matrix ret(x.rows(), data.O);
		launchLinearForward(x.data_gpu(), W.data_gpu(), b.data_gpu(), ret.data_gpu(), data.I, data.O, x.rows());
		return { ret };
	}
	virtual QVector<Matrix> backward(const QVector<Matrix*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Matrix& grad = *matrixes[0];
		MatmulOp op;
		auto ret = op.forward(grad, W);
		dW = op.forward(grad.transpose(), x)[0];
		launchSumCols(grad.data_gpu(), db.data_gpu(), grad.rows(), data.O);
		return { ret };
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
	virtual QVector<QVector<Matrix*>> getParams() override { return {}; }
private:
	virtual QVector<Matrix> forward(const QVector<Matrix*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Matrix& x = *matrixes[0];
		forwardCache = Matrix(x.rows(), x.cols());
		launchReLUForward(x.data_gpu(), forwardCache.data_gpu(), x.rows(), x.cols());
		return { forwardCache };
	}
	virtual QVector<Matrix> backward(const QVector<Matrix*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Matrix& grad = *matrixes[0];
		Matrix ret(grad.rows(), grad.cols());
		launchReLUBackward(grad.data_gpu(), forwardCache.data_gpu(), ret.data_gpu(),
			grad.rows(), grad.cols());
		return { ret };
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
	virtual QVector<QVector<Matrix*>> getParams() override { return {}; }
private:
	virtual QVector<Matrix> forward(const QVector<Matrix*>& matrixes) override {
		assert(matrixes.size() == 1);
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
		return { ret };
	}
	virtual QVector<Matrix> backward(const QVector<Matrix*>& matrixes) override {
		assert(matrixes.size() == 1);
		const Matrix& grad = *matrixes[0];
		size_t N = grad.rows();
		Matrix ret = Matrix::zeroMatrix(N, data.C * data.H * data.W);
		launchMaxPool2DBackward(grad.data_gpu(), ret.data_gpu(), 
			N, data.C, data.H, data.W, data.K, data.stride, maxIndex);
		return { ret };
	}
private:
	MaxPoolConfigData data;
	size_t* maxIndex = nullptr; // gpu ptr
	size_t N_ = 0;
};