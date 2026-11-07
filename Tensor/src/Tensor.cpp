#include "Tensor.h"

Tensor Tensor::transpose() const
{
    if (isMatrix()) {
        Array newShape = { dim(1), dim(0) };
        Array newStride = { strides()[1], strides()[0] };
        View newView(rank(), offset(), newShape, newStride);
        Tensor ret(*this);
        ret.view = newView;
        return ret;
    }
    throw std::runtime_error("TODO:");
}

bool Tensor::isTransposed() const
{
    return rank() == 2 && strides()[0] == 1 && strides()[1] == shape()[0];
}

Tensor Tensor::zero(std::initializer_list<int> shape)
{
    Tensor ret(shape);
    launchFillInplace(ret.data(), ret.size(), 0.0f);
    return ret;
}

Tensor Tensor::randn(std::initializer_list<int> shape, float scale)
{
    Tensor ret(shape);
    launchFillNormal(ret.data(), ret.size(), 0.0f, scale);
    return ret;
}

void Tensor::fill(float value)
{
    detach();
    launchFillInplace(data(), size(), value);
}

Tensor Tensor::add(const Tensor& A, const Tensor& B)
{
    if (A.isMatrix() && B.isMatrix()) {
        auto a = A.contiguous();
        auto b = B.contiguous();
        auto row = a.dim(0);
        auto col = a.dim(1);
        assert(b.dim(0) == row);
        assert(b.dim(1) == col);
        Tensor ret(row, col);
        launchAdd(a.data(), b.data(), ret.data(), row * col);
        return ret;
    }
    throw std::runtime_error("TODO:");
}

Tensor Tensor::sub(const Tensor& A, const Tensor& B)
{
    if (A.isMatrix() && B.isMatrix()) {
        auto a = A.contiguous();
        auto b = B.contiguous();
        auto row = a.dim(0);
        auto col = a.dim(1);
        assert(b.dim(0) == row);
        assert(b.dim(1) == col);
        Tensor ret(row, col);
        launchSub(a.data(), b.data(), ret.data(), row * col);
        return ret;
    }
    throw std::runtime_error("TODO:");
}

Tensor Tensor::scaleMul(const Tensor& A, float value)
{
    if (A.isMatrix()) {
        auto row = A.dim(0);
        auto col = A.dim(1);
        auto a = A.contiguous();
        Tensor ret(row, col);
        launchScaleMul(a.data(), ret.data(), row * col, value);
        return ret;
    }
    throw std::runtime_error("TODO:");
}

void Tensor::iadd(Tensor& A, const Tensor& B)
{
    if (A.isMatrix() && B.isMatrix()) {
        auto row = A.dim(0);
        auto col = A.dim(1);
        A = A.contiguous();
        auto b = B.contiguous();
        assert(B.dim(0) == row);
        assert(B.dim(1) == col);
        A.detach();
        launchAddInPlace(A.data(), b.data(), row, col);
        return;
    }
    throw std::runtime_error("TODO:");
}

Tensor Tensor::elementwiseMul(const Tensor& A, const Tensor& B)
{
    if (A.isMatrix() && B.isMatrix()) {
        auto row = A.dim(0);
        auto col = A.dim(1);
        auto a = A.contiguous();
        auto b = B.contiguous();
        assert(b.dim(0) == row);
        assert(b.dim(1) == col);
        Tensor ret(row, col);
        launchElementwiseMul(a.data(), b.data(), ret.data(), row * col);
        return ret;
    }
    throw std::runtime_error("TODO:");
}

Tensor Tensor::matmul(const Tensor& A, const Tensor& B)
{
    if (A.isMatrix() && B.isMatrix()) {
        auto M = A.dim(0);
        auto K = A.dim(1);
        auto N = B.dim(1);
        assert(K == B.dim(0));
        if (!A.isTransposed()) {
            if (!B.isTransposed()) {
                auto N = B.dim(1);
                assert(B.dim(0) == K);
                Tensor ret(M, N);
                launchMatmulNN(A.data(), B.data(), ret.data(), M, N, K, 64, 64, 16);
                return ret;
            }
            else {
                Tensor ret(M, N);
                launchMatmulNT(A.data(), B.data(), ret.data(), M, N, K);
                return ret;
            }
        }
        else {
            if (!B.isTransposed()) {
                Tensor ret(M, N);
                launchMatmulTN(A.data(), B.data(), ret.data(), M, N, K);
                return ret;
            }
            else {
                auto a = A.contiguous();
                return matmul(a, B);
            }
        }
    }
    throw std::runtime_error("TODO:");
}

Tensor Tensor::sumRows() const
{
    if (isMatrix()) {
        auto a = contiguous();
        Tensor ret(dim(0), 1);
        launchSumRows(a.data(), ret.data(), dim(0), dim(1));
        return ret;
    }
    throw std::runtime_error("TODO:");
}

Tensor Tensor::sumCols() const
{
    if (isMatrix()) {
        auto a = contiguous();
        Tensor ret(1, dim(1));
        launchSumCols(a.data(), ret.data(), dim(0), dim(1));
        return ret;
    }
    throw std::runtime_error("TODO:");
}

double Tensor::sum() const
{
    if (isMatrix()) {
        auto a = contiguous();
        return launchSumKernel(a.data(), a.size());
    }
    throw std::runtime_error("TODO:");
}

Tensor Tensor::operator+(const Tensor& other) const
{
    return Tensor::add(*this, other);
}

Tensor Tensor::operator+=(const Tensor& other)
{
    Tensor::iadd(*this, other);
    return *this;
}

Tensor Tensor::elementwiseMul(const Tensor& other) const
{
    return elementwiseMul(*this, other);
}

Tensor Tensor::matmul(const Tensor& other) const
{
    return Tensor::matmul(*this, other);
}
