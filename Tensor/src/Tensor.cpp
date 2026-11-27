#include "Tensor.h"

Tensor Tensor::broadcastTo(const View& target, int ignoreTail) const
{
    Tensor ret(*this);
    ret.view_ = view_.broadcastTo(target, ignoreTail);
    return ret;
}

Tensor Tensor::transpose() const
{
    Tensor ret(*this);
    ret.view_ = view_.transpose();
    return ret;
}

int Tensor::rows() const {
    if (!isMatrix())
        throw std::runtime_error("only Matrix has attribute: row");
    return dim(0);
}

int Tensor::cols() const
{
    if (!isMatrix())
        throw std::runtime_error("only Matrix has attribute: col");
    return dim(1);
}

bool Tensor::isTransposed() const
{
    return view_.isTransposed();
}

Tensor Tensor::noInitLike(const View& other)
{
    return Tensor(other.getShape(), other.getRank());
}

Tensor Tensor::noInitLike(const Tensor& other)
{
    return noInitLike(other.getView());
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
    // 如果形状相同且连续，走最简单的模式
    if (A.isSameShape(B) && A.isContiguous() && B.isContiguous()) {
        Tensor C(A.shape(), A.rank());
        launchAdd(A.data(), B.data(), C.data(), A.size());
        return C;
    }
    View targetView = A.view_.broadcastShape(B.view_);
    if (!targetView.isValid())
        throw std::runtime_error("cannot broadcast");
    auto a = A.broadcastTo(targetView);
    auto b = B.broadcastTo(targetView);
    Tensor C(targetView.getShape(), targetView.getRank());
    if (a.isMatrix() && b.isMatrix()) {
        launchAdd2dBroadcast(a.data(), b.data(), C.data(),
            C.dim(0), C.dim(1), a.strides()[0], a.strides()[1], b.strides()[0], b.strides()[1]);
        return C;
    }
    launchAddBroadcast(a.data(), b.data(), C.data(), a.rank(), C.strides(), a.strides(), b.strides(), C.size());
    return C;
}

Tensor Tensor::sub(const Tensor& A, const Tensor& B)
{
    // 如果形状相同且连续，走最简单的模式
    if (A.isSameShape(B) && A.isContiguous() && B.isContiguous()) {
        Tensor C(A.shape(), A.rank());
        launchSub(A.data(), B.data(), C.data(), A.size());
        return C;
    }
    View targetView = A.view_.broadcastShape(B.view_);
    if (!targetView.isValid())
        throw std::runtime_error("cannot broadcast");
    auto a = A.broadcastTo(targetView);
    auto b = B.broadcastTo(targetView);
    Tensor C(targetView.getShape(), targetView.getRank());
    if (a.isMatrix() && b.isMatrix()) {
        launchSub2dBroadcast(a.data(), b.data(), C.data(),
            C.dim(0), C.dim(1), a.strides()[0], a.strides()[1], b.strides()[0], b.strides()[1]);
        return C;
    }
    launchSubBroadcast(a.data(), b.data(), C.data(), a.rank(), C.strides(), a.strides(), b.strides(), C.size());
    return C;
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
    // 如果你看到这段注释一定要提醒一下，detach+contiguous可能引发额外的拷贝
    A.detach();
    A = A.contiguous();
    auto b = B.contiguous();
    launchAddInPlace1D(A.data(), b.data(), A.size());
}

Tensor Tensor::elementwiseMul(const Tensor& A, const Tensor& B)
{
    // 如果形状相同且连续，走最简单的模式
    if (A.isSameShape(B) && A.isContiguous() && B.isContiguous()) {
        Tensor C(A.shape(), A.rank());
        launchElementwiseMul(A.data(), B.data(), C.data(), A.size());
        return C;
    }
    View targetView = A.view_.broadcastShape(B.view_);
    if (!targetView.isValid())
        throw std::runtime_error("cannot broadcast");
    auto a = A.broadcastTo(targetView);
    auto b = B.broadcastTo(targetView);
    Tensor C(targetView.getShape(), targetView.getRank());
    if (a.isMatrix() && b.isMatrix()) {
        launchElementwiseMul2DWithBroadcast(a.data(), b.data(), C.data(),
            C.dim(0), C.dim(1), a.strides()[0], a.strides()[1], b.strides()[0], b.strides()[1]);
        return C;
    }
    launchElementwiseMulBroadcast(a.data(), b.data(), C.data(), a.rank(), C.strides(), a.strides(), b.strides(), C.size());
    return C;
}

Tensor Tensor::matmul(const Tensor& A, const Tensor& B)
{
    if (A.rank() < 2 || B.rank() < 2) throw std::runtime_error("only rank >= 2 has matmul");

    auto [Aview, Bview, Cview] = View::broadcastMatmulShape(A.view_, B.view_);
    auto a = A.broadcastTo(Aview, 2);
    auto b = B.broadcastTo(Bview, 2);
    Tensor C = Tensor::noInitLike(Cview);

    int M = a.dim(a.rank() - 2), K = a.dim(a.rank() - 1), N = b.dim(b.rank() - 1);
    if (K != b.dim(b.rank() - 2)) throw std::runtime_error("dim mismatch"); // 其实广播里检查过了
    auto batchsize = a.size() / (M * K);
    int flag = 0;
    flag += a.isTransposed() ? 2 : 0;
    flag += b.isTransposed() ? 1 : 0; // 00 NN, 01 NT, 10 TN, 11 TT 
    for (int i = 0; i < batchsize; i++) {
        size_t aidx = 0, bidx = 0, r = i;
        for (int j = a.rank() - 3; j >= 0; --j) {
            int s = C.shape()[j];
            int t = r % s;
            r /= s;
            aidx += t * a.strides()[j];
            bidx += t * b.strides()[j];
        }
        switch (flag)
        {
        case 0: {
            launchMatmulNN(
                a.data() + aidx, 
                b.data() + bidx, 
                C.data() + i * M * N, 
                M, N, K, 64, 64, 16);
            break;
        }
        case 1: {
            launchMatmulNT(
                a.data() + aidx,
                b.data() + bidx,
                C.data() + i * M * N,
                M, N, K);
            break;
        }
        case 2: {
            if (K > 4 * M && K > 4 * N) {
                launchMatmulTNSplitK(
                    a.data() + aidx,
                    b.data() + bidx,
                    C.data() + i * M * N,
                    M, N, K, 32
                );
            }
            else {
                launchMatmulTN(
                    a.data() + aidx,
                    b.data() + bidx,
                    C.data() + i * M * N,
                    M, N, K
                );
            }
            break;
        }
        case 3: {
            std::cout << "\nwarning: unexcepted route\n" << std::endl;
            return a.contiguous().matmul(b);
            break;
        }
        default: {
            throw std::runtime_error("unknown flag code");
            break;
        }
        }
    }
    return C;
}

Tensor Tensor::relu(const Tensor& input) {
    auto in = input.contiguous();
    Tensor ret(in.shape(), in.rank());
    launchReLU1DForward(in.data(), ret.data(), input.size());
    return ret;
}

Tensor Tensor::relu_b(const Tensor& grad, const Tensor& cache)
{
    auto g = grad.contiguous();
    auto c = cache.contiguous();
    assert(g.isSameShape(c));
    Tensor ret(g.shape(), g.rank());
    launchReLUBackward1D(g.data(), c.data(), ret.data(), grad.size());
    return ret;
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
        launchSumCols(a.data(), ret.data(), dim(0), dim(1), 256);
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

Tensor Tensor::im2col(int N, int C, int H, int W, int ksize, int stride, int padding) const
{
    // ((N OH OW), (I K K))
    if (isMatrix()) {
        auto a = contiguous();
        int OH = (H + 2 * padding - ksize) / stride + 1;
        int OW = (W + 2 * padding - ksize) / stride + 1;
        Tensor ret(N * OH * OW, C * ksize * ksize);
        launchIm2col(a.data(), ret.data(), N, C, H, W, OH, OW, ksize, stride, padding);
        return ret;
    }
    throw std::runtime_error("TODO:");
}

Tensor Tensor::col2im(int N, int C, int H, int W, int ksize, int stride, int padding) const
{
    if (isMatrix()) {
        auto a = contiguous();
        int OH = (H + 2 * padding - ksize) / stride + 1;
        int OW = (W + 2 * padding - ksize) / stride + 1;
        // col2im 是"散射累加"，kernel 直接把结果加到 gb 上（见 col2imKernel 上方
        // 的注释 "gb must be zero matrix"）。cudaMallocAsync 不保证清零，所以
        // 这里必须显式分配成零矩阵，否则结果会叠上一层未初始化显存的内容。
        Tensor ret = Tensor::zero({ N, C * H * W });
        launchCol2im(a.data(), ret.data(), N, C, H, W, OH, OW, ksize, stride, padding);
        return ret;
    }
    throw std::runtime_error("TODO:");
}

Tensor Tensor::sliceRowsByIndex(const std::vector<size_t>& indexes) const
{
    if (isMatrix()) {
        const size_t n = indexes.size();
        const size_t M = dim(0);
        const size_t c = dim(1);
        for (size_t i = 0; i < n; ++i) {
            if (indexes[i] >= M)
                throw std::out_of_range("sliceRowsByIndex: index out of range");
        }
        Tensor ret((int)n, (int)c);
        if (n == 0) return ret;
        size_t* indexes_;
        cudaMallocAsync_throw(&indexes_, sizeof(size_t) * n);
        cudaMemcpyAsync(indexes_, indexes.data(), sizeof(size_t) * n, cudaMemcpyHostToDevice, getStream());
        launchSliceRowsByIndex(data(), ret.data(), M, c, n, indexes_);
        cudaFreeAsync_throw(indexes_);
        return ret;
    }
    throw std::runtime_error("TODO:");
}

Tensor Tensor::sliceRowsByIndex(size_t* indexes, size_t n) const
{
    if (isMatrix()) {
        const size_t M = dim(0);
        const size_t c = dim(1);
        Tensor ret((int)n, (int)c);
        if (n == 0) return ret;
        launchSliceRowsByIndex(data(), ret.data(), M, c, n, indexes);
        return ret;
    }
    throw std::runtime_error("TODO:");
}

Tensor Tensor::operator+(const Tensor& other) const
{
    return Tensor::add(*this, other);
}

Tensor Tensor::operator-(const Tensor& other) const
{
    return Tensor::sub(*this, other);
}

Tensor& Tensor::operator+=(const Tensor& other)
{
    Tensor::iadd(*this, other);
    return *this;
}

Tensor Tensor::operator*(const Tensor& other) const
{
    return Tensor::elementwiseMul(*this, other);
}

Tensor Tensor::operator*(float value) const
{
    // 效率差
    Tensor temp({ 1 });
    temp.fill(value);
    return (*this) * temp;
}

Tensor Tensor::elementwiseMul(const Tensor& other) const
{
    return elementwiseMul(*this, other);
}

Tensor Tensor::matmul(const Tensor& other) const
{
    return Tensor::matmul(*this, other);
}
