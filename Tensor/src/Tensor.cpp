#include "Tensor.h"

Tensor Tensor::clone() const {
    size_t l = size();
    Tensor ret(shape());
    if (isContiguous()) {
        cudaMemcpyAsync(ret.data(), data(), sizeof(float) * l, cudaMemcpyDeviceToDevice, getStream());
    }
    else {
        launchGather(data(), ret.data(), offset(), rank(), getShapeArray(), getStrideArray(), l);
    }
    return ret;
}

Tensor Tensor::broadcastTo(const View& target, int ignoreTail) const
{
    Tensor ret(*this);
    ret.view_ = view_.broadcastTo(target, ignoreTail);
    return ret;
}

Tensor Tensor::permute(const Array& indexes) const {
    auto newView = view_.permute(indexes);
    Tensor ret(*this);
    ret.view_ = newView;
    return ret;
}

Tensor Tensor::view(const Array& newShape) const {
    if (!isContiguous()) throw std::runtime_error("discontiguous tensor cannot get view");
    Tensor ret(*this);
    ret.view_ = view_.reshape(newShape);
    return ret;
}

Tensor Tensor::reshape(const Array& newShape) const {
    if (isContiguous()) {
        Tensor ret(*this);
        ret.view_ = view_.reshape(newShape);
        return ret;
    }
    return contiguous().reshape(newShape);
}

bool Tensor::isContiguous() const {
    return view_.isContiguous();
}

Tensor Tensor::contiguous() const {
    if (isContiguous()) {
        if (offset() == 0) {
            return *this;
        }
        size_t l = size();
        Tensor ret(shape());
        cudaMemcpyAsync(ret.data(), data(), sizeof(float) * l, cudaMemcpyDeviceToDevice, getStream());
        return ret;
    }
    size_t l = size();
    Tensor ret(shape());
    launchGather(data(), ret.data(), offset(), rank(), getShapeArray(), getStrideArray(), l);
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
    return Tensor(other.getShape());
}

Tensor Tensor::noInitLike(const Tensor& other)
{
    return noInitLike(other.getView());
}

Tensor Tensor::zeroLike(const View& other)
{
    Tensor ret(other.shape);
    launchFillInplace(ret.data(), ret.size(), 0.0f);
    return ret;
}

Tensor Tensor::zeroLike(const Array& shape)
{
    Tensor ret(shape);
    launchFillInplace(ret.data(), ret.size(), 0.0f);
    return ret;
}

Tensor Tensor::zeroLike(const Tensor& other)
{
    return zeroLike(other.view_);
}

Tensor Tensor::zero(const Array& shape)
{
    Tensor ret(shape);
    launchFillInplace(ret.data(), ret.size(), 0.0f);
    return ret;
}

Tensor Tensor::randn(const Array& shape, float scale)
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
        Tensor C(A.shape());
        launchAdd(A.data(), B.data(), C.data(), A.size());
        return C;
    }
    View targetView = A.view_.broadcastShape(B.view_);
    if (!targetView.isValid())
        throw std::runtime_error("cannot broadcast");
    auto a = A.broadcastTo(targetView);
    auto b = B.broadcastTo(targetView);
    Tensor C(targetView.getShape());
    if (a.isMatrix() && b.isMatrix()) {
        launchAdd2dBroadcast(a.data(), b.data(), C.data(),
            C.dim(0), C.dim(1), a.strides()[0], a.strides()[1], b.strides()[0], b.strides()[1]);
        return C;
    }
    launchAddBroadcast(a.data(), b.data(), C.data(), a.rank(), 
        C.getStrideArray(), a.getStrideArray(), b.getStrideArray(), C.size());
    return C;
}

Tensor Tensor::sub(const Tensor& A, const Tensor& B)
{
    // 如果形状相同且连续，走最简单的模式
    if (A.isSameShape(B) && A.isContiguous() && B.isContiguous()) {
        Tensor C(A.shape());
        launchSub(A.data(), B.data(), C.data(), A.size());
        return C;
    }
    View targetView = A.view_.broadcastShape(B.view_);
    if (!targetView.isValid())
        throw std::runtime_error("cannot broadcast");
    auto a = A.broadcastTo(targetView);
    auto b = B.broadcastTo(targetView);
    Tensor C(targetView.getShape());
    if (a.isMatrix() && b.isMatrix()) {
        launchSub2dBroadcast(a.data(), b.data(), C.data(),
            C.dim(0), C.dim(1), a.strides()[0], a.strides()[1], b.strides()[0], b.strides()[1]);
        return C;
    }
    launchSubBroadcast(a.data(), b.data(), C.data(), a.rank(), 
        C.getStrideArray(), a.getStrideArray(), b.getStrideArray(), C.size());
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
        Tensor C(A.shape());
        launchElementwiseMul(A.data(), B.data(), C.data(), A.size());
        return C;
    }
    View targetView = A.view_.broadcastShape(B.view_);
    if (!targetView.isValid())
        throw std::runtime_error("cannot broadcast");
    auto a = A.broadcastTo(targetView);
    auto b = B.broadcastTo(targetView);
    Tensor C(targetView.getShape());
    if (a.isMatrix() && b.isMatrix()) {
        launchElementwiseMul2DWithBroadcast(a.data(), b.data(), C.data(),
            C.dim(0), C.dim(1), a.strides()[0], a.strides()[1], b.strides()[0], b.strides()[1]);
        return C;
    }
    launchElementwiseMulBroadcast(a.data(), b.data(), C.data(), a.rank(),
        C.getStrideArray(), a.getStrideArray(), b.getStrideArray(), C.size());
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
    Tensor ret(in.shape());
    launchReLU1DForward(in.data(), ret.data(), input.size());
    return ret;
}

Tensor Tensor::relu_b(const Tensor& grad, const Tensor& cache)
{
    auto g = grad.contiguous();
    auto c = cache.contiguous();
    assert(g.isSameShape(c));
    Tensor ret(g.shape());
    launchReLUBackward1D(g.data(), c.data(), ret.data(), grad.size());
    return ret;
}

Tensor Tensor::sumRows(float scale) const
{
    if (isMatrix()) {
        auto a = contiguous();
        Tensor ret(dim(0), 1);
        if (dim(1) >= 64 && dim(1) <= 4096) launchSumRowsWrap(a.data(), ret.data(), dim(0), dim(1), scale);
        else launchSumRows(a.data(), ret.data(), dim(0), dim(1), scale);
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

Tensor Tensor::sum(int axis, bool keepdim) const
{
    if (axis < 0) axis += rank();
    if (axis < 0 || axis >= rank()) throw std::runtime_error("invalid axis index");
    auto shape = this->shape();
    shape[axis] = 1;
    Tensor ret = Tensor::zeroLike(shape);
    // launchSumForAxis(data(), ret.data(), /*std::array<int, 8> shape = */ shape(), rank()); // 我觉得应该要求连续
    // kernel 默认keepdim，这里根据keep选择消除与否
    /// return ret.view(原来的形状，只是dim(axis)被吸收掉);


}

Tensor Tensor::im2col(size_t N, size_t C, size_t H, size_t W, size_t ksize, size_t stride, size_t padding) const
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

Tensor Tensor::col2im(size_t N, size_t C, size_t H, size_t W, size_t ksize, size_t stride, size_t padding) const
{
    if (isMatrix()) {
        auto a = contiguous();
        size_t OH = (H + 2 * padding - ksize) / stride + 1;
        size_t OW = (W + 2 * padding - ksize) / stride + 1;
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

Basic::View::View() : offset(0), valid_(false) {}

Basic::View::View(int rank) : offset(0), valid_(true)
{
    shape.resize(rank, 0);
    stride.resize(rank, 0);
}

Basic::View::View(size_t offset, const Array& shape, const Array& stride)
    : offset(offset), shape(shape), stride(stride), valid_(true) {
}

size_t Basic::View::getSize() const {
    size_t r = 1;
    for (int i = 0; i < shape.size(); ++i) r *= shape[i];
    return r;
}

std::array<size_t, MAX_RANK> Basic::View::getShapeArray() const {
    std::array<size_t, MAX_RANK> ret;
    ret.fill(0);
    for (int i = 0; i < shape.size(); i++)
        ret[i] = shape[i];
    return ret;
}

size_t Basic::View::getDim(size_t idx) const {
    if (idx >= MAX_RANK) throw std::runtime_error("index out of range");
    return shape[idx];
}

std::array<size_t, MAX_RANK> Basic::View::getStrideArray() const {
    std::array<size_t, MAX_RANK> ret;
    ret.fill(0);
    for (int i = 0; i < stride.size(); i++)
        ret[i] = stride[i];
    return ret;
}

bool Basic::View::isSameShape(const View& other) const {
    if (other.getRank() != getRank()) return false;
    for (int i = 0; i < getRank(); i++) {
        if (shape[i] != other.shape[i]) return false;
    }
    return true;
}

Basic::View Basic::View::reshape(const Array& newShape) const {
    if (newShape.size() > MAX_RANK)
        throw std::runtime_error("bigger than max rank");
    auto rank = newShape.size();
    Array s(rank), stri(rank);
    size_t n = 1;
    for (int i = newShape.size(); i-- > 0; ) {
        stri[i] = n;
        s[i] = newShape[i];
        n *= newShape[i];
    }
    if (n != getSize()) throw std::runtime_error("invalid reshape");
    return View(getOffset(), s, stri);
}

Basic::View Basic::View::permute(const Array& indexes) const {
    if (indexes.size() != getRank())
        throw std::runtime_error("invalid rank");
    auto rank = indexes.size();
    Array s(rank), stri(rank);
    std::array<bool, MAX_RANK> seen{};
    for (int i = 0; i < indexes.size(); i++) {
        int idx = indexes[i];
        if (idx < 0 || indexes[i] >= getRank())
            throw std::runtime_error("index out of range when calling function permute");
        if (seen[idx] == true)
            throw std::runtime_error("permute: repeated dim");
        seen[idx] = true;
        s[i] = shape[idx];
        stri[i] = stride[idx];
    }
    return View(offset, s, stri);
}

bool Basic::View::isLastTwoRowMajor() const {
    auto rank = getRank();
    if (rank < 2) return false;
    int lp = shape[rank - 2], ls = stride[rank - 2];
    int rp = shape[rank - 1], rs = stride[rank - 1];
    if (rs == 1 && ls == rp) return true;
    return false;
}

bool Basic::View::isLastTwoColMajor() const {
    auto rank = getRank();
    if (rank < 2) return false;
    int lp = shape[rank - 2], ls = stride[rank - 2];
    int rp = shape[rank - 1], rs = stride[rank - 1];
    if (ls == 1 && lp == rs) return true;
    return false;
}

Basic::View Basic::View::transpose() const {
    auto rank = getRank();
    if (rank < 2) throw std::runtime_error("only tensor with rank >= 2 can be transposed");
    Array temp(rank);
    std::iota(temp.begin(), temp.end(), 0);
    std::swap(temp[temp.size() - 1], temp[temp.size() - 2]);
    return permute(temp);
}

bool Basic::View::isTransposed() const {
    return isLastTwoColMajor();
}

// ignoreTail: 尾部这些维不参与广播，保留为占位（值 0）

Basic::View Basic::View::broadcastShape(const View& A, const View& B, int ignoreTail) {
    if (!A.isValid() || !B.isValid()) return View();
    if (ignoreTail < 0 || ignoreTail > A.getRank() || ignoreTail > B.getRank()) return View();

    const int r = std::max(A.getRank(), B.getRank());
    if (r > MAX_RANK) return View();

    View out(r);
    for (int k = 1; k <= r; ++k) {
        const int idx = r - k;
        if (k <= ignoreTail) {
            out.shape[idx] = 0;
            continue;
        }
        const int ai = (A.getRank() - k >= 0) ? A.shape[A.getRank() - k] : 1;
        const int bi = (B.getRank() - k >= 0) ? B.shape[B.getRank() - k] : 1;
        if (ai != bi && ai != 1 && bi != 1) return View();
        out.shape[idx] = std::max(ai, bi);
    }
    return out;
}

std::tuple<Basic::View, Basic::View, Basic::View> Basic::View::broadcastMatmulShape(const View& A, const View& B) {
    if (A.getRank() < 2 || B.getRank() < 2) throw std::runtime_error("only rank >= 2 can use matmul");
    const int M = A.shape[A.getRank() - 2];
    const int K = A.shape[A.getRank() - 1];
    const int N = B.shape[B.getRank() - 1];
    if (B.shape[B.getRank() - 2] != K) throw std::runtime_error("matmul dim mismatch");

    auto batchTargetView = broadcastShape(A, B, 2);
    if (!batchTargetView.isValid()) throw std::runtime_error("cannot broadcast");
    auto newRank = batchTargetView.getRank();
    View Aret(batchTargetView), Bret(batchTargetView);
    batchTargetView.shape[newRank - 2] = M;
    batchTargetView.shape[newRank - 1] = N;
    return { Aret, Bret, batchTargetView };
}

Basic::View Basic::View::broadcastShape(const View& other, int ignoreTail) const {
    return broadcastShape(*this, other, ignoreTail);
}

// 广播到target

Basic::View Basic::View::broadcastTo(const View& target, int ignoreTail) const {
    if (!isValid() || !target.isValid()) return View();
    if (getRank() > target.getRank()) return View();
    if (ignoreTail < 0 || ignoreTail > target.getRank() || ignoreTail > getRank()) return View(); // 最后一个其实可以不要

    View ret(target.getRank());
    ret.offset = offset;
    std::copy(target.shape.begin(), target.shape.end(), ret.shape.begin());
    ret.stride.reserve(target.getRank());

    for (int i = 0; i < ignoreTail; i++) {
        int idx1 = getRank() - 1 - i;
        int idx2 = target.getRank() - 1 - i;
        ret.shape[idx2] = shape[idx1];
        ret.stride[idx2] = stride[idx1];
    }
    int j = target.getRank() - 1 - ignoreTail;
    for (int i = getRank() - 1 - ignoreTail; i >= 0; --i, --j) {
        if (shape[i] == target.shape[j]) {
            ret.stride[j] = stride[i];
        }
        else if (shape[i] == 1) {
            ret.stride[j] = 0;
        }
        else {
            return View();
        }
    }
    return ret;
}

bool Basic::View::isContiguous() const {
    if (getRank() <= 0) return true;
    int expected = 1;
    for (int i = getRank() - 1; i >= 0; --i) {
        if (shape[i] == 1) continue;
        if (stride[i] != expected) return false;
        expected *= shape[i];
    }
    return true;
}
