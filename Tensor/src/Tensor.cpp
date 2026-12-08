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
size_t Tensor::dim(int64_t idx) const
{
    idx = idx < 0 ? idx + rank() : idx;
    if (idx < 0 || idx >= rank()) throw std::runtime_error("index out of range when get dim");
    return shape()[idx];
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

Tensor Tensor::reduceTo(const View& targetView) const
{
    if (!targetView.isValid() || rank() < targetView.getRank() || targetView.getRank() == 0)
        throw std::runtime_error("cannot reduce to target view");
    if (targetView.isSameShape(view_)) return *this;

    Tensor ret(*this);
    const int r = targetView.getRank();

    while (ret.rank() > r) ret = ret.sum(0, false);

    for (int i = r - 1; i >= 0; --i) {
        if (ret.dim(i) == targetView.getDim(i)) continue;
        if (targetView.getDim(i) != 1)
            throw std::runtime_error("cannot reduce to target view");
        ret = ret.sum(i, true);
    }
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

Tensor Tensor::randn(const Array& shape, float scale, uint64_t seed)
{
    Tensor ret(shape);
    //launchFillNormal(ret.data(), ret.size(), 0.0f, scale);
    curandGenerator_t g;
    curandCreateGenerator(&g, CURAND_RNG_PSEUDO_DEFAULT);
    curandSetPseudoRandomGeneratorSeed(g, seed);
    curandSetStream(g, getStream());
    auto s = ret.size();
    if (s % 2 == 0)
        curandGenerateNormal(g, ret.data(), ret.size(), 0.0f, scale);
    else {
        float* temp;
        cudaMallocAsync_throw(&temp, sizeof(float) * (s + 1));
        curandGenerateNormal(g, temp, s + 1, 0.0f, scale);
        cudaMemcpyAsync(ret.data(), temp, sizeof(float) * s, cudaMemcpyDeviceToDevice, getStream());
        cudaFreeAsync_throw(temp);
    }
    curandDestroyGenerator(g);
    return ret;
}

void Tensor::fill(float value)
{
    detach();
    launchFillInplace(data(), size(), value);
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

Tensor Tensor::sum(int axis, bool keepdim, float scale) const
{
    if (axis < 0) axis += rank();
    if (axis < 0 || axis >= rank()) throw std::runtime_error("invalid axis index");
    auto shape = this->shape();
    shape[axis] = 1;
    Tensor ret = Tensor::zeroLike(shape);
    launchSumAxis(data(), ret.data(), axis, this->shape()[axis], ret.size(), getShapeArray(), getStrideArray(), rank(), scale);
    if (!keepdim) {
        shape.erase(shape.begin() + axis);
        ret = ret.view(shape);
    }
    return ret;
}

Tensor Tensor::mean(int axis, bool keepdim) const
{
    axis = axis < 0 ? axis + rank() : axis;
    return sum(axis, keepdim, 1.0f / shape()[axis]);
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
    if (rank() == 0) throw std::runtime_error("unexpected rank");
    Array temp(view_.getShape().size());
    std::copy(view_.getShape().begin(), view_.getShape().end(), temp.begin()); // const Array&
    const size_t c = size() / dim(0);
    const size_t M = dim(0);
    Tensor ret(n, c);
    if (n == 0) return ret;
    launchSliceRowsByIndex(data(), ret.data(), M, c, n, indexes);
    temp[0] = n;
    return ret.view({ temp });
}


Tensor Tensor::operator*(float value) const
{
    // 效率差
    Tensor temp({ 1 });
    temp.fill(value);
    return (*this) * temp;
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
    if (shape.size() == 0) return 0;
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

Tensor Tensor::add_ew(const Tensor& A, const Tensor& B)
{
    return __ew_2in__<EW_2IN_TYPE::ADD>(A, B);
}

Tensor Tensor::sub_ew(const Tensor& A, const Tensor& B)
{
    return __ew_2in__<EW_2IN_TYPE::SUB>(A, B);
}

Tensor Tensor::mul_ew(const Tensor& A, const Tensor& B)
{
    return __ew_2in__<EW_2IN_TYPE::MUL>(A, B);
}

Tensor Tensor::div_ew(const Tensor& A, const Tensor& B)
{
    return __ew_2in__<EW_2IN_TYPE::DIV>(A, B);
}

Tensor Tensor::relu(const Tensor& A)
{
    return __ew_1in__<EW_1IN_TYPE::RELU>(A);
}

Tensor Tensor::relu_b(const Tensor& dy, const Tensor& x)
{
    return __ew_2in__<EW_2IN_TYPE::RELUB>(dy, x);
}

Tensor Tensor::gelu(const Tensor& A)
{
    return __ew_1in__<EW_1IN_TYPE::GELU>(A);
}

Tensor Tensor::gelu_b(const Tensor& x, const Tensor& dy)
{
    return __ew_2in__<EW_2IN_TYPE::GELUB>(x, dy);
}

Tensor Tensor::sqrt(const Tensor& A)
{
    return __ew_1in__<EW_1IN_TYPE::SQRT>(A);
}

Tensor Tensor::drop(const Tensor& x, const Tensor& rand, float p)
{
    if (p == 0) return x;
    if (!x.isContiguous()) throw std::runtime_error("x must be contiguous in drop");
    if (p < 0 || p >= 1) throw std::runtime_error("unexpected p in function: drop");
    if (!x.isSameShape(rand)) throw std::runtime_error("dismatch for x and rand in function: drop");
    Tensor result = Tensor::noInitLike(x);
    launchDrop1D(x.data(), rand.data(), result.data(), x.size(), 1.0f / (1 - p), 1 - p);
    return result;
}

Tensor& Tensor::add_ew_inplace(Tensor& A, const Tensor& B)
{
    return __ew_2in_inplace__<EW_2IN_TYPE::ADD>(A, B);
}

Tensor& Tensor::sub_ew_inplace(Tensor& A, const Tensor& B)
{
    return __ew_2in_inplace__<EW_2IN_TYPE::SUB>(A, B);
}

Tensor& Tensor::mul_ew_inplace(Tensor& A, const Tensor& B)
{
    return __ew_2in_inplace__<EW_2IN_TYPE::MUL>(A, B);
}

Tensor& Tensor::div_ew_inplace(Tensor& A, const Tensor& B)
{
    return __ew_2in_inplace__<EW_2IN_TYPE::DIV>(A, B);
}

Tensor& Tensor::relu_ew_inplace(Tensor& A)
{
    return __ew_1in_inplace__<EW_1IN_TYPE::RELU>(A);
}

Tensor& Tensor::gelu_ew_inplace(Tensor& A)
{
    return __ew_1in_inplace__<EW_1IN_TYPE::GELU>(A);
}

Tensor& Tensor::relub_ew_inplace(Tensor& dy, const Tensor& x)
{
    return __ew_2in_inplace__<EW_2IN_TYPE::RELUB>(dy, x);
}

Tensor& Tensor::gelub_ew_inplace(Tensor& x, const Tensor& dy)
{
    return __ew_2in_inplace__<EW_2IN_TYPE::GELUB>(x, dy);
}

Tensor& Tensor::sqrt_inplace(Tensor& A)
{
    return __ew_1in_inplace__<EW_1IN_TYPE::SQRT>(A);
}

Tensor& Tensor::drop_inplace(Tensor& x, const Tensor& rand, float p)
{
    if (p == 0) return x;
    if (!x.isContiguous()) throw std::runtime_error("x must be contiguous in drop");
    x.detach();
    if (p < 0 || p >= 1) throw std::runtime_error("unexpected p in function: drop_inplace");
    if (!x.isSameShape(rand)) throw std::runtime_error("dismatch for x and rand in function: drop_inplace");
    launchDrop1DInplace(x.data(), rand.data(), x.size(), 1.0f / (1 - p), 1 - p);
    return x;
}

Tensor& Tensor::sqrt()
{
    return Tensor::sqrt_inplace(*this);
}

Tensor& Tensor::drop_inplace(const Tensor& rand, float p)
{
    return Tensor::drop_inplace(*this, rand, p);
}

Tensor Tensor::drop(const Tensor& rand, float p) const
{
    return drop(*this, rand, p);
}

Tensor Tensor::operator+(const Tensor& other) const
{
    return add_ew(*this, other);
}

Tensor Tensor::operator+(float value) const
{
    auto temp = Tensor(1);
    temp.fill(value);
    return temp + *this;
}

Tensor Tensor::operator-(const Tensor& other) const
{
    return sub_ew(*this, other);
}

Tensor Tensor::operator*(const Tensor& other) const
{
    return mul_ew(*this, other);
}

Tensor Tensor::operator/(const Tensor& other) const
{
    return div_ew(*this, other);
}

Tensor& Tensor::operator+=(const Tensor& other)
{
    return add_ew_inplace(*this, other);
}

Tensor& Tensor::operator-=(const Tensor& other)
{
    return sub_ew_inplace(*this, other);
}

Tensor& Tensor::operator*=(const Tensor& other)
{
    return mul_ew_inplace(*this, other);
}

Tensor& Tensor::operator/=(const Tensor& other)
{
    return div_ew_inplace(*this, other);
}
