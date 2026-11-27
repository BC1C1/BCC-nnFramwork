#pragma once

#include "cuda_utils.h"
#include "array"
#include "vector"
#include "algorithm"
#include "random"
#include "cuda_bridge.h"
#include "numeric"

namespace Basic {
	struct Controller {
		Controller(float* data_gpu, size_t length, int ref_cnt)
			: data_gpu(data_gpu), length(length), ref_cnt(ref_cnt) {
		}
		float* data_gpu;
		size_t length;
		int ref_cnt;
	};

	struct Storage {
		Storage(size_t length = 0) : controller(new Controller(nullptr, length, 1)) {
			if (length != 0) {
				cudaMallocAsync_throw(&controller->data_gpu, sizeof(float) * length);
			}
		}
		Storage(const Storage& other) : controller(other.controller) {
			ref();
		}
		Storage(Storage&& other) noexcept : controller(other.controller) {
			other.controller = nullptr;
		}
		Storage& operator=(const Storage& other) {
			if (&other == this)
				return *this;
			deref();
			controller = other.controller;
			ref();
			return *this;
		}
		Storage& operator=(Storage&& other) noexcept {
			if (&other == this)
				return *this;
			deref();
			controller = other.controller;
			other.controller = nullptr;
			return *this;
		}
		~Storage() {
			deref();
		}
		void ref() {
			if (!controller) return;
			controller->ref_cnt++;
		}
		void deref() {
			if (!controller) return;
			controller->ref_cnt--;
			if (controller->ref_cnt == 0) {
				cudaFreeAsync_throw(controller->data_gpu);
				controller->data_gpu = nullptr;
				delete controller;
				controller = nullptr;
			}
		}
		void detach() {
			if (!controller) return;
			if (controller->ref_cnt > 1) {
				float* data = nullptr;
				size_t l = controller->length;
				if (l != 0) {
					cudaMallocAsync_throw(&data, sizeof(float) * l);
					cudaMemcpyAsync(data, controller->data_gpu, l * sizeof(float), cudaMemcpyDeviceToDevice, getStream());
				}
				deref();
				controller = new Controller(data, l, 1);
			}
		}
		bool isShared() const {
			if (!controller) return false;
			return controller->ref_cnt > 1;
		}
		float* data_gpu() const {
			return controller->data_gpu;
		}
	private:
		Controller* controller;
	};

	struct View {
		using Array = std::array<int, 8>;
		static constexpr int MAX_RANK = 8;

		View() : rank(-1), offset(0) {
			shape.fill(0);
			stride.fill(0);
		}
		View(int rank, size_t offset, const Array& shape, const Array& stride)
			: rank(rank), offset(offset), shape(shape), stride(stride) {
		}
		View(const View&) = default;
		View(View&&) noexcept = default;
		View& operator=(const View&) = default;
		View& operator=(View&&) noexcept = default;

		size_t getSize() const {
			size_t r = 1;
			for (int i = 0; i < rank; ++i) r *= static_cast<size_t>(shape[i]);
			return r;
		}
		Array getShape() const { return shape; }
		size_t getDim(size_t idx) const {
			if (idx >= 8) throw std::runtime_error("index out of range");
			return static_cast<size_t>(shape[idx]);
		}
		Array getStrides() const { return stride; }
		size_t getOffset() const { return offset; }
		int getRank() const { return rank; }

		bool isValid() const { return rank >= 0; }

		bool isSameShape(const View& other) const {
			if (other.rank != rank) return false;
			for (int i = 0; i < rank; i++) {
				if (shape[i] != other.shape[i]) return false;
			}
			return true;
		}

		View reshape(const std::vector<int>& newShape) const {
			if (newShape.size() > MAX_RANK)
				throw std::runtime_error("bigger than max rank");
			Array s{}, stri{};
			size_t n = 1;
			for (int i = newShape.size(); i-- > 0; ) {
				stri[i] = n;
				s[i] = newShape[i];
				n *= newShape[i];
			}
			if (n != getSize()) throw std::runtime_error("invalid reshape");
			return View((int)newShape.size(), getOffset(), s, stri);
		}

		View permute(const std::vector<int>& indexes) const {
			if (indexes.size() != rank)
				throw std::runtime_error("invalid rank");
			Array s{}, stri{};
			std::array<bool, MAX_RANK> seen{};
			for (int i = 0; i < indexes.size(); i++) {
				int idx = indexes[i];
				if (idx < 0 || indexes[i] >= rank)
					throw std::runtime_error("index out of range when calling function permute");
				if (seen[idx] == true)
					throw std::runtime_error("permute: repeated dim");
				seen[idx] = true;
				s[i] = shape[idx];
				stri[i] = stride[idx];
			}
			return View(rank, offset, s, stri);
		}

		bool isLastTwoRowMajor() const {
			if (rank < 2) return false;
			int lp = shape[rank - 2], ls = stride[rank - 2];
			int rp = shape[rank - 1], rs = stride[rank - 1];
			if (rs == 1 && ls == rp) return true;
			return false;
		}

		bool isLastTwoColMajor() const {
			if (rank < 2) return false;
			int lp = shape[rank - 2], ls = stride[rank - 2];
			int rp = shape[rank - 1], rs = stride[rank - 1];
			if (ls == 1 && lp == rs) return true;
			return false;
		}

		View transpose() const {
			if (rank < 2) throw std::runtime_error("only tensor with rank >= 2 can be transposed");
			std::vector<int> temp(rank);
			std::iota(temp.begin(), temp.end(), 0);
			std::swap(temp[temp.size() - 1], temp[temp.size() - 2]);
			return permute(temp);
		}

		bool isTransposed() const {
			return isLastTwoColMajor();
		}

		// ignoreTail: 尾部这些维不参与广播，保留为占位（值 -1）
		static View broadcastShape(const View& A, const View& B, int ignoreTail = 0) {
			if (!A.isValid() || !B.isValid()) return View();
			if (ignoreTail < 0 || ignoreTail > A.rank || ignoreTail > B.rank) return View();

			const int r = std::max(A.rank, B.rank);
			if (r > MAX_RANK) return View();

			View out;
			out.rank = r;
			for (int k = 1; k <= r; ++k) {
				const int idx = r - k;
				if (k <= ignoreTail) {
					out.shape[idx] = -1;
					continue;
				}
				const int ai = (A.rank - k >= 0) ? A.shape[A.rank - k] : 1;
				const int bi = (B.rank - k >= 0) ? B.shape[B.rank - k] : 1;
				if (ai != bi && ai != 1 && bi != 1) return View();
				out.shape[idx] = std::max(ai, bi);
			}
			return out;
		}


		static std::tuple<View, View, View> broadcastMatmulShape(const View& A, const View& B) {
			if (A.rank < 2 || B.rank < 2) throw std::runtime_error("only rank >= 2 can use matmul");
			const int M = A.shape[A.rank - 2];
			const int K = A.shape[A.rank - 1];
			const int N = B.shape[B.rank - 1];
			if (B.shape[B.rank - 2] != K) throw std::runtime_error("matmul dim mismatch");

			auto batchTargetView = broadcastShape(A, B, 2);
			if (!batchTargetView.isValid()) throw std::runtime_error("cannot broadcast");
			auto newRank = batchTargetView.rank;
			View Aret(batchTargetView), Bret(batchTargetView);
			batchTargetView.shape[newRank - 2] = M;
			batchTargetView.shape[newRank - 1] = N;
			return { Aret, Bret, batchTargetView };
		}

		View broadcastShape(const View& other, int ignoreTail = 0) const {
			return broadcastShape(*this, other, ignoreTail);
		}

		// 广播到target
		View broadcastTo(const View& target, int ignoreTail = 0) const {
			if (!isValid() || !target.isValid()) return View();
			if (rank > target.rank) return View();
			if (ignoreTail < 0 || ignoreTail > target.rank || ignoreTail > rank) return View(); // 最后一个其实可以不要

			View ret;
			ret.rank = target.rank;
			ret.offset = offset;
			ret.shape = target.shape;
			ret.stride.fill(0);

			for (int i = 0; i < ignoreTail; i++) {
				int idx1 = rank - 1 - i;
				int idx2 = target.rank - 1 - i;
				ret.shape[idx2] = shape[idx1];
				ret.stride[idx2] = stride[idx1];
			}
			int j = target.rank - 1 - ignoreTail;
			for (int i = rank - 1 - ignoreTail; i >= 0; --i, --j) {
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

		bool isContiguous() const {
			if (rank <= 0) return true;
			int expected = 1;
			for (int i = rank - 1; i >= 0; --i) {
				if (shape[i] == 1) continue;
				if (stride[i] != expected) return false;
				expected *= shape[i];
			}
			return true;
		}

		Array shape;
		Array stride;
		size_t offset;
		int rank;
	};
}

class Tensor {
private:
	using Storage = Basic::Storage;
	using View = Basic::View;
	using Array = View::Array;
public:
public:
	Tensor() {

	}
	// 1. 接受 initializer_list
	Tensor(std::initializer_list<int> list) {
		initFromIter(list.begin(), list.end());
	}

	// 2. 接受 Array，必须额外传一个有效维度 r
	Tensor(const Array& shape, int r) {
		initFromIter(shape.begin(), shape.begin() + r);
	}
	Tensor(int N, int C, int H, int W) : Tensor({ N, C, H, W }) {
	}
	Tensor(int row, int col) : Tensor({ row, col }) {
	}
	Tensor(int numel) : Tensor({ numel }) {
	}

	Tensor(const Tensor& other) : storage(other.storage), view_(other.view_) {
	}
	Tensor(Tensor&& other) noexcept : storage(std::move(other.storage)), view_(other.view_) {
	}

	Tensor& operator=(const Tensor& other) {
		if (&other == this) return *this;
		storage = other.storage;
		view_ = other.view_;
		return *this;
	}
	Tensor& operator=(Tensor&& other) noexcept {
		if (&other == this) return *this;
		storage = std::move(other.storage);
		view_ = other.view_;
		return *this;
	}
	Tensor clone() const {
		size_t l = size();
		Tensor ret(shape(), rank());
		if (isContiguous()) {
			cudaMemcpyAsync(ret.data(), data(), sizeof(float) * l, cudaMemcpyDeviceToDevice, getStream());
		}
		else {
			launchGather(data(), ret.data(), offset(), rank(), shape(), strides(), l);
		}
		return ret;
	}

	Tensor broadcastTo(const View& target, int ignoreTail = 0) const;
	size_t size() const { return view_.getSize(); }
	View getView() const { return view_; }
	Array shape() const { return view_.getShape(); }
	size_t dim(size_t idx) const { return shape()[idx]; /*其实要检查*/ }
	Array strides() const { return view_.getStrides(); }
	size_t offset() const { return view_.getOffset(); }
	int rank() const { return view_.rank; }
	bool isSameShape(const Tensor& other) const { return view_.isSameShape(other.view_); }
	Tensor permute(const std::vector<int>& indexes) const {
		auto newView = view_.permute(indexes);
		Tensor ret(*this);
		ret.view_ = newView;
		return ret;
	}
	Tensor view(const std::vector<int>& newShape) const {
		if (!isContiguous()) throw std::runtime_error("discontiguous tensor cannot get view");
		Tensor ret(*this);
		ret.view_ = view_.reshape(newShape);
		return ret;
	}
	Tensor reshape(const std::vector<int>& newShape) const { 
		if (isContiguous()) {
			Tensor ret(*this);
			ret.view_ = view_.reshape(newShape);
			return ret;
		}
		return contiguous().reshape(newShape);
	}

	bool isContiguous() const {
		return view_.isContiguous();
	}

	Tensor contiguous() const {
		if (isContiguous()) {
			if (offset() == 0) {
				return *this;
			}
			size_t l = size();
			Tensor ret(shape(), rank());
			cudaMemcpyAsync(ret.data(), data(), sizeof(float) * l, cudaMemcpyDeviceToDevice, getStream());
			return ret;
		}
		size_t l = size();
		Tensor ret(shape(), rank());
		launchGather(data(), ret.data(), offset(), rank(), shape(), strides(), l);
		return ret;
	}
	Tensor transpose() const;
	int rows() const;
	int cols() const;
	bool isTransposed() const;
	static Tensor noInitLike(const View& other);
	static Tensor noInitLike(const Tensor& other);
	static Tensor zero(std::initializer_list<int> shape);
	static Tensor zero(int r, int c) { return zero({ r, c }); }
	static Tensor randn(std::initializer_list<int> shape, float scale = 1.0f);
	void fill(float value);                                  // 原地

	static Tensor add(const Tensor& A, const Tensor& B);
	static Tensor sub(const Tensor& A, const Tensor& B);
	static Tensor scaleMul(const Tensor& A, float value);
	static void iadd(Tensor& A, const Tensor& B);
	static Tensor elementwiseMul(const Tensor& A, const Tensor& B);
	static Tensor matmul(const Tensor& A, const Tensor& B);
	static Tensor relu(const Tensor& input);
	static Tensor relu_b(const Tensor& grad, const Tensor& cache);
	Tensor sumRows() const;   // {M,N} -> {M,1}
	Tensor sumCols() const;   // {M,N} -> {1,N}
	double sum() const;       // 全元素和
	Tensor im2col(int N, int C, int H, int W, int ksize, int stride = 1, int padding = 0) const;
	Tensor col2im(int N, int C, int H, int W, int ksize, int stride = 1, int padding = 0) const;
	Tensor sliceRowsByIndex(const std::vector<size_t>& indexes) const;
	Tensor sliceRowsByIndex(size_t* indexes, size_t n) const;

	Tensor operator+(const Tensor& other) const;
	Tensor operator-(const Tensor& other) const;
	Tensor& operator+=(const Tensor& other);
	Tensor operator*(const Tensor& other) const;
	Tensor operator*(float value) const;
	Tensor elementwiseMul(const Tensor& other) const;
	Tensor matmul(const Tensor& other) const;
	float* data() const {
		return data_gpu() + offset();
	}
	float* data_gpu() const {
		return storage.data_gpu();
	}
	void detach() {
		if (storage.isShared()) {
			*this = clone();
		}
	}
	bool isMatrix() const {
		return rank() == 2;
	}
	template <typename It>
	void initFromIter(It begin, It end) {
		int r = std::distance(begin, end);
		if (r > 8 || r < 0)
			throw std::runtime_error("invalid rank (max 8)");
		Array shape{};
		Array stride{};
		size_t l = 1;
		int i = 0;
		for (auto it = begin; it != end; ++it) {
			shape[i] = *it;
			l *= *it;
			i++;
		}

		if (r > 0) {
			stride[r - 1] = 1;
			for (int j = r - 2; j >= 0; --j) {
				stride[j] = stride[j + 1] * shape[j + 1];
			}
		}

		view_ = View(r, 0, shape, stride);
		storage = Storage(l);
	}
	;
private:
	Storage storage;
	View view_;
};