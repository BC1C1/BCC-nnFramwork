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
		using Array = std::vector<size_t>;
		View();
		View(int rank);
		View(size_t offset, const Array& shape, const Array& stride);
		View(const View&) = default;
		View(View&&) noexcept = default;
		View& operator=(const View&) = default;
		View& operator=(View&&) noexcept = default;

		size_t getSize() const;
		const Array& getShape() const { return shape; }
		std::array<size_t, MAX_RANK> getShapeArray() const;
		size_t getDim(size_t idx) const;
		const Array& getStrides() const { return stride; }
		std::array<size_t, MAX_RANK> getStrideArray() const;
		size_t getOffset() const { return offset; }
		int getRank() const { return shape.size(); }
		bool isValid() const { return valid_; }
		bool isSameShape(const View& other) const;
		View reshape(const Array& newShape) const;
		View permute(const Array& indexes) const;
		bool isLastTwoRowMajor() const;
		bool isLastTwoColMajor() const;
		View transpose() const;
		bool isTransposed() const;
		// ignoreTail: 尾部这些维不参与广播，保留为占位（值 0）
		static View broadcastShape(const View& A, const View& B, int ignoreTail = 0);
		static std::tuple<View, View, View> broadcastMatmulShape(const View& A, const View& B);
		View broadcastShape(const View& other, int ignoreTail = 0) const;
		// 广播到target
		View broadcastTo(const View& target, int ignoreTail = 0) const;
		bool isContiguous() const;

		Array shape;
		Array stride;
		size_t offset;
		bool valid_;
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
	Tensor(std::initializer_list<size_t> list) {
		initFromIter(list.begin(), list.end());
	}
	Tensor(const Array& shape) {
		initFromIter(shape.begin(), shape.end());
	}
	Tensor(size_t N, size_t C, size_t H, size_t W) : Tensor({ N, C, H, W }) {
	}
	Tensor(size_t row, size_t col) : Tensor({ row, col }) {
	}
	Tensor(size_t numel) : Tensor({ numel }) {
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
	Tensor clone() const;

	Tensor broadcastTo(const View& target, int ignoreTail = 0) const;
	size_t size() const { return view_.getSize(); }
	View getView() const { return view_; }
	const Array& shape() const { return view_.getShape(); }
	std::array<size_t, MAX_RANK> getShapeArray() const { return view_.getShapeArray(); }
	size_t dim(int64_t idx) const;
	const Array& strides() const { return view_.getStrides(); }
	std::array<size_t, MAX_RANK> getStrideArray() const { return view_.getStrideArray(); }
	size_t offset() const { return view_.getOffset(); }
	int rank() const { return view_.getRank(); }
	bool isSameShape(const Tensor& other) const { return view_.isSameShape(other.view_); }
	Tensor permute(const Array& indexes) const;
	Tensor view(const Array& newShape) const;
	Tensor reshape(const Array& newShape) const;
	bool isContiguous() const;
	Tensor contiguous() const;
	Tensor transpose() const;
	Tensor reduceTo(const View& targetView) const;
	int rows() const;
	int cols() const;
	bool isTransposed() const;
	static Tensor noInitLike(const View& other);
	static Tensor noInitLike(const Tensor& other);
	static Tensor zeroLike(const View& other);
	static Tensor zeroLike(const Array& shape);
	static Tensor zeroLike(const Tensor& other);
	static Tensor zero(const Array& shape);
	static Tensor zero(size_t r, size_t c) { return zero({ r, c }); }
	static Tensor randn(const Array& shape, float scale = 1.0f, uint64_t seed = 42);
	void fill(float value);                                  // 原地

	static Tensor scaleMul(const Tensor& A, float value);

	static Tensor matmul(const Tensor& A, const Tensor& B);
	Tensor sumRows(float scale = 1.0f) const;   // {M,N} -> {M,1}
	Tensor sumCols() const;   // {M,N} -> {1,N}
	double sum() const;       // 全元素和
	Tensor sum(int axis, bool keepdim = false, float scale = 1.0f) const;
	Tensor mean(int axis, bool keepdim = false) const;
	Tensor im2col(size_t N, size_t C, size_t H, size_t W, size_t ksize, size_t stride, size_t padding = 0) const;
	Tensor col2im(size_t N, size_t C, size_t H, size_t W, size_t ksize, size_t stride, size_t padding = 0) const;
	Tensor sliceRowsByIndex(const std::vector<size_t>& indexes) const;
	Tensor sliceRowsByIndex(size_t* indexes, size_t n) const;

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
		Array shape; shape.resize(r, 0);
		Array stride; stride.resize(r, 0);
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

		view_ = View(0, shape, stride);
		storage = Storage(l);
	}
private:
	// element wise
	enum class EW_2IN_TYPE { ADD, SUB, MUL, DIV, RELUB, GELUB };
	template <EW_2IN_TYPE type>
	static Tensor __ew_2in__(const Tensor& A, const Tensor& B) {
		if (A.isSameShape(B) && A.isContiguous() && B.isContiguous()) {
			Tensor C(A.shape());
			if		constexpr (type == EW_2IN_TYPE::ADD)	launchAdd1D(A.data(), B.data(), C.data(), A.size());
			else if constexpr (type == EW_2IN_TYPE::SUB)	launchSub1D(A.data(), B.data(), C.data(), A.size());
			else if constexpr (type == EW_2IN_TYPE::MUL)	launchMul1D(A.data(), B.data(), C.data(), A.size());
			else if constexpr (type == EW_2IN_TYPE::DIV)	launchDiv1D(A.data(), B.data(), C.data(), A.size());
			else if constexpr (type == EW_2IN_TYPE::RELUB)	launchReluBackward1D(A.data(), B.data(), C.data(), A.size());
			else if constexpr (type == EW_2IN_TYPE::GELUB)	launchGeluBackward1D(A.data(), B.data(), C.data(), A.size());
			else static_assert(type == EW_2IN_TYPE::ADD, "unhandled EW_2IN_TYPE");
			return C;
		}
		View targetView = A.view_.broadcastShape(B.view_);
		if (!targetView.isValid())
			throw std::runtime_error("cannot broadcast");
		auto a = A.broadcastTo(targetView);
		auto b = B.broadcastTo(targetView);
		Tensor C(targetView.getShape());
		if (a.isMatrix() && b.isMatrix()) {
			if		constexpr (type == EW_2IN_TYPE::ADD)	launchAdd2D(a.data(), b.data(), C.data(),
				C.dim(0), C.dim(1), a.strides()[0], a.strides()[1], b.strides()[0], b.strides()[1]);
			else if constexpr (type == EW_2IN_TYPE::SUB)	launchSub2D(a.data(), b.data(), C.data(),
				C.dim(0), C.dim(1), a.strides()[0], a.strides()[1], b.strides()[0], b.strides()[1]);
			else if constexpr (type == EW_2IN_TYPE::MUL)	launchMul2D(a.data(), b.data(), C.data(),
				C.dim(0), C.dim(1), a.strides()[0], a.strides()[1], b.strides()[0], b.strides()[1]);
			else if constexpr (type == EW_2IN_TYPE::DIV)	launchDiv2D(a.data(), b.data(), C.data(),
				C.dim(0), C.dim(1), a.strides()[0], a.strides()[1], b.strides()[0], b.strides()[1]);
			else if constexpr (type == EW_2IN_TYPE::RELUB) throw std::runtime_error("no such kernel");
			else if constexpr (type == EW_2IN_TYPE::GELUB) throw std::runtime_error("no such kernel");
			else static_assert(type == EW_2IN_TYPE::ADD, "unhandled EW_2IN_TYPE");
			return C;
		}
		if		constexpr (type == EW_2IN_TYPE::ADD)	launchAddmD(a.data(), b.data(), C.data(), a.rank(),
			a.getStrideArray(), b.getStrideArray(), C.getStrideArray(), C.size());
		else if constexpr (type == EW_2IN_TYPE::SUB)	launchSubmD(a.data(), b.data(), C.data(), a.rank(),
			a.getStrideArray(), b.getStrideArray(), C.getStrideArray(), C.size());
		else if constexpr (type == EW_2IN_TYPE::MUL)	launchMulmD(a.data(), b.data(), C.data(), a.rank(),
			a.getStrideArray(), b.getStrideArray(), C.getStrideArray(), C.size());
		else if constexpr (type == EW_2IN_TYPE::DIV)	launchDivmD(a.data(), b.data(), C.data(), a.rank(),
			a.getStrideArray(), b.getStrideArray(), C.getStrideArray(), C.size());
		else if constexpr (type == EW_2IN_TYPE::RELUB)	launchReluBackwardmD(a.data(), b.data(), C.data(), a.rank(),
			a.getStrideArray(), b.getStrideArray(), C.getStrideArray(), C.size());
		else if constexpr (type == EW_2IN_TYPE::GELUB)	throw std::runtime_error("no such kernel");
		else static_assert(type == EW_2IN_TYPE::ADD, "unhandled EW_2IN_TYPE");
		return C;
	}
	template <typename EW_2IN_TYPE type>
	static Tensor& __ew_2in_inplace__(Tensor& A, const Tensor& B) {
		A.detach();
		if (A.isSameShape(B) && A.isContiguous() && B.isContiguous()) {
			if		constexpr (type == EW_2IN_TYPE::ADD)	launchAdd1DInplace(A.data(), B.data(), A.size());
			else if constexpr (type == EW_2IN_TYPE::SUB)	launchSub1DInplace(A.data(), B.data(), A.size());
			else if constexpr (type == EW_2IN_TYPE::MUL)	launchMul1DInplace(A.data(), B.data(), A.size());
			else if constexpr (type == EW_2IN_TYPE::DIV)	launchDiv1DInplace(A.data(), B.data(), A.size());
			else if constexpr (type == EW_2IN_TYPE::RELUB)	launchReluBackward1DInplace(A.data(), B.data(), A.size());
			else if constexpr (type == EW_2IN_TYPE::GELUB)	launchGeluBackward1DInpalce(A.data(), B.data(), A.size());
			else static_assert(type == EW_2IN_TYPE::ADD, "unhandled EW_2IN_TYPE");
			return A;
		}
		View targetView = A.view_.broadcastShape(B.view_);
		if (!targetView.isValid() || !targetView.isSameShape(A.view_))
			throw std::runtime_error("cannot broadcast");
		auto b = B.broadcastTo(targetView);
		if (A.isMatrix() && b.isMatrix()) {
			if		constexpr (type == EW_2IN_TYPE::ADD)	launchAdd2DInplace(A.data(), b.data(),
				A.dim(0), A.dim(1), A.strides()[0], A.strides()[1], b.strides()[0], b.strides()[1]);
			else if constexpr (type == EW_2IN_TYPE::SUB)	launchSub2DInplace(A.data(), b.data(),
				A.dim(0), A.dim(1), A.strides()[0], A.strides()[1], b.strides()[0], b.strides()[1]);
			else if constexpr (type == EW_2IN_TYPE::MUL)	launchMul2DInplace(A.data(), b.data(),
				A.dim(0), A.dim(1), A.strides()[0], A.strides()[1], b.strides()[0], b.strides()[1]);
			else if constexpr (type == EW_2IN_TYPE::DIV)	launchDiv2DInplace(A.data(), b.data(),
				A.dim(0), A.dim(1), A.strides()[0], A.strides()[1], b.strides()[0], b.strides()[1]);
			else if constexpr (type == EW_2IN_TYPE::RELUB) throw std::runtime_error("no such kernel");
			else if constexpr (type == EW_2IN_TYPE::GELUB) throw std::runtime_error("no such kernel");
			else static_assert(type == EW_2IN_TYPE::ADD, "unhandled EW_2IN_TYPE");
			return A;
		}
		if		constexpr (type == EW_2IN_TYPE::ADD)	launchAddmDInplace(A.data(), b.data(), A.rank(),
			A.getStrideArray(), b.getStrideArray(), A.size());
		else if constexpr (type == EW_2IN_TYPE::SUB)	launchSubmDInplace(A.data(), b.data(), A.rank(),
			A.getStrideArray(), b.getStrideArray(), A.size());
		else if constexpr (type == EW_2IN_TYPE::MUL)	launchMulmDInplace(A.data(), b.data(), A.rank(),
			A.getStrideArray(), b.getStrideArray(), A.size());
		else if constexpr (type == EW_2IN_TYPE::DIV)	launchDivmDInplace(A.data(), b.data(), A.rank(),
			A.getStrideArray(), b.getStrideArray(), A.size());
		else if constexpr (type == EW_2IN_TYPE::RELUB)	launchReluBackwardmDInplace(A.data(), b.data(), A.rank(),
			A.getStrideArray(), b.getStrideArray(), A.size());
		else if constexpr (type == EW_2IN_TYPE::GELUB) throw std::runtime_error("no such kernel");
		else static_assert(type == EW_2IN_TYPE::ADD, "unhandled EW_2IN_TYPE");
		return A;
	}
	enum class EW_1IN_TYPE { RELU, SQRT, GELU };
	template <typename EW_1IN_TYPE type>
	static Tensor __ew_1in__(const Tensor& A) {
		auto a = A.contiguous();
		Tensor C = Tensor::noInitLike(a);
		if		constexpr (type == EW_1IN_TYPE::RELU)	launchRelu1D(a.data(), C.data(), a.size());
		else if constexpr (type == EW_1IN_TYPE::SQRT)	launchSqrt1D(a.data(), C.data(), a.size());
		else if constexpr (type == EW_1IN_TYPE::GELU)	launchGelu1D(a.data(), C.data(), a.size());
		else static_assert(type == EW_1IN_TYPE::RELU, "unhandled EW_1IN_TYPE");
		return C;
	}
	template <typename EW_1IN_TYPE type>
	static Tensor& __ew_1in_inplace__(Tensor& A) {
		A.detach();
		A = A.contiguous();
		if		constexpr (type == EW_1IN_TYPE::RELU)	launchRelu1DInplace(A.data(), A.size());
		else if constexpr (type == EW_1IN_TYPE::SQRT)	launchSqrt1DInplace(A.data(), A.size());
		else if constexpr (type == EW_1IN_TYPE::GELU)	launchGelu1DInplace(A.data(), A.size());
		else static_assert(type == EW_1IN_TYPE::RELU, "unhandled EW_1IN_TYPE");
		return A;
	}
public:
	static Tensor add_ew(const Tensor& A, const Tensor& B);
	static Tensor sub_ew(const Tensor& A, const Tensor& B);
	static Tensor mul_ew(const Tensor& A, const Tensor& B);
	static Tensor div_ew(const Tensor& A, const Tensor& B);
	static Tensor relu(const Tensor& A);
	static Tensor relu_b(const Tensor& dy, const Tensor& x);
	static Tensor gelu(const Tensor& A);
	static Tensor gelu_b(const Tensor& x, const Tensor& dy);
	static Tensor sqrt(const Tensor& A);
	static Tensor drop(const Tensor& x, const Tensor& rand, float p);
	static Tensor& add_ew_inplace(Tensor& A, const Tensor& B);
	static Tensor& sub_ew_inplace(Tensor& A, const Tensor& B);
	static Tensor& mul_ew_inplace(Tensor& A, const Tensor& B);
	static Tensor& div_ew_inplace(Tensor& A, const Tensor& B);
	static Tensor& relu_ew_inplace(Tensor& A);
	static Tensor& gelu_ew_inplace(Tensor& A);
	static Tensor& relub_ew_inplace(Tensor& dy, const Tensor& x);
	static Tensor& gelub_ew_inplace(Tensor& x, const Tensor& dy);
	static Tensor& sqrt_inplace(Tensor& A);
	static Tensor& drop_inplace(Tensor& x, const Tensor& rand, float p);
	Tensor& sqrt();
	Tensor& drop_inplace(const Tensor& rand, float p);
	Tensor drop(const Tensor& rand, float p) const;
	Tensor operator+(const Tensor& other) const;
	Tensor operator+(float value) const;
	Tensor operator-(const Tensor& other) const;
	Tensor operator*(const Tensor& other) const;
	Tensor operator*(float value) const;
	Tensor operator/(const Tensor& other) const;
	Tensor& operator+=(const Tensor& other);
	Tensor& operator-=(const Tensor& other);
	Tensor& operator*=(const Tensor& other);
	Tensor& operator/=(const Tensor& other);
private:
	Storage storage;
	View view_;
};

inline Tensor operator*(double value, const Tensor& t) {
	return t * value;
}

inline Tensor operator+(double value, const Tensor& t) {
	return t + value;
}