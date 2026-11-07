#pragma once

#include "cuda_utils.h"
#include "array"
#include "cuda_bridge.h"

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
					cudaMemcpy(data, controller->data_gpu, l * sizeof(float), cudaMemcpyDeviceToDevice);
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
		View() : rank(-1), offset(0) {
			shape.fill(0);
			stride.fill(0);
		}

		View(int rank, size_t offset, const Array& shape, const Array& stride)
			: rank(rank), offset(offset), shape(shape), stride(stride) {
		}

		View(const View& other) : rank(other.rank), offset(other.offset),
			shape(other.shape), stride(other.stride) {
		}

		View(View&& other) noexcept : rank(other.rank), offset(other.offset),
			shape(other.shape), stride(other.stride) {
		}

		View& operator=(const View& other) {
			if (&other == this) return *this;
			rank = other.rank;
			offset = other.offset;
			shape = other.shape;
			stride = other.stride;
			return *this;
		}

		View& operator=(View&& other) noexcept {
			if (&other == this) return *this;
			rank = other.rank;
			offset = other.offset;
			shape = other.shape;
			stride = other.stride;
			return *this;
		}

		size_t getSize() const {
			size_t r = 1;
			for (int i = 0; i < rank; i++) {
				r *= shape[i];
			}
			return r;
		}
		Array getShape() const {
			return shape;
		}
		size_t getDdim(size_t idx) const {
			if (idx >= 8)
				throw std::runtime_error("index out of range");
			return shape[idx];
		}
		Array getStrides() const {
			return stride;
		}
		size_t getOffset() const {
			return offset;
		}
		int getRank() const {
			return rank;
		}

		bool isContiguous() const {
			if (rank <= 1) return true;
			if (stride[rank - 1] != 1) return false;
			for (int i = 0; i < rank - 1; i++) {
				if (stride[i] != stride[i + 1] * shape[i + 1]) return false;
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

	Tensor(const Tensor& other) : storage(other.storage), view(other.view) {
	}
	Tensor(Tensor&& other) noexcept : storage(std::move(other.storage)), view(other.view) {
	}

	Tensor& operator=(const Tensor& other) {
		if (&other == this) return *this;
		storage = other.storage;
		view = other.view;
		return *this;
	}
	Tensor& operator=(Tensor&& other) noexcept {
		if (&other == this) return *this;
		storage = std::move(other.storage);
		view = other.view;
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

	size_t size() const { return view.getSize(); }
	View getView() const { return view; }
	Array shape() const { return view.getShape(); }
	size_t dim(size_t idx) const { return shape()[idx]; /*其实要检查*/ }
	Array strides() const { return view.getStrides(); }
	size_t offset() const { return view.getOffset(); }
	int rank() const { return view.rank; }

	bool isContiguous() const {
		return view.isContiguous();
	}

	Tensor contiguous() const {
		if (isContiguous()) {
			if (offset() == 0) {
				return *this;
			}
			size_t l = size();
			Tensor ret(shape(), rank());
			cudaMemcpy(ret.data(), data(), sizeof(float) * l, cudaMemcpyDeviceToDevice);
			return ret;
		}
		size_t l = size();
		Tensor ret(shape(), rank());
		launchGather(data(), ret.data(), offset(), rank(), shape(), strides(), l);
		return ret;
	}
	Tensor transpose() const;
	bool isTransposed() const;
	static Tensor zero(std::initializer_list<int> shape);
	static Tensor randn(std::initializer_list<int> shape, float scale = 1.0f);
	void fill(float value);                                  // 原地

	static Tensor add(const Tensor& A, const Tensor& B);
	static Tensor sub(const Tensor& A, const Tensor& B);
	static Tensor scaleMul(const Tensor& A, float value);
	static void iadd(Tensor& A, const Tensor& B);
	static Tensor elementwiseMul(const Tensor& A, const Tensor& B);
	static Tensor matmul(const Tensor& A, const Tensor& B);
	Tensor sumRows() const;   // {M,N} -> {M,1}
	Tensor sumCols() const;   // {M,N} -> {1,N}
	double sum() const;       // 全元素和

	Tensor operator+(const Tensor& other) const;
	Tensor operator+=(const Tensor& other);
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
		return rank() == 2 ;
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

		view = View(r, 0, shape, stride);
		storage = Storage(l);
	}
	;
private:
	Storage storage;
	View view;
};