#include "cuda_utils.h"
#include <stdexcept>

struct AddF { __device__ __forceinline__ float operator()(float a, float b) const { return a + b; } };

struct SubF { __device__ __forceinline__ float operator()(float a, float b) const { return a - b; } };

struct MulF { __device__ __forceinline__ float operator()(float a, float b) const { return a * b; } };

struct DivF { __device__ __forceinline__ float operator()(float a, float b) const { return a / b; } };

template <typename F, bool inplace>
__global__ void ew_1d(
	float* a,
	const float* b,
	float* __restrict__ c,
	size_t n, F f
) {
	size_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	if constexpr (!inplace) c[i] = f(a[i], b[i]);
	else a[i] = f(a[i], b[i]);
}

template <typename F, bool inplace>
__global__ void ew_2d(
	float* a,
	const float* b,
	float* __restrict__ c,
	size_t M, size_t N, size_t as0, size_t as1, size_t bs0, size_t bs1,
	F f
) {
	size_t i = blockIdx.y * blockDim.y + threadIdx.y;
	size_t j = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= M || j >= N) return;
	if constexpr (!inplace) c[i * N + j] = f(a[i * as0 + j * as1], b[i * bs0 + j * bs1]);
	else a[i * as0 + j * as1] = f(a[i * as0 + j * as1], b[i * bs0 + j * bs1]);
}

template <typename F, bool inplace>
__global__ void ew_md(
	float* a,
	const float* b,
	float* __restrict__ c,
	size_t rank,
	Array as, Array bs, Array cs,
	size_t total, F f
) {
	size_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= total) return;
	size_t aidx = 0, bidx = 0, r = i;
	for (size_t k = 0; k < rank; k++) {
		size_t s = cs[k];
		size_t t = r / s;
		r %= s;
		aidx += t * as[k];
		bidx += t * bs[k];
	}
	if constexpr (!inplace) c[i] = f(a[aidx], b[bidx]);
	else a[i] = f(a[aidx], b[bidx]);
}

template <typename F, bool inplace>
void launch_ew_1d(float* a, const float* b, float* c, size_t n, F f) {
	if (n == 0) return;
	unsigned int threads = 256;
	unsigned int blocks = (n + threads - 1) / threads;
	ew_1d<F, inplace> << <blocks, threads, 0, getStream() >> > (a, b, c, n, f);
}

template <typename F, bool inplace>
void launch_ew_2d(float* a, const float* b, float* c,
	size_t M, size_t N, size_t as0, size_t as1, size_t bs0, size_t bs1, F f) {
	if (M == 0 || N == 0) return;
	dim3 threads = { 16, 16 };
	dim3 blocks = {
		static_cast<unsigned int>((N + threads.x - 1) / threads.x),
		static_cast<unsigned int>((M + threads.y - 1) / threads.y)
	};
	ew_2d<F, inplace> << <blocks, threads, 0, getStream() >> > (a, b, c, M, N, as0, as1, bs0, bs1, f);
}

template <typename F, bool inplace>
void launch_ew_md(float* a, const float* b, float* c, size_t rank,
	Array as, Array bs, Array cs, size_t total, F f) {
	if (total == 0) return;
	unsigned int threads = 256;
	unsigned int blocks = (total + threads - 1) / threads;
	ew_md<F, inplace> << <blocks, threads, 0, getStream() >> > (a, b, c, rank, as, bs, cs, total, f);
}

extern "C" {
	void launchAdd1D(float* a, const float* b, float* c, size_t n) {
		launch_ew_1d<AddF, false>(a, b, c, n, AddF{});
	}
	void launchSub1D(float* a, const float* b, float* c, size_t n) {
		launch_ew_1d<SubF, false>(a, b, c, n, SubF{});
	}
	void launchMul1D(float* a, const float* b, float* c, size_t n) {
		launch_ew_1d<MulF, false>(a, b, c, n, MulF{});
	}
	void launchDiv1D(float* a, const float* b, float* c, size_t n) {
		launch_ew_1d<DivF, false>(a, b, c, n, DivF{});
	}
	void launchAdd1DInplace(float* a, const float* b, size_t n) {
		launch_ew_1d<AddF, true>(a, b, nullptr, n, AddF{});
	}
	void launchSub1DInplace(float* a, const float* b, size_t n) {
		launch_ew_1d<SubF, true>(a, b, nullptr, n, SubF{});
	}
	void launchMul1DInplace(float* a, const float* b, size_t n) {
		launch_ew_1d<MulF, true>(a, b, nullptr, n, MulF{});
	}
	void launchDiv1DInplace(float* a, const float* b, size_t n) {
		launch_ew_1d<DivF, true>(a, b, nullptr, n, DivF{});
	}

	void launchAdd2D(float* a, const float* b, float* c,
		size_t M, size_t N, size_t as0, size_t as1, size_t bs0, size_t bs1) {
		launch_ew_2d<AddF, false>(a, b, c, M, N, as0, as1, bs0, bs1, AddF{});
	}
	void launchSub2D(float* a, const float* b, float* c,
		size_t M, size_t N, size_t as0, size_t as1, size_t bs0, size_t bs1) {
		launch_ew_2d<SubF, false>(a, b, c, M, N, as0, as1, bs0, bs1, SubF{});
	}
	void launchMul2D(float* a, const float* b, float* c,
		size_t M, size_t N, size_t as0, size_t as1, size_t bs0, size_t bs1) {
		launch_ew_2d<MulF, false>(a, b, c, M, N, as0, as1, bs0, bs1, MulF{});
	}
	void launchDiv2D(float* a, const float* b, float* c,
		size_t M, size_t N, size_t as0, size_t as1, size_t bs0, size_t bs1) {
		launch_ew_2d<DivF, false>(a, b, c, M, N, as0, as1, bs0, bs1, DivF{});
	}
	void launchAdd2DInplace(float* a, const float* b,
		size_t M, size_t N, size_t as0, size_t as1, size_t bs0, size_t bs1) {
		launch_ew_2d<AddF, true>(a, b, nullptr, M, N, as0, as1, bs0, bs1, AddF{});
	}
	void launchSub2DInplace(float* a, const float* b,
		size_t M, size_t N, size_t as0, size_t as1, size_t bs0, size_t bs1) {
		launch_ew_2d<SubF, true>(a, b, nullptr, M, N, as0, as1, bs0, bs1, SubF{});
	}
	void launchMul2DInplace(float* a, const float* b,
		size_t M, size_t N, size_t as0, size_t as1, size_t bs0, size_t bs1) {
		launch_ew_2d<MulF, true>(a, b, nullptr, M, N, as0, as1, bs0, bs1, MulF{});
	}
	void launchDiv2DInplace(float* a, const float* b,
		size_t M, size_t N, size_t as0, size_t as1, size_t bs0, size_t bs1) {
		launch_ew_2d<DivF, true>(a, b, nullptr, M, N, as0, as1, bs0, bs1, DivF{});
	}

	void launchAddmD(float* a, const float* b, float* c, size_t rank,
		Array as, Array bs, Array cs, size_t total) {
		launch_ew_md<AddF, false>(a, b, c, rank, as, bs, cs, total, AddF{});
	}
	void launchSubmD(float* a, const float* b, float* c, size_t rank,
		Array as, Array bs, Array cs, size_t total) {
		launch_ew_md<SubF, false>(a, b, c, rank, as, bs, cs, total, SubF{});
	}
	void launchMulmD(float* a, const float* b, float* c, size_t rank,
		Array as, Array bs, Array cs, size_t total) {
		launch_ew_md<MulF, false>(a, b, c, rank, as, bs, cs, total, MulF{});
	}
	void launchDivmD(float* a, const float* b, float* c, size_t rank,
		Array as, Array bs, Array cs, size_t total) {
		launch_ew_md<DivF, false>(a, b, c, rank, as, bs, cs, total, DivF{});
	}
	void launchAddmDInplace(float* a, const float* b, size_t rank,
		Array as, Array bs, size_t total) {
		launch_ew_md<AddF, true>(a, b, nullptr, rank, as, bs, as, total, AddF{});
	}
	void launchSubmDInplace(float* a, const float* b, size_t rank,
		Array as, Array bs, size_t total) {
		launch_ew_md<SubF, true>(a, b, nullptr, rank, as, bs, as, total, SubF{});
	}
	void launchMulmDInplace(float* a, const float* b, size_t rank,
		Array as, Array bs, size_t total) {
		launch_ew_md<MulF, true>(a, b, nullptr, rank, as, bs, as, total, MulF{});
	}
	void launchDivmDInplace(float* a, const float* b, size_t rank,
		Array as, Array bs, size_t total) {
		launch_ew_md<DivF, true>(a, b, nullptr, rank, as, bs, as, total, DivF{});
	}
}
