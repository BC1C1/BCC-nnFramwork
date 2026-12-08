#include "cuda_utils.h"
#include <stdexcept>

template <typename F, typename G>
struct ThenF {
	__device__ __forceinline__ float operator()(float a, float b) const { return G{}(F{}(a, b)); }
};

struct AddF { __device__ __forceinline__ float operator()(float a, float b) const { return a + b; } };

struct SubF { __device__ __forceinline__ float operator()(float a, float b) const { return a - b; } };

struct MulF { __device__ __forceinline__ float operator()(float a, float b) const { return a * b; } };

struct DivF { __device__ __forceinline__ float operator()(float a, float b) const { return a / b; } };

struct ReluBackwardF {
	__device__ __forceinline__ float operator()(float dy, float x) const {
		return x > 0 ? dy : 0;
	}
};

struct GeluBackwardF {
	__device__ __forceinline__ float operator()(float a, float dy) const {
		const float c1 = 0.7978845608f;
		const float c2 = 0.044715f;
		const float u = c1 * (a + c2 * a * a * a);
		const float t = tanhf(u);
		const float sech2 = 1.0f - t * t;
		const float du_da = c1 * (1.0f + 3.0f * c2 * a * a);
		const float grad = 0.5f * (1.0f + t) + 0.5f * a * sech2 * du_da;
		return dy * grad;
	}
};

struct SqrtF {
	__device__ __forceinline__ float operator()(float a) const { return sqrt(a); }
};

struct ReluF { __device__ __forceinline__ float operator()(float a) const { return a > 0 ? a : 0; } };

struct GeluF {
	__device__ __forceinline__ float operator()(float a) const {
		const float u = 0.7978845608f * (a + 0.044715f * a * a * a);  // √(2/π) ≈ 0.7978845608
		return 0.5f * a * (1.0f + tanhf(u));
	}
};

struct DropF {
	float keep;
	float scale;
	__device__ __forceinline__ float operator()(float a, float r) const {
		return r < keep ? a * scale : 0.0f;
	}
};

namespace {
	template <typename F, typename = void>
	struct is_unary_functor : std::false_type {};

	template <typename F>
	struct is_unary_functor<F, std::void_t<decltype(std::declval<F>()(std::declval<float>()))>> : std::true_type {};
}

template <typename F>
constexpr bool is_unary_functor_v = is_unary_functor<F>::value;

// 约定：
//   inplace == false：a、b 只读，结果写 c；要求 a、b、c 互不别名，c 非空
//   inplace == true ：a 原地读写，结果写回 a；b 只读，c 必须传 nullptr（占位，不使用）
//   F 为一元 functor 时 b 必须传 nullptr（占位，不使用）
template <typename F, bool inplace>
__global__ void ew_1d(
	float* a,
	const float* b,
	float* __restrict__ c,
	size_t n, F f
) {
	size_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	if constexpr (inplace) {
		if constexpr (is_unary_functor_v<F>) a[i] = f(a[i]);
		else                                 a[i] = f(a[i], b[i]);
	}
	else {
		if constexpr (is_unary_functor_v<F>) c[i] = f(a[i]);
		else                                 c[i] = f(a[i], b[i]);
	}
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

// 约定：
//   inplace == false：a、b 只读，结果写 c；要求 a、b、c 互不别名，c 非空
//   inplace == true ：a 原地读写，结果写回 a；b 只读，c 必须传 nullptr（占位，不使用）
//   F 为一元 functor 时 b 必须传 nullptr（占位，不使用）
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
		if constexpr (!is_unary_functor_v<F>) bidx += t * bs[k];
	}
	if constexpr (inplace) {
		if constexpr (is_unary_functor_v<F>) a[aidx] = f(a[aidx]);
		else                                 a[aidx] = f(a[aidx], b[bidx]);
	}
	else {
		if constexpr (is_unary_functor_v<F>) c[i] = f(a[aidx]);
		else                                 c[i] = f(a[aidx], b[bidx]);
	}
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

	void launchRelu1D(float* a, float* b, size_t n) {
		launch_ew_1d<ReluF, false>(a, nullptr, b, n, ReluF{});
	}
	void launchRelu1DInplace(float* a, size_t n) {
		launch_ew_1d<ReluF, true>(a, nullptr, nullptr, n, ReluF{});
	}
	void launchReluBackward1D(float* dy, const float* x, float* out, size_t n) {
		launch_ew_1d<ReluBackwardF, false>(dy, x, out, n, ReluBackwardF{});
	}
	void launchReluBackward1DInplace(float* dy, const float* x, size_t n) {
		launch_ew_1d<ReluBackwardF, true>(dy, x, nullptr, n, ReluBackwardF{});
	}

	void launchRelumD(float* a, float* c, size_t rank,
		Array as, Array cs, size_t total) {
		launch_ew_md<ReluF, false>(a, nullptr, c, rank, as, as, cs, total, ReluF{});
	}
	void launchRelumDInplace(float* a, size_t rank,
		Array as, size_t total) {
		launch_ew_md<ReluF, true>(a, nullptr, nullptr, rank, as, as, as, total, ReluF{});
	}
	void launchReluBackwardmD(float* dy, const float* x, float* out, size_t rank,
		Array xs, Array dys, Array outs, size_t total) {
		launch_ew_md<ReluBackwardF, false>(dy, x, out, rank, xs, dys, outs, total, ReluBackwardF{});
	}
	void launchReluBackwardmDInplace(float* dy, const float* x, size_t rank,
		Array xs, Array dys, size_t total) {
		launch_ew_md<ReluBackwardF, true>(dy, x, nullptr, rank, xs, dys, xs, total, ReluBackwardF{});
	}

	void launchSqrt1D(float* in, float* out, size_t n) {
		launch_ew_1d<SqrtF, false>(in, nullptr, out, n, SqrtF{});
	}
	void launchSqrt1DInplace(float* x, size_t n) {
		launch_ew_1d<SqrtF, true>(x, nullptr, nullptr, n, SqrtF{});
	}
	void launchGelu1D(float* in, float* out, size_t n) {
		launch_ew_1d<GeluF, false>(in, nullptr, out, n, GeluF{});
	}
	void launchGelu1DInplace(float* x, size_t n) {
		launch_ew_1d<GeluF, true>(x, nullptr, nullptr, n, GeluF{});
	}

	void launchGeluBackward1D(float* a, float* grad, float* out, size_t n) {
		launch_ew_1d<GeluBackwardF, false>(a, grad, out, n, GeluBackwardF{});
	}
	void launchGeluBackward1DInpalce(float* a, float* grad, size_t n) {
		launch_ew_1d<GeluBackwardF, true>(a, grad, nullptr, n, GeluBackwardF{});
	}

	void launchDrop1D(float* x, float* rand, float* out, size_t n, float scale, float keep) {
		launch_ew_1d<DropF, false>(x, rand, out, n, DropF{ keep, scale });
	}
	void launchDrop1DInplace(float* x, float* rand, size_t n, float scale, float keep) {
		launch_ew_1d<DropF, true>(x, rand, nullptr, n, DropF{ keep, scale });
	}
}
