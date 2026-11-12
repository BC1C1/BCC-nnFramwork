// ============================================================================
//  T16_avgpool.cu —— 平均池化原型
//
//  四个 kernel 全在本文件里，只编进 TensorTest：
//      avgPoolForwardKernel        通用版，一个线程一个输出，K/S 任意
//      avgPoolBackwardKernel       通用反向，一个线程一个输出，往 K² 个输入 atomicAdd
//      globalAvgPoolForwardKernel  快速路径，一个 block 归约一个 (n,c) 平面
//      globalAvgPoolBackwardKernel 快速路径的反向，窗口不重叠，直接写
//
//  内存布局和 maxPool2DForwardKernel 完全一致：
//      x   (N, C, H, W)
//      y   (N, C, OH, OW)     OH = (H - K)/S + 1，OW 同理
//  所以将来搬进 Tensor.cu 时可以直接替换 launchMaxPool2DForward 的调用点。
//
//  ⚠ 本文件的字符串字面量一律用 ASCII。nvcc 的前端在 Windows 上按活动代码页
//    解释源文件，UTF-8 中文后面紧跟引号时会被 GBK 首尾字节错位吃掉引号，报
//    "missing closing quote"。中文只写在注释里就不会有这个问题。
// ============================================================================

#include "T16_AvgPool.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstdarg>
#include <cmath>
#include <vector>
#include <string>
#include <functional>

#include "cuda_utils.h"     // getStream()
#include "cuda_bridge.h"    // 只为和 launchMaxPool2DForward 对比吞吐

namespace {

constexpr double kTol = 1e-4;           // 绝对误差，量级和 tt::kFloatTol 一致

int g_fails = 0;

void ck(cudaError_t e, const char* what)
{
	if (e != cudaSuccess) {
		printf("  [FAIL] %s: %s\n", what, cudaGetErrorString(e));
		++g_fails;
		cudaGetLastError();     // 清掉 sticky 错误，别污染后面
	}
}

void fail(const char* fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	printf("  [FAIL] ");
	vprintf(fmt, ap);
	printf("\n");
	va_end(ap);
	++g_fails;
}

// 确定性伪随机，和 tt::makeData 一个路数（这里不 include TensorTestCommon.h，
// 那个头有中文串，进 nvcc 会触发上面说的编码问题）
std::vector<float> makeData(size_t n, unsigned seed, float lo = -1.0f, float hi = 1.0f)
{
	std::vector<float> v(n);
	unsigned s = seed * 1664525u + 1013904223u;
	for (size_t i = 0; i < n; ++i) {
		s = s * 1664525u + 1013904223u;
		v[i] = lo + (hi - lo) * (float(s >> 8) / float(1u << 24));
	}
	return v;
}

// ---------------------------------------------------------------- 通用前向

__global__ void avgPoolForwardKernel(const float* __restrict__ x, float* __restrict__ out,
	size_t N, size_t C, size_t H, size_t W,
	size_t ksize, size_t stride, size_t OH, size_t OW)
{
	const unsigned int n = blockIdx.z * blockDim.z + threadIdx.z;
	const unsigned int c = blockIdx.y * blockDim.y + threadIdx.y;
	const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || c >= C || i >= OH * OW) return;

	const size_t oh = i / OW;
	const size_t ow = i % OW;
	const size_t h0 = oh * stride;
	const size_t w0 = ow * stride;

	float sum = 0.0f;
	for (size_t h = 0; h < ksize; h++) {
		const float* row = x + (h0 + h) * W + c * H * W + n * H * W * C;
		for (size_t w = 0; w < ksize; w++) sum += row[w0 + w];
	}
	out[i + c * OH * OW + n * C * OH * OW] = sum / float(ksize * ksize);
}

void launchAvgPoolForward(const float* x, float* out,
	int N, int C, int H, int W, int K, int S)
{
	const dim3 threads{ 16, 4, 4 };
	const size_t OH = size_t(H - K) / S + 1;
	const size_t OW = size_t(W - K) / S + 1;
	const dim3 blocks{
		unsigned((threads.x + OH * OW - 1) / threads.x),
		unsigned((threads.y + C - 1) / threads.y),
		unsigned((threads.z + N - 1) / threads.z)
	};
	avgPoolForwardKernel << <blocks, threads, 0, getStream() >> > (
		x, out, N, C, H, W, K, S, OH, OW);
}

// ---------------------------------------------------------------- 通用反向
//  窗口可能重叠（K > S），所以必须 atomicAdd；调用前 dx 要清零。

__global__ void avgPoolBackwardKernel(const float* __restrict__ grad, float* __restrict__ dx,
	size_t N, size_t C, size_t H, size_t W,
	size_t ksize, size_t stride, size_t OH, size_t OW)
{
	const unsigned int n = blockIdx.z * blockDim.z + threadIdx.z;
	const unsigned int c = blockIdx.y * blockDim.y + threadIdx.y;
	const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || c >= C || i >= OH * OW) return;

	const size_t oh = i / OW;
	const size_t ow = i % OW;
	const size_t h0 = oh * stride;
	const size_t w0 = ow * stride;
	const float g = grad[i + c * OH * OW + n * C * OH * OW] / float(ksize * ksize);

	for (size_t h = 0; h < ksize; h++) {
		for (size_t w = 0; w < ksize; w++) {
			atomicAdd(&dx[(h0 + h) * W + (w0 + w) + c * H * W + n * H * W * C], g);
		}
	}
}

void launchAvgPoolBackward(const float* grad, float* dx,
	int N, int C, int H, int W, int K, int S)
{
	const dim3 threads{ 16, 4, 4 };
	const size_t OH = size_t(H - K) / S + 1;
	const size_t OW = size_t(W - K) / S + 1;
	const dim3 blocks{
		unsigned((threads.x + OH * OW - 1) / threads.x),
		unsigned((threads.y + C - 1) / threads.y),
		unsigned((threads.z + N - 1) / threads.z)
	};
	avgPoolBackwardKernel << <blocks, threads, 0, getStream() >> > (
		grad, dx, N, C, H, W, K, S, OH, OW);
}

// ---------------------------------------------------------------- 全局快速路径
//  ResNet 头部的实际用法：K = H = W、S = H。一个 block 负责一个 (n, c) 平面，
//  256 线程先各自求和、再在 shared 里树上归约。没有原子操作，输出一个 float。

constexpr int kGlobalThreads = 256;

__global__ void globalAvgPoolForwardKernel(const float* __restrict__ x, float* __restrict__ out,
	size_t N, size_t C, size_t H, size_t W)
{
	const size_t plane = H * W;
	const size_t nc = size_t(blockIdx.x);      // 一个 block 一个 (n,c) 平面
	const float* p = x + nc * plane;

	__shared__ float sdata[kGlobalThreads];
	float s = 0.0f;
	for (size_t j = threadIdx.x; j < plane; j += blockDim.x) s += p[j];
	sdata[threadIdx.x] = s;
	__syncthreads();

	for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
		if (int(threadIdx.x) < offset) sdata[threadIdx.x] += sdata[threadIdx.x + offset];
		__syncthreads();
	}
	if (threadIdx.x == 0) out[nc] = sdata[0] / float(plane);
}

void launchGlobalAvgPoolForward(const float* x, float* out,
	int N, int C, int H, int W)
{
	const dim3 threads{ kGlobalThreads };
	const dim3 blocks{ unsigned(N * C) };
	globalAvgPoolForwardKernel << <blocks, threads, 0, getStream() >> > (
		x, out, N, C, H, W);
}

//  上面那个"一个 block 一个平面"的写法在 8×8 这种小平面上反而更慢：一个 block
//  要 256 个线程才凑够一次归约，而平面只有 64 个元素，192 个线程全程闲着，还要
//  __syncthreads。改成"一个 warp 一个平面"：32 个 lane 各摊 2 个元素，shfl 归约
//  不需要 shared 也不需要同步，一个 128 线程的 block 顺手带 4 个平面。

__global__ void globalAvgPoolWarpKernel(const float* __restrict__ x, float* __restrict__ out,
	size_t N, size_t C, size_t H, size_t W)
{
	const size_t plane = H * W;
	const unsigned warp = threadIdx.x >> 5;
	const unsigned lane = threadIdx.x & 31u;
	const size_t nc = size_t(blockIdx.x) * (blockDim.x >> 5) + warp;
	if (nc >= N * C) return;

	const float* p = x + nc * plane;
	float s = 0.0f;
	for (size_t j = lane; j < plane; j += 32) s += p[j];
	for (int offset = 16; offset > 0; offset >>= 1)
		s += __shfl_down_sync(0xffffffffu, s, offset);
	if (lane == 0) out[nc] = s / float(plane);
}

void launchGlobalAvgPoolWarp(const float* x, float* out,
	int N, int C, int H, int W)
{
	const int warps = 4;
	const dim3 threads{ 32 * warps };
	const dim3 blocks{ unsigned((N * C + warps - 1) / warps) };
	globalAvgPoolWarpKernel << <blocks, threads, 0, getStream() >> > (
		x, out, N, C, H, W);
}

__global__ void globalAvgPoolBackwardKernel(const float* __restrict__ grad, float* __restrict__ dx,
	size_t N, size_t C, size_t H, size_t W)
{
	const size_t plane = H * W;
	const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= N * C * plane) return;
	const size_t nc = idx / plane;
	dx[idx] = grad[nc] / float(plane);
}

void launchGlobalAvgPoolBackward(const float* grad, float* dx,
	int N, int C, int H, int W)
{
	const size_t total = size_t(N) * C * H * W;
	const dim3 threads{ 256 };
	const dim3 blocks{ unsigned((threads.x + total - 1) / threads.x) };
	globalAvgPoolBackwardKernel << <blocks, threads, 0, getStream() >> > (
		grad, dx, N, C, H, W);
}

// ---------------------------------------------------------------- CPU 参考

void refAvgPool(const std::vector<float>& x, std::vector<float>& y,
	int N, int C, int H, int W, int K, int S, int OH, int OW)
{
	y.assign(size_t(N) * C * OH * OW, 0.0f);
	for (int n = 0; n < N; n++)
		for (int c = 0; c < C; c++)
			for (int oh = 0; oh < OH; oh++)
				for (int ow = 0; ow < OW; ow++) {
					double s = 0.0;
					for (int h = 0; h < K; h++)
						for (int w = 0; w < K; w++)
							s += x[((size_t(n) * C + c) * H + oh * S + h) * W + ow * S + w];
					y[((size_t(n) * C + c) * OH + oh) * OW + ow] = float(s / double(K * K));
				}
}

void refAvgPoolBackward(const std::vector<float>& g, std::vector<float>& dx,
	int N, int C, int H, int W, int K, int S, int OH, int OW)
{
	dx.assign(size_t(N) * C * H * W, 0.0f);
	for (int n = 0; n < N; n++)
		for (int c = 0; c < C; c++)
			for (int oh = 0; oh < OH; oh++)
				for (int ow = 0; ow < OW; ow++) {
					const double gv = g[((size_t(n) * C + c) * OH + oh) * OW + ow] / double(K * K);
					for (int h = 0; h < K; h++)
						for (int w = 0; w < K; w++)
							dx[((size_t(n) * C + c) * H + oh * S + h) * W + ow * S + w] += float(gv);
				}
}

// ---------------------------------------------------------------- 工具

float* devAlloc(size_t n)
{
	float* p = nullptr;
	ck(cudaMalloc(&p, sizeof(float) * n), "cudaMalloc");
	return p;
}

void compare(const char* what, const std::vector<float>& got, const std::vector<float>& want,
	double tol = kTol)
{
	if (got.size() != want.size()) {
		fail("%s: size %zu != %zu", what, got.size(), want.size());
		return;
	}
	size_t bad = 0, worstIdx = 0;
	double worst = 0.0;
	for (size_t i = 0; i < got.size(); ++i) {
		const double d = std::fabs(double(got[i]) - double(want[i]));
		if (d > worst) { worst = d; worstIdx = i; }
		if (d > tol) ++bad;
	}
	if (bad == 0)
		printf("    %-36s ok   (max diff %.3e, %zu elems)\n", what, worst, got.size());
	else
		fail("%s: %zu/%zu elems over tol, max %.3e @ %zu (got %.7f, want %.7f)",
			what, bad, got.size(), worst, worstIdx, got[worstIdx], want[worstIdx]);
}

double timeIt(int iters, const std::function<void()>& fn)
{
	ck(cudaDeviceSynchronize(), "timeIt sync0");
	fn();                                   // warmup，顺便把 lazy 初始化跑掉
	ck(cudaDeviceSynchronize(), "timeIt sync1");

	cudaEvent_t a, b;
	ck(cudaEventCreate(&a), "eventCreate a");
	ck(cudaEventCreate(&b), "eventCreate b");
	ck(cudaEventRecord(a), "eventRecord a");
	for (int i = 0; i < iters; ++i) fn();
	ck(cudaEventRecord(b), "eventRecord b");
	ck(cudaEventSynchronize(b), "eventSync b");

	float ms = 0.0f;
	ck(cudaEventElapsedTime(&ms, a, b), "elapsedTime");
	cudaEventDestroy(a);
	cudaEventDestroy(b);
	return double(ms) / iters;              // 毫秒/次
}

// ---------------------------------------------------------------- 用例

void checkForwardCase(const char* name, int N, int C, int H, int W, int K, int S, unsigned seed)
{
	const int OH = (H - K) / S + 1;
	const int OW = (W - K) / S + 1;
	const size_t inN = size_t(N) * C * H * W;
	const size_t outN = size_t(N) * C * OH * OW;

	std::vector<float> hx = makeData(inN, seed);
	std::vector<float> want;
	refAvgPool(hx, want, N, C, H, W, K, S, OH, OW);

	float* dx = devAlloc(inN);
	float* dy = devAlloc(outN);
	ck(cudaMemcpy(dx, hx.data(), sizeof(float) * inN, cudaMemcpyHostToDevice), "memcpy in");

	launchAvgPoolForward(dx, dy, N, C, H, W, K, S);
	ck(cudaDeviceSynchronize(), "avgpool forward");

	std::vector<float> got(outN);
	ck(cudaMemcpy(got.data(), dy, sizeof(float) * outN, cudaMemcpyDeviceToHost), "memcpy out");
	compare(name, got, want);

	cudaFree(dx);
	cudaFree(dy);
}

void checkGlobalCase(const char* name, int N, int C, int H, int W, unsigned seed)
{
	const size_t inN = size_t(N) * C * H * W;
	const size_t outN = size_t(N) * C;

	std::vector<float> hx = makeData(inN, seed);
	std::vector<float> want;
	refAvgPool(hx, want, N, C, H, W, H, H, 1, 1);

	float* dx = devAlloc(inN);
	float* dy = devAlloc(outN);
	ck(cudaMemcpy(dx, hx.data(), sizeof(float) * inN, cudaMemcpyHostToDevice), "memcpy in");

	launchGlobalAvgPoolForward(dx, dy, N, C, H, W);
	ck(cudaDeviceSynchronize(), "global avgpool forward");

	std::vector<float> fast(outN);
	ck(cudaMemcpy(fast.data(), dy, sizeof(float) * outN, cudaMemcpyDeviceToHost), "memcpy out");
	compare(name, fast, want);

	// 和通用版（K=H, S=H）对拍：两条路径的求和顺序不同，容差放到 1e-5
	launchAvgPoolForward(dx, dy, N, C, H, W, H, H);
	ck(cudaDeviceSynchronize(), "avgpool forward (generic global)");
	std::vector<float> generic(outN);
	ck(cudaMemcpy(generic.data(), dy, sizeof(float) * outN, cudaMemcpyDeviceToHost), "memcpy out");
	compare("fast path vs generic path", fast, generic, 1e-5);

	cudaFree(dx);
	cudaFree(dy);
}

void checkBackwardCase(const char* name, int N, int C, int H, int W, int K, int S, unsigned seed)
{
	const int OH = (H - K) / S + 1;
	const int OW = (W - K) / S + 1;
	const size_t inN = size_t(N) * C * H * W;
	const size_t outN = size_t(N) * C * OH * OW;

	std::vector<float> hg = makeData(outN, seed);
	std::vector<float> want;
	refAvgPoolBackward(hg, want, N, C, H, W, K, S, OH, OW);

	float* dg = devAlloc(outN);
	float* ddx = devAlloc(inN);
	ck(cudaMemcpy(dg, hg.data(), sizeof(float) * outN, cudaMemcpyHostToDevice), "memcpy grad");
	ck(cudaMemset(ddx, 0, sizeof(float) * inN), "memset dx");

	// 反向：dx[i] = 覆盖 i 的所有窗口的 dy / K² 之和
	launchAvgPoolBackward(dg, ddx, N, C, H, W, K, S);
	ck(cudaDeviceSynchronize(), "avgpool backward");

	std::vector<float> got(inN);
	ck(cudaMemcpy(got.data(), ddx, sizeof(float) * inN, cudaMemcpyDeviceToHost), "memcpy dx");
	compare(name, got, want, 1e-5);

	// 反向的元素守恒：Σ dx = Σ dy（平均池化的梯度不丢总量）
	double sumDx = 0.0, sumDy = 0.0;
	for (float v : got) sumDx += v;
	for (float v : hg) sumDy += v;
	if (std::fabs(sumDx - sumDy) > 1e-4 * (1.0 + std::fabs(sumDy)))
		fail("%s: sum(dx) = %.6f != sum(dy) = %.6f", name, sumDx, sumDy);
	else
		printf("    %-36s ok   (sum dx = %.6f)\n", "backward: total preserved", sumDx);

	cudaFree(dg);
	cudaFree(ddx);
}

void checkIdentityCase(unsigned seed)
{
	const int N = 2, C = 3, H = 4, W = 4;
	const size_t n = size_t(N) * C * H * W;
	std::vector<float> hx = makeData(n, seed);

	float* dx = devAlloc(n);
	float* dy = devAlloc(n);
	ck(cudaMemcpy(dx, hx.data(), sizeof(float) * n, cudaMemcpyHostToDevice), "memcpy in");
	launchAvgPoolForward(dx, dy, N, C, H, W, 1, 1);
	ck(cudaDeviceSynchronize(), "avgpool K=1");

	std::vector<float> got(n);
	ck(cudaMemcpy(got.data(), dy, sizeof(float) * n, cudaMemcpyDeviceToHost), "memcpy out");

	bool same = true;
	for (size_t i = 0; i < n; ++i) if (got[i] != hx[i]) { same = false; break; }
	if (same) printf("    %-36s ok   (K=1/S=1 is identity bitwise)\n", "degenerate identity");
	else      fail("K=1/S=1 is not identity");

	cudaFree(dx);
	cudaFree(dy);
}

void benchmark()
{
	if (const char* env = std::getenv("TT16_CORRECT_ONLY"))
		if (std::string(env) == "1") {
			printf("    (TT16_CORRECT_ONLY=1, timing skipped)\n");
			return;
		}

	// ResNet-20 头部形状：stage3 输出 8×8×64，batch 64
	const int N = 64, C = 64, H = 8, W = 8, K = 8, S = 8;
	const size_t inN = size_t(N) * C * H * W;     // 1 MB
	const size_t outN = size_t(N) * C;

	std::vector<float> hx = makeData(inN, 16u);
	float* dx = devAlloc(inN);
	float* dy = devAlloc(outN);
	float* dyMax = devAlloc(outN);
	size_t* dIdx = nullptr;
	ck(cudaMalloc(&dIdx, sizeof(size_t) * outN), "cudaMalloc maxIndex");
	ck(cudaMemcpy(dx, hx.data(), sizeof(float) * inN, cudaMemcpyHostToDevice), "memcpy in");

	const int iters = 200;
	const double bytes = double(inN) * sizeof(float);

	auto report = [&](const char* name, double ms) {
		const double us = ms * 1000.0;
		const double gbs = bytes / (ms * 1e6);
		printf("    %-36s %8.2f us   %6.2f GB/s\n", name, us, gbs);
	};

	report("global avgpool (block per plane)", timeIt(iters, [&] {
		launchGlobalAvgPoolForward(dx, dy, N, C, H, W);
	}));
	report("global avgpool (warp per plane)", timeIt(iters, [&] {
		launchGlobalAvgPoolWarp(dx, dy, N, C, H, W);
	}));
	report("global avgpool (generic K=8/S=8)", timeIt(iters, [&] {
		launchAvgPoolForward(dx, dy, N, C, H, W, K, S);
	}));
	report("maxpool (current impl, with maxIndex)", timeIt(iters, [&] {
		launchMaxPool2DForward(dx, dyMax, N, C, H, W, K, S, dIdx);
	}));

	// 顺带确认三条前向路径在真实形状上一致
	launchGlobalAvgPoolWarp(dx, dyMax, N, C, H, W);
	launchGlobalAvgPoolForward(dx, dy, N, C, H, W);
	ck(cudaDeviceSynchronize(), "bench compare");
	std::vector<float> a(outN), b(outN);
	ck(cudaMemcpy(a.data(), dy, sizeof(float) * outN, cudaMemcpyDeviceToHost), "memcpy a");
	ck(cudaMemcpy(b.data(), dyMax, sizeof(float) * outN, cudaMemcpyDeviceToHost), "memcpy b");
	compare("real shape: block-per-plane vs warp-per-plane", a, b, 1e-5);

	cudaFree(dx);
	cudaFree(dy);
	cudaFree(dyMax);
	cudaFree(dIdx);
}

} // namespace

int tt16RunAll()
{
	g_fails = 0;

	printf("\n  ---- T16.1 generic forward ----\n");
	checkForwardCase("K=2/S=2 no overlap", 2, 3, 4, 4, 2, 2, 101u);
	checkForwardCase("K=3/S=2 overlap", 2, 3, 5, 5, 3, 2, 102u);
	checkForwardCase("K=2/S=1 overlap", 1, 2, 4, 5, 2, 1, 103u);

	printf("\n  ---- T16.2 global fast path ----\n");
	checkGlobalCase("8x8 plane", 2, 3, 8, 8, 104u);
	checkGlobalCase("32x32 plane (stem size)", 1, 4, 32, 32, 105u);

	printf("\n  ---- T16.3 backward ----\n");
	checkBackwardCase("K=2/S=2 no overlap", 2, 3, 4, 4, 2, 2, 106u);
	checkBackwardCase("K=3/S=2 overlap (atomic)", 2, 3, 5, 5, 3, 2, 107u);

	printf("\n  ---- T16.4 degenerate case ----\n");
	checkIdentityCase(108u);

	printf("\n  ---- T16.5 throughput (8x8x64, batch 64, GPU must be idle) ----\n");
	benchmark();

	return g_fails;
}
