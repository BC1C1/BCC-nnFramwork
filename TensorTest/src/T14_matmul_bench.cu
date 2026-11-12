// ============================================================================
//  T14_matmul_bench.cu —— TN 矩阵乘基准与 split-K 原型
//
//  TN 语义（和 launchMatmulTN 一致）：
//      ga (K, M)、gb (K, N)，计算 gc = gaᵀ · gb，gc (M, N)
//      即 gc[m,n] = Σ_k ga[k*M + m] * gb[k*N + n]
//
//  split-K 原型：把 K 切成 S 段，grid.z = S。每个 block 只累加自己那一段，
//  最后 atomicAdd 回 gc（启动前要清零）。
// ============================================================================

#include "T14_MatmulBench.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <functional>

#include "cuda_bridge.h"

namespace {

int g_fails = 0;

void ck(cudaError_t e, const char* what)
{
	if (e != cudaSuccess) {
		printf("  [FAIL] %s: %s\n", what, cudaGetErrorString(e));
		++g_fails;
		cudaGetLastError();     // 清掉 sticky 错误
	}
}

// ---------------------------------------------------------------- split-K 原型

template<int BM, int BN, int BK>
__global__ void tnSplitKKernel(const float* __restrict__ ga,
	const float* __restrict__ gb,
	float* __restrict__ gc,
	int M, int N, int K, int splits)
{
	const int n0 = blockIdx.x * BN;
	const int m0 = blockIdx.y * BM;

	// 把 K 均匀切成 splits 段；最后一段吃掉余数
	const int kBegin = (int)((long long)K * blockIdx.z / splits);
	const int kEnd = (int)((long long)K * (blockIdx.z + 1) / splits);
	if (kBegin >= kEnd) return;

	extern __shared__ float smem[];
	float* tileA = smem;                    // BK * BM
	float* tileB = smem + BK * BM;          // BK * (BN + 1)，+1 破 bank conflict

	const int tid = threadIdx.y * blockDim.x + threadIdx.x;
	const int nthreads = blockDim.x * blockDim.y;

	float acc[4][4] = {};

	for (int kk = kBegin; kk < kEnd; kk += BK) {
		for (int idx = tid; idx < BK * BM; idx += nthreads) {
			const int r = idx / BM;
			const int c = idx - r * BM;
			const int k = kk + r;
			const int m = m0 + c;
			tileA[idx] = (k < kEnd && m < M) ? ga[(long long)k * M + m] : 0.0f;
		}
		for (int idx = tid; idx < BK * BN; idx += nthreads) {
			const int r = idx / BN;
			const int c = idx - r * BN;
			const int k = kk + r;
			const int n = n0 + c;
			tileB[r * (BN + 1) + c] = (k < kEnd && n < N) ? gb[(long long)k * N + n] : 0.0f;
		}
		__syncthreads();

		constexpr int RK = BK / 4;
		for (int rk = 0; rk < RK; ++rk) {
			float ra[4][4], rb[4][4];
			for (int t = 0; t < 4; ++t) {
				for (int i = 0; i < 4; ++i)
					ra[t][i] = tileA[(rk * 4 + t) * BM + threadIdx.y * 4 + i];
				for (int j = 0; j < 4; ++j)
					rb[t][j] = tileB[(rk * 4 + t) * (BN + 1) + threadIdx.x * 4 + j];
			}
			for (int t = 0; t < 4; ++t)
				for (int i = 0; i < 4; ++i)
					for (int j = 0; j < 4; ++j)
						acc[i][j] += ra[t][i] * rb[t][j];
		}
		__syncthreads();
	}

	for (int i = 0; i < 4; ++i)
		for (int j = 0; j < 4; ++j) {
			const int m = m0 + threadIdx.y * 4 + i;
			const int n = n0 + threadIdx.x * 4 + j;
			if (m < M && n < N)
				atomicAdd(&gc[(long long)m * N + n], acc[i][j]);
		}
}

// 选 tile：BM 跟着 M 走（M 只有 16/32/64），BN/BK 固定 64/32。
// S 取到总 block 数 >= 48，让 24 个 SM 每个都能分到两个 block。
void launchSplitK(const float* ga, const float* gb, float* gc,
	int M, int N, int K, int splits, cudaStream_t stream)
{
	constexpr int BN = 64, BK = 32;

	const int blocksXY = ((N + BN - 1) / BN) * 1;   // BM 恰好覆盖 M，y 恒为 1
	int S = std::max(1, (48 + blocksXY - 1) / blocksXY);
	S = std::min(S, splits);
	S = std::min(S, std::max(1, K / BK));

	ck(cudaMemsetAsync(gc, 0, (size_t)M * (size_t)N * sizeof(float), stream), "memset gc");

	if (M <= 16) {
		dim3 th(BN / 4, 16 / 4), blk((N + BN - 1) / BN, 1, S);
		const size_t shm = (size_t)(BK * 16 + BK * (BN + 1)) * sizeof(float);
		tnSplitKKernel<16, 64, 32> << <blk, th, shm, stream >> > (ga, gb, gc, M, N, K, S);
	}
	else if (M <= 32) {
		dim3 th(BN / 4, 32 / 4), blk((N + BN - 1) / BN, 1, S);
		const size_t shm = (size_t)(BK * 32 + BK * (BN + 1)) * sizeof(float);
		tnSplitKKernel<32, 64, 32> << <blk, th, shm, stream >> > (ga, gb, gc, M, N, K, S);
	}
	else {
		dim3 th(BN / 4, 64 / 4), blk((N + BN - 1) / BN, (M + 63) / 64, S);
		const size_t shm = (size_t)(BK * 64 + BK * (BN + 1)) * sizeof(float);
		tnSplitKKernel<64, 64, 32> << <blk, th, shm, stream >> > (ga, gb, gc, M, N, K, S);
	}
	ck(cudaGetLastError(), "launch splitK");
}

// ------------------------------------------------------------------ 小工具

double benchMs(const std::function<void()>& fn, int warmup, int reps)
{
	for (int i = 0; i < warmup; ++i) fn();
	cudaDeviceSynchronize();

	cudaEvent_t a, b;
	ck(cudaEventCreate(&a), "event create");
	ck(cudaEventCreate(&b), "event create");
	cudaEventRecord(a);
	for (int i = 0; i < reps; ++i) fn();
	cudaEventRecord(b);
	cudaEventSynchronize(b);

	float ms = 0.0f;
	cudaEventElapsedTime(&ms, a, b);
	cudaEventDestroy(a);
	cudaEventDestroy(b);
	return ms / reps;
}

void fillRandom(std::vector<float>& v, unsigned seed)
{
	unsigned s = seed;
	for (auto& x : v) {
		s = s * 1664525u + 1013904223u;
		x = ((s >> 8) & 0xFFFF) / 65535.0f - 0.5f;
	}
}

// CPU 参考（double），只给很小的 shape 用
double cpuMaxErr(const std::vector<float>& ga, const std::vector<float>& gb,
	const std::vector<float>& gc, int M, int N, int K)
{
	double worst = 0.0;
	for (int m = 0; m < M; ++m) {
		for (int n = 0; n < N; ++n) {
			double acc = 0.0;
			for (int k = 0; k < K; ++k)
				acc += (double)ga[(size_t)k * M + m] * (double)gb[(size_t)k * N + n];
			worst = std::max(worst, std::fabs(acc - (double)gc[(size_t)m * N + n]));
		}
	}
	return worst;
}

} // namespace

// ============================================================================
//  入口
// ============================================================================
int tt14RunAll()
{
	g_fails = 0;

	int dev = 0;
	cudaDeviceProp prop{};
	if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
		printf("  [SKIP] 没有可用的 CUDA 设备\n");
		cudaGetLastError();
		return 0;
	}
	printf("  设备: %s, SM=%d, 显存=%.1f GB\n", prop.name, prop.multiProcessorCount,
		prop.totalGlobalMem / 1e9);
	const int nSM = prop.multiProcessorCount;

	// ---------------------------------------------------------- T14.1 正确性
	printf("\n[T14.1] split-K 原型正确性（对拍 naive，23x17x300 另对拍 CPU)\n");
	{
		struct Case { int M, N, K; };
		const Case cases[] = { {16, 144, 1024}, {32, 288, 512}, {64, 576, 256} };
		for (const auto& c : cases) {
			std::vector<float> ha((size_t)c.K * c.M), hb((size_t)c.K * c.N);
			fillRandom(ha, 1234u + c.M);
			fillRandom(hb, 5678u + c.N);

			float* ga = nullptr; float* gb = nullptr;
			float* gn = nullptr; float* gs = nullptr;
			ck(cudaMalloc(&ga, ha.size() * sizeof(float)), "malloc ga");
			ck(cudaMalloc(&gb, hb.size() * sizeof(float)), "malloc gb");
			ck(cudaMalloc(&gn, (size_t)c.M * c.N * sizeof(float)), "malloc gn");
			ck(cudaMalloc(&gs, (size_t)c.M * c.N * sizeof(float)), "malloc gs");
			ck(cudaMemcpy(ga, ha.data(), ha.size() * sizeof(float), cudaMemcpyHostToDevice), "copy ga");
			ck(cudaMemcpy(gb, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice), "copy gb");

			launchMatmulTN(ga, gb, gn, c.M, c.N, c.K);
			ck(cudaDeviceSynchronize(), "naive sync");

			launchSplitK(ga, gb, gs, c.M, c.N, c.K, 16, nullptr);
			ck(cudaDeviceSynchronize(), "splitk sync");

			std::vector<float> hn((size_t)c.M * c.N), hs((size_t)c.M * c.N);
			ck(cudaMemcpy(hn.data(), gn, hn.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy gn");
			ck(cudaMemcpy(hs.data(), gs, hs.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy gs");

			double worst = 0.0, scale = 0.0;
			for (size_t i = 0; i < hn.size(); ++i) {
				worst = std::max(worst, std::fabs((double)hn[i] - (double)hs[i]));
				scale = std::max(scale, std::fabs((double)hn[i]));
			}
			const double rel = worst / std::max(scale, 1e-12);
			printf("    %dx%dx%d  max|naive-splitK|=%.3e  rel=%.2e  %s\n",
				c.M, c.N, c.K, worst, rel, rel < 2e-5 ? "ok" : "FAIL");
			if (rel >= 2e-5) ++g_fails;

			cudaFree(ga); cudaFree(gb); cudaFree(gn); cudaFree(gs);
		}

		// 小 shape 对 CPU：确认两个 GPU 实现都不是"一起错"
		const int M = 23, N = 17, K = 300;
		std::vector<float> ha((size_t)K * M), hb((size_t)K * N);
		fillRandom(ha, 99u);
		fillRandom(hb, 77u);
		float* ga = nullptr; float* gb = nullptr; float* gn = nullptr;
		ck(cudaMalloc(&ga, ha.size() * sizeof(float)), "malloc");
		ck(cudaMalloc(&gb, hb.size() * sizeof(float)), "malloc");
		ck(cudaMalloc(&gn, (size_t)M * N * sizeof(float)), "malloc");
		ck(cudaMemcpy(ga, ha.data(), ha.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
		ck(cudaMemcpy(gb, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
		launchMatmulTN(ga, gb, gn, M, N, K);
		ck(cudaDeviceSynchronize(), "sync");
		std::vector<float> hn((size_t)M * N);
		ck(cudaMemcpy(hn.data(), gn, hn.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy");
		const double e = cpuMaxErr(ha, hb, hn, M, N, K);
		printf("    23x17x300 vs CPU  max|err|=%.3e  %s\n", e, e < 5e-3 ? "ok" : "FAIL");
		if (e >= 5e-3) ++g_fails;
		cudaFree(ga); cudaFree(gb); cudaFree(gn);
	}

	// ------------------------------------------------------------ T14.2 吞吐
	const char* only = std::getenv("TT14_CORRECT_ONLY");
	if (only && only[0] == '1') {
		printf("\n[T14.2] 跳过计时（TT14_CORRECT_ONLY=1)\n");
		return g_fails;
	}

	printf("\n[T14.2] 吞吐（GPU 空闲时才有意义；三列单位 ms / GMAC·s⁻¹）\n");
	printf("    %-14s %8s | %18s | %18s | %18s\n",
		"shape", "MAC", "naive", "tile64x64", "split-K");

	struct Shape { int M, N, K; const char* tag; };
	const Shape shapes[] = {
		{16, 144, 65536, "conv1 dW"},
		{32, 288, 16384, "conv2 dW"},
		{64, 576,  4096, "conv3 dW"},
		{64,  10,    64, "fc    dW"},
	};

	for (const auto& s : shapes) {
		const size_t mac = (size_t)s.M * s.N * s.K;
		std::vector<float> ha((size_t)s.K * s.M), hb((size_t)s.K * s.N);
		fillRandom(ha, 11u + s.M);
		fillRandom(hb, 22u + s.N);

		float* ga = nullptr; float* gb = nullptr;
		float* g1 = nullptr; float* g2 = nullptr; float* g3 = nullptr;
		ck(cudaMalloc(&ga, ha.size() * sizeof(float)), "malloc");
		ck(cudaMalloc(&gb, hb.size() * sizeof(float)), "malloc");
		ck(cudaMalloc(&g1, (size_t)s.M * s.N * sizeof(float)), "malloc");
		ck(cudaMalloc(&g2, (size_t)s.M * s.N * sizeof(float)), "malloc");
		ck(cudaMalloc(&g3, (size_t)s.M * s.N * sizeof(float)), "malloc");
		ck(cudaMemcpy(ga, ha.data(), ha.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
		ck(cudaMemcpy(gb, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");

		const int reps = mac > (size_t)1e8 ? 5 : 20;

		const double t1 = benchMs([&] { launchMatmulTN(ga, gb, g1, s.M, s.N, s.K); }, 2, reps);
		const double t2 = benchMs([&] {
			launchMatmulTNBetter(ga, gb, g2, s.M, s.N, s.K, 64, 64, 16);
			}, 2, reps);
		// split-K 的 S 由 launchSplitK 内部按 block 数选；这里只测最快的那档
		int bestS = 1;
		double t3 = 1e30;
		for (int S : {2, 4, 8, 16, 32}) {
			const double t = benchMs([&] { launchSplitK(ga, gb, g3, s.M, s.N, s.K, S, nullptr); }, 2, reps);
			if (t < t3) { t3 = t; bestS = S; }
		}
		const double gmac = (double)mac / 1e9;

		printf("    %-14s %8.1fM | %7.2f %10.2f | %7.2f %10.2f | %7.2f %7.2f(S=%d)\n",
			s.tag, mac / 1e6,
			t1, gmac / (t1 / 1000.0), t2, gmac / (t2 / 1000.0), t3, gmac / (t3 / 1000.0), bestS);

		cudaFree(ga); cudaFree(gb); cudaFree(g1); cudaFree(g2); cudaFree(g3);
	}

	printf("    (SM=%d; split-K 每档都重建了输出，计时含 memset)\n", nSM);
	return g_fails;
}
