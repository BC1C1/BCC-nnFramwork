#include "cuda_utils.h"
#include <stdexcept>
// all ptr is in gpu
// operator never malloc. Temporary assignments don't count
// default is out place, unless has "in place" suffix
// if is out place, result will fill to final operand
// if is in place, result will fill to first operand
// the operands only include matrices

// utils, maybe can in cuda_utils.h
__device__ __forceinline__ long fdiv_floor(long a, long b) {
	// b > 0，返回 floor(a/b)
	long q = a / b;
	if (a % b != 0 && a < 0) --q;
	return q;
}
__device__ __forceinline__ long cdiv(long a, long b) {
	// b > 0，返回 ceil(a/b)
	return -fdiv_floor(-a, b);
}

// gather kernel
__global__ void gatherKernel(const float* __restrict__ src, float* __restrict__ dst, size_t offset, int rank,
	std::array<size_t, MAX_RANK> shape, std::array<size_t, MAX_RANK> stride, size_t numel) {
	size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= numel) return;
	size_t phys = offset;
	size_t rem = idx;
	for (int i = rank - 1; i >= 0; --i) {
		int d = rem % shape[i];
		rem /= shape[i];
		phys += static_cast<size_t>(d) * stride[i];
	}
	dst[idx] = src[phys];
}

extern "C" void launchGather(const float* src, float* dst, size_t offset, int rank,
	std::array<size_t, MAX_RANK> shape, std::array<size_t, MAX_RANK> stride, size_t numel) {
	if (numel == 0) return;
	unsigned int threads = 256;
	unsigned int blocks = (numel + threads - 1) / threads;
	gatherKernel<<<blocks, threads, 0, getStream()>>>(src, dst, offset, rank, shape, stride, numel);
}

// fill kernel
__global__ void fillInPlaceKernel(float* g, size_t n, float value) {
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	g[i] = value;
}

extern "C" void launchFillInplace(float* g, size_t n, float value) {
	if (n == 0) return;   // grid=0 的 launch 会被 CUDA 拒绝，而 launch 不返回错误码 → 静默不执行
	unsigned int threads = 256;
	unsigned int blocks = (n + threads - 1) / threads;
	fillInPlaceKernel<<<blocks, threads, 0, getStream()>>>(g, n, value);
}

//// add kernel
//__global__ void addKernel(float* __restrict__ ga, float* __restrict__ gb, float* __restrict__ gc, size_t n) {
//	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//	if (i >= n) return;
//	gc[i] = ga[i] + gb[i];
//}
//
//extern "C" void launchAdd(float* ga, float* gb, float* gc, size_t n) {
//	unsigned int threads = 256;
//	unsigned int blocks = (threads + n - 1) / threads;
//	addKernel << <blocks, threads, 0, getStream() >> > (ga, gb, gc, n);
//}
//
//// add in place kernel
//__global__ void addInPlaceKernel(float* __restrict__ ga, float* __restrict__ gb, size_t M, size_t N) {
//	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
//	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
//	if (i >= M || j >= N) return;
//	ga[i * N + j] += gb[i * N + j];
//}
//
//extern "C" void launchAddInPlace(float* ga, float* gb, size_t M, size_t N) {
//	dim3 threads = { 16, 16 };
//	dim3 blocks = {
//		static_cast<unsigned int>((threads.x + N - 1) / threads.x),
//		static_cast<unsigned int>((threads.y + M - 1) / threads.y)
//	};
//	addInPlaceKernel << <blocks, threads, 0, getStream() >> > (ga, gb, M, N);
//}
//
//// add in place 1d kernel
//__global__ void addInPlace1DKernel(float* __restrict__ ga, float* __restrict__ gb, size_t n) {
//	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//	if (i >= n) return;
//	ga[i] += gb[i];
//}
//
//extern "C" void launchAddInPlace1D(float* ga, float* gb, size_t n) {
//	if (n == 0) return;
//	unsigned int threads = 256;
//	unsigned int blocks = (n + threads - 1) / threads;
//	addInPlace1DKernel << <blocks, threads, 0, getStream() >> > (ga, gb, n);
//}
//
//// add 2d broadcast kernel
//__global__ void add2dBroadcastKernel(float* __restrict__ ga, float* __restrict__ gb, float* __restrict__ gc,
//	size_t M, size_t N, int as0, int as1, int bs0, int bs1) {
//	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
//	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
//	if (i >= M || j >= N) return;
//	gc[i * N + j] = ga[i * as0 + j * as1] + gb[i * bs0 + j * bs1];
//}
//
//extern "C" void launchAdd2dBroadcast(float* ga, float* gb, float* gc, size_t M, size_t N,
//	int as0, int as1, int bs0, int bs1) {
//	dim3 threads = { 16, 16 };
//	dim3 blocks = {
//		static_cast<unsigned int>((threads.x + N - 1) / threads.x),
//		static_cast<unsigned int>((threads.y + M - 1) / threads.y)
//	};
//	add2dBroadcastKernel << <blocks, threads, 0, getStream() >> > (ga, gb, gc, M, N, as0, as1, bs0, bs1);
//}
//
//// sub 2d broadcast kernel
//__global__ void sub2dBroadcastKernel(float* __restrict__ ga, float* __restrict__ gb, float* __restrict__ gc,
//	size_t M, size_t N, int as0, int as1, int bs0, int bs1) {
//	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
//	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
//	if (i >= M || j >= N) return;
//	gc[i * N + j] = ga[i * as0 + j * as1] - gb[i * bs0 + j * bs1];
//}
//
//extern "C" void launchSub2dBroadcast(float* ga, float* gb, float* gc, size_t M, size_t N,
//	int as0, int as1, int bs0, int bs1) {
//	dim3 threads = { 16, 16 };
//	dim3 blocks = {
//		static_cast<unsigned int>((threads.x + N - 1) / threads.x),
//		static_cast<unsigned int>((threads.y + M - 1) / threads.y)
//	};
//	sub2dBroadcastKernel << <blocks, threads, 0, getStream() >> > (ga, gb, gc, M, N, as0, as1, bs0, bs1);
//}
//
//// add broadcast kernel
//__global__ void addBroadcastKernel(float* __restrict__ ga, float* __restrict__ gb, float* __restrict__ gc,
//	int rank, std::array<size_t, MAX_RANK> cs, std::array<size_t, MAX_RANK> as, std::array<size_t, MAX_RANK> bs, size_t total) {
//	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//	if (i >= total) return;
//	int aidx = 0, bidx = 0, r = i;
//	for (int k = 0; k < rank; k++) {
//		int s = cs[k];
//		int t = r / s;
//		r %= s;
//		aidx += t * as[k];
//		bidx += t * bs[k];
//	}
//	gc[i] = ga[aidx] + gb[bidx];
//}
//
//extern "C" void launchAddBroadcast(float* ga, float* gb, float* gc,
//	int rank, std::array<size_t, MAX_RANK> cs, std::array<size_t, MAX_RANK> as, std::array<size_t, MAX_RANK> bs, size_t total) {
//	unsigned int threads = 256;
//	unsigned int blocks = (threads + total - 1) / threads;
//	addBroadcastKernel << <blocks, threads, 0, getStream() >> > (ga, gb, gc, rank, cs, as, bs, total);
//}
//
//// sub broadcast kernel
//__global__ void subBroadcastKernel(float* __restrict__ ga, float* __restrict__ gb, float* __restrict__ gc,
//	int rank, std::array<size_t, MAX_RANK> cs, std::array<size_t, MAX_RANK> as, std::array<size_t, MAX_RANK> bs, size_t total) {
//	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//	if (i >= total) return;
//	int aidx = 0, bidx = 0, r = i;
//	for (int k = 0; k < rank; k++) {
//		int s = cs[k];
//		int t = r / s;
//		r %= s;
//		aidx += t * as[k];
//		bidx += t * bs[k];
//	}
//	gc[i] = ga[aidx] - gb[bidx];
//}
//
//extern "C" void launchSubBroadcast(float* ga, float* gb, float* gc,
//	int rank, std::array<size_t, MAX_RANK> cs, std::array<size_t, MAX_RANK> as, std::array<size_t, MAX_RANK> bs, size_t total) {
//	unsigned int threads = 256;
//	unsigned int blocks = (threads + total - 1) / threads;
//	subBroadcastKernel << <blocks, threads, 0, getStream() >> > (ga, gb, gc, rank, cs, as, bs, total);
//}
//
//// sub kernel
//__global__ void subKernel(float* __restrict__ ga, float* __restrict__ gb, float* __restrict__ gc, size_t n) {
//	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//	if (i >= n) return;
//	gc[i] = ga[i] - gb[i];
//}
//
//extern "C" void launchSub(float* ga, float* gb, float* gc, size_t n) {
//	unsigned int threads = 256;
//	unsigned int blocks = (threads + n - 1) / threads;
//	subKernel << <blocks, threads, 0, getStream() >> > (ga, gb, gc, n);
//}
//
//// sub in place kernel
//__global__ void subInPlaceKernel(float* __restrict__ ga, float* __restrict__ gb, size_t n) {
//	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//	if (i >= n) return;
//	ga[i] -= gb[i];
//}
//
//extern "C" void launchSubInPlace(float* ga, float* gb, size_t n) {
//	unsigned int threads = 256;
//	unsigned int blocks = (threads + n - 1) / threads;
//	subInPlaceKernel << <blocks, threads, 0, getStream() >> > (ga, gb, n);
//}

// scale mul kernel
__global__ void scaleMulKernel(float* __restrict__ ga, float* __restrict__ gb, size_t n, float value) {
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	gb[i] = ga[i] * value;
}

extern "C" void launchScaleMul(float* ga, float* gb, size_t n, float value) {
	unsigned int threads = 256;
	unsigned int blocks = (threads + n - 1) / threads;
	scaleMulKernel << <blocks, threads, 0, getStream() >> > (ga, gb, n, value);
}

// scale mul in place kernel
__global__ void scaleMulInPlaceKernel(float* g, size_t n, float value) {
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	g[i] *= value;
}

extern "C" void launchScaleMulInPlace(float* g, size_t n, float value) {
	unsigned int threads = 256;
	unsigned int blocks = (threads + n - 1) / threads;
	scaleMulInPlaceKernel << <blocks, threads, 0, getStream() >> > (g, n, value);
}

//// elementWise mul kernel
//__global__ void elementwiseMulKernel(float* __restrict__ ga, float* __restrict__ gb, float* __restrict__ gc, size_t n) {
//	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//	if (i >= n) return;
//	gc[i] = ga[i] * gb[i];
//}
//
//extern "C" void launchElementwiseMul(float* ga, float* gb, float* gc, size_t n) {
//	unsigned int threads = 256;
//	unsigned int blocks = (threads + n - 1) / threads;
//	elementwiseMulKernel << <blocks, threads, 0, getStream() >> > (ga, gb, gc, n);
//}
//
//// 2d elementwise mul with broadcast kernel
//__global__ void elementwiseMulWith2DBroadcastKernel(float* __restrict__ ga, float* __restrict__ gb, float* __restrict__ gc,
//	size_t M, size_t N, int as0, int as1, int bs0, int bs1) {
//	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
//	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
//	if (i >= M || j >= N) return;
//	gc[i * N + j] = ga[i * as0 + j * as1] * gb[i * bs0 + j * bs1];
//}
//
//extern "C" void launchElementwiseMul2DWithBroadcast(float* ga, float* gb, float* gc, size_t M, size_t N,
//	int as0, int as1, int bs0, int bs1) {
//	dim3 threads = { 16, 16 };
//	dim3 blocks = {
//		static_cast<unsigned int>((threads.x + N - 1) / threads.x),
//		static_cast<unsigned int>((threads.y + M - 1) / threads.y)
//	};
//	elementwiseMulWith2DBroadcastKernel << <blocks, threads, 0, getStream() >> > (ga, gb, gc, M, N, as0, as1, bs0, bs1);
//}
//
//// elementwise mul with broadcast kernel
//__global__ void elementwiseMulBroadcastKernel(float* __restrict__ ga, float* __restrict__ gb, float* __restrict__ gc,
//	int rank, std::array<size_t, MAX_RANK> cs, std::array<size_t, MAX_RANK> as, std::array<size_t, MAX_RANK> bs, size_t total) {
//	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//	if (i >= total) return;
//	int aidx = 0, bidx = 0, r = i;
//	for (int k = 0; k < rank; k++) {
//		int s = cs[k];
//		int t = r / s;
//		r %= s;
//		aidx += t * as[k];
//		bidx += t * bs[k];
//	}
//	gc[i] = ga[aidx] * gb[bidx];
//}
//
//extern "C" void launchElementwiseMulBroadcast(float* ga, float* gb, float* gc,
//	int rank, std::array<size_t, MAX_RANK> cs, std::array<size_t, MAX_RANK> as, std::array<size_t, MAX_RANK> bs, size_t total) {
//	unsigned int threads = 256;
//	unsigned int blocks = (threads + total - 1) / threads;
//	elementwiseMulBroadcastKernel << <blocks, threads, 0, getStream() >> > (ga, gb, gc, rank, cs, as, bs, total);
//}
//
//// elementwise mul in place kernel
//__global__ void elementwiseMulInPlaceKernel(float* __restrict__ ga, float* __restrict__ gb, size_t n) {
//	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
//	if (i >= n) return;
//	ga[i] *= gb[i];
//}
//
//extern "C" void launchElementwiseMulInPlace(float* ga, float* gb, size_t n) {
//	unsigned int threads = 256;
//	unsigned int blocks = (threads + n - 1) / threads;
//	elementwiseMulInPlaceKernel << <blocks, threads, 0, getStream() >> > (ga, gb, n);
//}

// matmul_nn kernel
__global__ void matmulNNKernel(const float* __restrict__ ga, const float* __restrict__ gb, float* __restrict__ gc,
	size_t M, size_t N, size_t K, const size_t BM, const size_t BN, const size_t BK) {
	assert(BK % 4 == 0);
	constexpr int reg_row = 2; constexpr int reg_col = 2; constexpr int reg_K = 4;
	constexpr int ret_size = reg_row * reg_col;
	constexpr int regA_size = reg_K * reg_row;
	constexpr int regB_size = reg_K * reg_col;
	extern __shared__ float smem[];
	float* blocka = smem, * blockb = smem + BM * BK;
	float regA[regA_size], regB[regB_size], ret[ret_size];
#pragma unroll
	for (int i = 0; i < ret_size; i++) {
		ret[i] = 0.0f;
	}
	auto TK = (K + BK - 1) / BK;
	unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
	unsigned int nthreads = blockDim.x * blockDim.y;
	for (int tk = 0; tk < TK; tk++) {
		for (int idx = tid; idx < BM * BK; idx += nthreads) {
			auto r = idx / BK + blockIdx.y * BM;
			auto c = idx % BK + BK * tk;
			blocka[idx] = (r < M && c < K) ? ga[r * K + c] : 0.0f;
		}
		for (int idx = tid; idx < BK * BN; idx += nthreads) {
			auto r = idx / BN + BK * tk;
			auto c = idx % BN + blockIdx.x * BN;
			blockb[idx] = (r < K && c < N) ? gb[r * N + c] : 0.0f;
		}
		__syncthreads();
		auto RK = (BK + reg_K - 1) / reg_K;
#pragma unroll
		for (int rk = 0; rk < RK; rk++) {
			// load to registers
#pragma unroll
			for (int ri = 0; ri < regA_size; ri++) {
				auto r = ri / reg_K + threadIdx.y * reg_row;
				auto c = ri % reg_K + rk * reg_K;
				regA[ri] = (r < BM && c < BK) ? blocka[r * BK + c] : 0.0f;
			}
#pragma unroll
			for (int rj = 0; rj < regB_size; rj++) {
				auto r = rj % reg_K + rk * reg_K;
				auto c = rj / reg_K + threadIdx.x * reg_col;
				regB[rj] = (r < BK && c < BN) ? blockb[r * BN + c] : 0.0f;
			}
			// calculate
#pragma unroll
			for (int ci = 0; ci < reg_row; ci++) {
#pragma unroll
				for (int cj = 0; cj < reg_col; cj++) {
#pragma unroll
					for (int k = 0; k < reg_K; k++) {
						ret[ci * reg_col + cj] += regA[ci * reg_K + k] * regB[cj * reg_K + k];
					}
				}
			}
		}
		__syncthreads();
	}
#pragma unroll
	for (int ci = 0; ci < reg_row; ci++)
#pragma unroll
		for (int cj = 0; cj < reg_col; cj++) {
			int row = blockIdx.y * BM + threadIdx.y * reg_row + ci;
			int col = blockIdx.x * BN + threadIdx.x * reg_col + cj;
			if (row < M && col < N)
				gc[row * N + col] = ret[ci * reg_col + cj];
		}
}

extern "C" void launchMatmulNN(const float* ga, const float* gb, float* gc, size_t M, size_t N, size_t K,
	size_t BM, size_t BN, size_t BK) {
	constexpr unsigned kRegRow = 2, kRegCol = 2;
	dim3 threads = { (unsigned)BN / kRegCol, (unsigned)BM / kRegRow };
	auto sharedSize = (BM * BK + BK * BN) * sizeof(float);
	dim3 blocks{ (unsigned)((N + BN - 1) / BN), (unsigned)((M + BM - 1) / BM) };
	matmulNNKernel << <blocks, threads, sharedSize, getStream() >> > (ga, gb, gc, M, N, K, BM, BN, BK);
}

extern "C" void launchBatchMatmulNN(const float* ga, const float* gb, float* gc, size_t M, size_t N,
	size_t K, size_t BM, size_t BN, size_t BK, size_t times) {
	for (int t = 0; t < times; t++) {
		launchMatmulNN(ga + t * M * K, gb + t * K * N, gc + t * M * N, M, N, K, BM, BN, BK);
	}
}

__global__ void matmulNTKernel(const float* __restrict__ ga, const float* __restrict__ gb, float* __restrict__ gc,
	size_t M, size_t N, size_t K) {
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= M || j >= N) return;
	// ga is (M, K), gb is (N, K), gc is (M, N)
	float value = 0;
	for (size_t k = 0; k < K; k++) {
		value += ga[i * K + k] * gb[j * K + k];
	}
	gc[i * N + j] = value;
}

extern "C" void launchMatmulNT(const float* ga, const float* gb, float* gc, size_t M, size_t N, size_t K) {
	dim3 threads = { 16, 16 };
	dim3 blocks = {
		static_cast<unsigned int>((threads.x + N - 1) / threads.x),
		static_cast<unsigned int>((threads.y + M - 1) / threads.y)
	};
	matmulNTKernel << <blocks, threads, 0, getStream() >> > (ga, gb, gc, M, N, K);
}

extern "C" void launchBatchMatmulNT(const float* ga, const float* gb, float* gc, size_t M, size_t N,
	size_t K, size_t times) {
	for (auto t = 0; t < times; t++) {
		launchMatmulNT(ga + t * M * K, gb + t * K * N, gc + t * M * N, M, N, K);
	}
}

// matmul_tn kernel
__global__ void matmulTNKernel(const float* __restrict__ ga, const float* __restrict__ gb, float* __restrict__ gc,
	size_t M, size_t N, size_t K) {
	// ga is (K, M), gb is (K, N), gc is (M, N)
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= M || j >= N) return;
	float value = 0;
	for (size_t k = 0; k < K; k++) {
		value += ga[k * M + i] * gb[k * N + j];
	}
	gc[i * N + j] = value;
}

extern "C" void launchMatmulTN(const float* ga, const float* gb, float* gc, size_t M, size_t N, size_t K) {
	dim3 threads = { 16, 16 };
	dim3 blocks = {
		static_cast<unsigned int>((threads.x + N - 1) / threads.x),
		static_cast<unsigned int>((threads.y + M - 1) / threads.y)
	};
	matmulTNKernel << <blocks, threads, 0, getStream() >> > (ga, gb, gc, M, N, K);
}

extern "C" void launchBatchMatmulTN(const float* ga, const float* gb, float* gc, size_t M, size_t N,
	size_t K, size_t times) {
	for (auto t = 0; t < times; t++) {
		launchMatmulTN(ga + t * M * K, gb + t * K * N, gc + t * M * N, M, N, K);
	}
}

template<int BM, int BN, int BK>
__global__ void matmulTNSplitKKernel(const float* __restrict__ ga,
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

extern "C" void launchMatmulTNSplitK(const float* ga, const float* gb, float* gc,
	int M, int N, int K, int splits)
{
	constexpr int BN = 64, BK = 32;
	auto stream = getStream();

	const int blocksXY = ((N + BN - 1) / BN) * 1;
	int S = std::max(1, (48 + blocksXY - 1) / blocksXY);
	S = std::min(S, splits);
	S = std::min(S, std::max(1, K / BK));

	cudaMemsetAsync(gc, 0, (size_t)M * (size_t)N * sizeof(float), stream);

	if (M <= 16) {
		dim3 th(BN / 4, 16 / 4), blk((N + BN - 1) / BN, 1, S);
		const size_t shm = (size_t)(BK * 16 + BK * (BN + 1)) * sizeof(float);
		matmulTNSplitKKernel<16, 64, 32> << <blk, th, shm, stream >> > (ga, gb, gc, M, N, K, S);
	}
	else if (M <= 32) {
		dim3 th(BN / 4, 32 / 4), blk((N + BN - 1) / BN, 1, S);
		const size_t shm = (size_t)(BK * 32 + BK * (BN + 1)) * sizeof(float);
		matmulTNSplitKKernel<32, 64, 32> << <blk, th, shm, stream >> > (ga, gb, gc, M, N, K, S);
	}
	else {
		dim3 th(BN / 4, 64 / 4), blk((N + BN - 1) / BN, (M + 63) / 64, S);
		const size_t shm = (size_t)(BK * 64 + BK * (BN + 1)) * sizeof(float);
		matmulTNSplitKKernel<64, 64, 32> << <blk, th, shm, stream >> > (ga, gb, gc, M, N, K, S);
	}
}

extern "C" void launchBatchMatmulTNSplitK(const float* ga, const float* gb, float* gc,
	size_t M, size_t N, size_t K, size_t splits, size_t times) {
	for (auto t = 0; t < times; t++) {
		launchMatmulTNSplitK(ga + t * M * K, gb + t * K * N, gc + t * M * N, M, N, K, splits);
	}
}

// better matmul_tn kernel
// BM/BN/BK 是编译期常量且必须是 2 的幂：除模全部退化成移位
namespace {
	constexpr int log2floor(size_t n) { return n <= 1 ? 0 : 1 + log2floor(n >> 1); }
}

template<size_t BM, size_t BN, size_t BK>
__global__ void matmulTNBetterKernel(float* __restrict__ ga, float* __restrict__ gb, float* __restrict__ gc,
	size_t M, size_t N, size_t K) {
	constexpr int reg_row = 4, reg_col = 4, reg_K = 4;
	constexpr int regA_size = reg_K * reg_row;
	constexpr int regB_size = reg_K * reg_col;
	constexpr int ret_size = reg_row * reg_col;
	constexpr size_t BN_PAD = BN + 1;
	constexpr int LOG2_BM = log2floor(BM);
	constexpr int LOG2_BN = log2floor(BN);
	constexpr size_t MASK_BM = BM - 1;
	constexpr size_t MASK_BN = BN - 1;

	extern __shared__ float smem[];
	float* blockA = smem;
	float* blockB = smem + BK * BM;

	float regA[regA_size], regB[regB_size];
	float ret[ret_size] = { 0.0f };

	const unsigned tid = threadIdx.y * blockDim.x + threadIdx.x;
	const unsigned nthreads = blockDim.x * blockDim.y;
	const size_t TK = (K + BK - 1) / BK;

	for (size_t tk = 0; tk < TK; tk++) {
		for (unsigned idx = tid; idx < BK * BM; idx += nthreads) {
			const size_t k = (idx >> LOG2_BM) + BK * tk;
			const size_t m = (idx & MASK_BM) + blockIdx.y * BM;
			blockA[idx] = (k < K && m < M) ? ga[k * M + m] : 0.0f;
		}
		for (unsigned idx = tid; idx < BK * BN; idx += nthreads) {
			const size_t r = idx >> LOG2_BN;
			const size_t c = idx & MASK_BN;
			const size_t k = r + BK * tk;
			const size_t n = c + blockIdx.x * BN;
			blockB[r * BN_PAD + c] = (k < K && n < N) ? gb[k * N + n] : 0.0f;
		}
		__syncthreads();

		constexpr int RK = (int)(BK / reg_K);
#pragma unroll
		for (int rk = 0; rk < RK; rk++) {
#pragma unroll
			for (int ri = 0; ri < regA_size; ri++) {
				const int k_idx = ri / reg_row + rk * reg_K;
				const int i_idx = ri % reg_row + threadIdx.y * reg_row;
				regA[ri] = blockA[k_idx * BM + i_idx];
			}
#pragma unroll
			for (int rj = 0; rj < regB_size; rj++) {
				const int k_idx = rj / reg_col + rk * reg_K;
				const int j_idx = rj % reg_col + threadIdx.x * reg_col;
				regB[rj] = blockB[k_idx * BN_PAD + j_idx];
			}
#pragma unroll
			for (int ci = 0; ci < reg_row; ci++) {
#pragma unroll
				for (int cj = 0; cj < reg_col; cj++) {
#pragma unroll
					for (int k = 0; k < reg_K; k++) {
						ret[ci * reg_col + cj] += regA[k * reg_row + ci] * regB[k * reg_col + cj];
					}
				}
			}
		}
		__syncthreads();
	}
#pragma unroll
	for (int ci = 0; ci < reg_row; ci++) {
#pragma unroll
		for (int cj = 0; cj < reg_col; cj++) {
			const size_t row = blockIdx.y * BM + threadIdx.y * reg_row + ci;
			const size_t col = blockIdx.x * BN + threadIdx.x * reg_col + cj;
			if (row < M && col < N) {
				gc[row * N + col] = ret[ci * reg_col + cj];
			}
		}
	}
}

extern "C" void launchMatmulTNBetter(float* ga, float* gb, float* gc,
	size_t M, size_t N, size_t K, size_t BM, size_t BN, size_t BK) {
	constexpr size_t cBM = 64, cBN = 64, cBK = 16;
	constexpr unsigned kRegRow = 4, kRegCol = 4;
	static_assert((cBM & (cBM - 1)) == 0 && (cBN & (cBN - 1)) == 0 && (cBK & (cBK - 1)) == 0,
		"matmulTNBetter: BM/BN/BK must be powers of two");

	if (BM != cBM || BN != cBN || BK != cBK)
		throw std::invalid_argument("matmulTNBetter: tile is fixed at (64,64,16) at compile time");

	constexpr size_t sharedSize = (cBK * cBM + cBK * (cBN + 1)) * sizeof(float);
	dim3 threads((unsigned)(cBN / kRegCol), (unsigned)(cBM / kRegRow));
	dim3 blocks((unsigned)((N + cBN - 1) / cBN), (unsigned)((M + cBM - 1) / cBM));
	matmulTNBetterKernel<cBM, cBN, cBK> << <blocks, threads, sharedSize, getStream() >> > (ga, gb, gc, M, N, K);
}

// sum rows kernel, get Column vector
__global__ void sumRowsKernel(float* __restrict__ ga, float* __restrict__ gb, size_t M, size_t N, float sclale) {
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= M) return;
	float value = 0;
	for (size_t j = 0; j < N; j++)
		value += ga[i * N + j];
	gb[i] = value;
}

extern "C" void launchSumRows(float* ga, float* gb, size_t M, size_t N, float scale) {
	unsigned int threads = 256;
	unsigned int blocks = (threads + M - 1) / threads;
	sumRowsKernel << <blocks, threads, 0, getStream() >> > (ga, gb, M, N, scale);
}

__global__ void sumRowsWarpKernel(const float* __restrict__ ga,
	float* __restrict__ gb,
	int M, int N, float scale)
{
	int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
	int lane = threadIdx.x & 31;
	if (warpId >= M) return;

	const float* row = ga + (size_t)warpId * N;
	float sum = 0.f;

	if ((N & 3) == 0) {
		const float4* r4 = reinterpret_cast<const float4*>(row);
		int n4 = N >> 2;
		for (int k = lane; k < n4; k += 32) {
			float4 v = r4[k];
			sum += v.x + v.y + v.z + v.w;
		}
	}
	else {
		for (int j = lane; j < N; j += 32)
			sum += row[j];
	}

#pragma unroll
	for (int off = 16; off > 0; off >>= 1)
		sum += __shfl_down_sync(0xffffffffu, sum, off);

	if (lane == 0) gb[warpId] = sum * scale;
}

extern "C" void launchSumRowsWrap(float* ga, float* gb, size_t M, size_t N, float scale) {
	const int BLOCK = 256;
	const int WARPS_PER_BLOCK = BLOCK / 32;
	int grid = (M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
	sumRowsWarpKernel << <grid, BLOCK, 0, getStream() >> > (ga, gb, M, N, scale);
}

// better sum cols
__global__ void sumColsKernel(float* __restrict__ ga, float* __restrict__ gb,
	size_t M, size_t N, size_t K) {
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	if (j >= N) return;

	size_t row0 = (size_t)i * K;
	if (row0 >= M) return;
	size_t row_end = row0 + K; if (row_end > M) row_end = M;

	float value = 0;
	for (size_t r = row0; r < row_end; r++)
		value += ga[r * N + j];

	atomicAdd(&gb[j], value);
}

extern "C" void launchSumCols(float* ga, float* gb, size_t M, size_t N, size_t K) {
	size_t M_new = (M + K - 1) / K;
	dim3 threads(64, 4);
	dim3 blocks(
		static_cast<unsigned>((N + threads.x - 1) / threads.x),
		static_cast<unsigned>((M_new + threads.y - 1) / threads.y)
	);
	cudaMemsetAsync(gb, 0, N * sizeof(float), getStream());
	sumColsKernel << <blocks, threads, 0, getStream() >> > (ga, gb, M, N, K);
}

// sum kernel
__global__ void sumKernel(float* g, size_t n, double* result) {
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	atomicAdd(result, g[i]);
}

extern "C" double launchSumKernel(float* g, size_t n) {
	double* result;
	cudaMallocAsync_throw(&result, sizeof(double));
	cudaMemset(result, 0.0, sizeof(double));
	unsigned int threads = 256;
	unsigned int blocks = (threads + n - 1) / threads;
	sumKernel << <blocks, threads, 0, getStream() >> > (g, n, result);
	double ret;
	cudaMemcpy(&ret, result, sizeof(double), cudaMemcpyDeviceToHost);
	cudaFreeAsync_throw(result);
	return ret;
}

// sum for axis kernel
__global__ void sumAxisNaiveKernel(
	const float* __restrict__ ga,
	float* __restrict__ gb,
	int axis, int L, int64_t out_nel,
	std::array<size_t, MAX_RANK> S, std::array<size_t, MAX_RANK> T, int ndim, float scale)
{
	int64_t tid = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
	if (tid >= out_nel) return;

	int out_dims[8]; int out_ndim = 0;
	for (int d = 0; d < ndim; ++d) if (d != axis) out_dims[out_ndim++] = S[d];

	int out_idx[8]; int64_t rem = tid;
	for (int d = out_ndim - 1; d >= 0; --d) {
		out_idx[d] = (int)(rem % out_dims[d]);
		rem /= out_dims[d];
	}
	int64_t base = 0; int p = 0;
	for (int d = 0; d < ndim; ++d) {
		if (d == axis) continue;
		base += (int64_t)out_idx[p++] * T[d];
	}

	const int64_t step = T[axis];
	float sum = 0.f;
	for (int k = 0; k < L; ++k) sum += ga[base + (int64_t)k * step];
	gb[tid] = sum * scale;
}

extern "C" void launchSumAxis(const float* ga, float* gb, int axis, int L, int64_t out_nel,
	std::array<size_t, MAX_RANK> S, std::array<size_t, MAX_RANK> T, int rank, float scale = 1.0f)
{
	const int threads = 256;
	const int64_t blocks = (out_nel + threads - 1) / threads;
	sumAxisNaiveKernel << <blocks, threads, 0, getStream() >> > (
		ga, gb, axis, L, out_nel, S, T, rank, scale);
}

// im2col kernel
__global__ void im2colKernel(float* __restrict__ ga, float* __restrict__ gb,
	size_t N, size_t C, size_t H, size_t W, size_t OH, size_t OW,
	size_t ksize, size_t stride, size_t padding) {
	// ga is (N, (C H W)), gb is ((N OH OW), (C K K))
	unsigned int n = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || i >= OH * OW || c >= C) return;
	size_t oh = i / OW;
	size_t ow = i % OW;
	size_t headh = oh * stride;
	size_t headw = ow * stride;
	size_t k2 = ksize * ksize;
	size_t Ck2 = k2 * C;
	size_t OWCk2 = Ck2 * OW;
	size_t OHOWCk2 = OWCk2 * OH;
	size_t HW = H * W;
	size_t CHW = HW * C;
	for (size_t h = 0; h < ksize; h++) {
		size_t curh = headh + h;
		size_t th = curh - padding;
		for (size_t w = 0; w < ksize; w++) {
			size_t curw = headw + w;
			size_t tw = curw - padding;
			bool is_padding_area = (curh < padding || th >= H) || (curw < padding || tw >= W);
			size_t bidx = w + h * ksize + c * k2 + ow * Ck2 + oh * OWCk2 + n * OHOWCk2;
			gb[bidx] = is_padding_area ? 0.0f : ga[tw + th * W + c * HW + n * CHW];
		}
	}
}

extern "C" void launchIm2col(float* ga, float* gb, size_t N, size_t C, size_t H, size_t W, size_t OH, size_t OW,
	size_t ksize, size_t stride, size_t padding) {
	dim3 threads = { 4, 16, 4 };
	dim3 blocks = {
		static_cast<unsigned int>((threads.x + C - 1) / threads.x),
		static_cast<unsigned int>((threads.y + OH * OW - 1) / threads.y),
		static_cast<unsigned int>((threads.z + N - 1) / threads.z)
	};
	im2colKernel << <blocks, threads, 0, getStream() >> > (ga, gb, N, C, H, W, OH, OW, ksize, stride, padding);
}

// col2im kernel: gb must be zero matrix
__global__ void col2imKernel(float* __restrict__ ga, float* __restrict__ gb,
	size_t N, size_t C, size_t H, size_t W, size_t OH, size_t OW,
	size_t ksize, size_t stride, size_t padding) {
	// ga is ((N OH OW), (C K K)), gb is (N, (C H W))
	unsigned int n = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || i >= OH * OW || c >= C) return;
	size_t oh = i / OW;
	size_t ow = i % OW;
	size_t headh = oh * stride;
	size_t headw = ow * stride;
	size_t k2 = ksize * ksize;
	size_t Ck2 = k2 * C;
	size_t OWCk2 = Ck2 * OW;
	size_t OHOWCk2 = OWCk2 * OH;
	size_t HW = H * W;
	size_t CHW = HW * C;
	for (size_t h = 0; h < ksize; h++) {
		size_t curh = headh + h;
		size_t th = curh - padding;
		for (size_t w = 0; w < ksize; w++) {
			size_t curw = headw + w;
			size_t tw = curw - padding;
			bool is_padding_area = (curh < padding || th >= H) || (curw < padding || tw >= W);
			size_t aidx = w + h * ksize + c * k2 + ow * Ck2 + oh * OWCk2 + n * OHOWCk2;
			auto value = is_padding_area ? 0.0f : ga[aidx];
			auto stw = is_padding_area ? 0 : tw;
			auto sth = is_padding_area ? 0 : th;
			atomicAdd(&gb[stw + sth * W + c * HW + n * CHW], value);
		}
	}
}

extern "C" void launchCol2im(float* ga, float* gb, size_t N, size_t C, size_t H, size_t W, size_t OH, size_t OW,
	size_t ksize, size_t stride, size_t padding) {
	dim3 threads = { 4, 16, 4 };
	dim3 blocks = {
		static_cast<unsigned int>((threads.x + C - 1) / threads.x),
		static_cast<unsigned int>((threads.y + OH * OW - 1) / threads.y),
		static_cast<unsigned int>((threads.z + N - 1) / threads.z)
	};
	col2imKernel<<<blocks, threads, 0, getStream()>>>(ga, gb, N, C, H, W, OH, OW, ksize, stride, padding);
}

// slice rows by index
__global__ void sliceRowsByIndex(float* __restrict__ ga, float* __restrict__ gb,
	size_t count, size_t N, const size_t* index) {
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= count || j >= N) return;
	// ga is (M, N), gb is (count, N)
	gb[i * N + j] = ga[index[i] * N + j];
}

extern "C" void launchSliceRowsByIndex(float* ga, float* gb, size_t M, size_t N, size_t count, const size_t* idx) {
	dim3 threads = { 16, 16 };
	size_t tc = min(count, M);
	unsigned int bx = static_cast<unsigned int>((threads.x + N - 1) / threads.x);
	unsigned int by = static_cast<unsigned int>((threads.y + tc - 1) / threads.y);
	dim3 blocks{ bx, by };
	sliceRowsByIndex<<<blocks, threads, 0, getStream()>>>(ga, gb, tc, N, idx);
}

// random
extern "C" void launchFillNormal(float* dst, size_t n, float mean, float scale) {
	if (n == 0) return;
	auto gen = getRandnGenerator();
	if (n % 2 == 0) {
		curandGenerateNormal(gen, dst, n, mean, scale);
	}
	else {
		static float* tmp = nullptr;
		static size_t tmp_cap = 0;
		size_t need = n + 1;
		if (need > tmp_cap) {
			if (tmp) cudaFreeAsync_throw(tmp);
			cudaMallocAsync_throw(&tmp, need * sizeof(float));
			tmp_cap = need;
		}
		curandGenerateNormal(gen, tmp, need, mean, scale);
		cudaMemcpyAsync(dst, tmp, n * sizeof(float), cudaMemcpyDeviceToDevice, getStream());
	}
}

extern "C" void launchFillUniform(float* dst, size_t n) {
	if (n == 0) return;
	auto gen = getRandnGenerator();
	curandGenerateUniform(gen, dst, n);
}

// mask with scale kernel
__global__ void maskWithScaleInplaceKernel(float* in, float scale, size_t L_q, size_t L_k, size_t batchDim)
{
	// in is (batchdim, Lq, Lk) maybe it is (B H Lq Lk) but it is contiguous so can view to (batchdim, Lq, Lk)
	// L is big, batchDim = H * B, like 32 * 8 or smaller, L like 2048, 4096
	unsigned int b = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned int q = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= batchDim || q >= L_q || k >= L_k) return;
	auto idx = b * L_q * L_k + q * L_k + k;
	in[idx] = q >= k ? in[idx] * scale : neg_inf;
}

extern "C" void launchMaskWithScaleInplace(float* in, float scale, size_t lq, size_t lk, size_t batchDim)
{
	dim3 threads{ 8, 8, 4 };
	auto dx = static_cast<unsigned int>((threads.x + lk - 1) / threads.x);
	auto dy = static_cast<unsigned int>((threads.y + lq - 1) / threads.y);
	auto dz = static_cast<unsigned int>((threads.z + batchDim - 1) / threads.z);
	dim3 blocks = { dx, dy, dz };
	maskWithScaleInplaceKernel << <blocks, threads, 0, getStream() >> > (in, scale, lq, lk, batchDim);
}

// softmax in place
__global__ void softmaxInplaceKernel(float* in, size_t batchDim, size_t lk)
{
	unsigned int b = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= batchDim) return;
	float maxValue = in[b * lk];
	for (size_t i = 0; i < lk; i++) {
		maxValue = max(maxValue, in[b * lk + i]);
	}
	float e_s = 0;
	for (size_t i = 0; i < lk; i++) {
		e_s += exp(in[b * lk + i] - maxValue);
	}
	for (size_t i = 0; i < lk; i++) {
		in[b * lk + i] = exp(in[b * lk + i] - maxValue) / e_s;
	}
}

extern "C" void launchSoftmaxInplace(float* in, size_t batchDim, size_t lk)
{
	unsigned int threads = 256;
	unsigned int blocks = (threads + batchDim - 1) / threads;
	softmaxInplaceKernel << <blocks, threads, 0, getStream() >> > (in, batchDim, lk);
}

// shift kernel
__global__ void shiftImgKernel(float* __restrict__ ga, float* __restrict__ gb,
	size_t N, size_t C, size_t H, size_t W, const float* random_list, int maxShift) {
	unsigned int n = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned int h = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || h >= H || w >= W) return;
	const int dw = (int)(random_list[2 * n] * (2 * maxShift + 1)) - maxShift;
	const int dh = (int)(random_list[2 * n + 1] * (2 * maxShift + 1)) - maxShift;
	const int sh = (int)h - dh;
	const int sw = (int)w - dw;
	const bool valid = (sh >= 0 && sh < (int)H && sw >= 0 && sw < (int)W);
	for (size_t c = 0; c < C; c++)
		gb[n * H * W * C + c * H * W + h * W + w] = valid ? ga[n * H * W * C + c * H * W + sh * W + sw] : 0.0f;
}

extern "C" void launchShiftImg(float* ga, float* gb,
	size_t N, size_t C, size_t H, size_t W, const float* random_list, int maxShift) {
	dim3 threads = { 16, 4, 4 };
	unsigned int dx = static_cast<unsigned int>((threads.x + W - 1) / threads.x);
	unsigned int dy = static_cast<unsigned int>((threads.y + H - 1) / threads.y);
	unsigned int dz = static_cast<unsigned int>((threads.z + N - 1) / threads.z);
	dim3 blocks = { dx, dy, dz };
	shiftImgKernel << <blocks, threads, 0, getStream() >> > (ga, gb, N, C, H, W, random_list, maxShift);
}

// flip horizontally
__global__ void flipHorizontallyKernel(float* __restrict__ in, float* __restrict__ out, 
	size_t N, size_t C, size_t H, size_t W, bool* isFlip) {
	unsigned int n = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned int h = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int w = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || h >= H || w >= W) return;
	size_t HW = H * W;
	size_t CHW = C * HW;
	size_t base = n * CHW + h * W;
	for (size_t c = 0; c < C; c++) {
		size_t idx = base + c * HW;
		out[idx + w] = isFlip[n] ? in[idx + W - 1 - w] : in[idx + w];
	}
}

extern "C" void launchFlipHorizontally(float* in, float* out,
	size_t N, size_t C, size_t H, size_t W, bool* isFlip) {
	dim3 threads = { 16, 4, 4 };
	unsigned int dx = static_cast<unsigned int>((threads.x + W - 1) / threads.x);
	unsigned int dy = static_cast<unsigned int>((threads.y + H - 1) / threads.y);
	unsigned int dz = static_cast<unsigned int>((threads.z + N - 1) / threads.z);
	dim3 blocks = { dx, dy, dz };
	flipHorizontallyKernel << <blocks, threads, 0, getStream() >> > (in, out, N, C, H, W, isFlip);
}

// cutout
__global__ void cutoutKernel(float* img, size_t N, size_t C, size_t H, size_t W,
	const float* rnd, int L) {
	unsigned n = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned h = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || h >= H || w >= W) return;

	const int cx = (int)(rnd[n * 2] * W);
	const int cy = (int)(rnd[n * 2 + 1] * H);
	const int x0 = cx - L / 2, y0 = cy - L / 2;

	if (w < x0 || w >= x0 + L || h < y0 || h >= y0 + L) return;

	const size_t HW = H * W, CHW = C * HW;
	const size_t base = n * CHW + h * W;
	for (size_t c = 0; c < C; c++)
		img[base + c * HW + w] = 0.0f;
}

extern "C" void launchCutoutKernel(float* img, size_t N, size_t C, size_t H, size_t W,
	const float* fnd, int L) {
	dim3 threads = { 16, 4, 4 };
	unsigned int dx = static_cast<unsigned int>((threads.x + W - 1) / threads.x);
	unsigned int dy = static_cast<unsigned int>((threads.y + H - 1) / threads.y);
	unsigned int dz = static_cast<unsigned int>((threads.z + N - 1) / threads.z);
	dim3 blocks = { dx, dy, dz };
	cutoutKernel << <blocks, threads, 0, getStream() >> > (img, N, C, H, W, fnd, L);
}

__global__ void sumOneDimKernel(float* __restrict__ ga, float* __restrict__ gb, 
	size_t M, size_t C, float scale, size_t K)
{
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	if (i * K >= M || j >= C) return;
	float value = 0;
	for (int k = 0; k < K; k++) {
		auto base = i * K + k;
		bool f = base >= M;
		value += f ? 0.0f : ga[base * C + j];
	}
	atomicAdd(&gb[j], value * scale);
}

extern "C" void launchSumOneDim(float* ga, float* gb, size_t M, size_t C, float scale, size_t K)
{
	if (M == 0 || C == 0) return;
	size_t M_new = (M + K - 1) / K;
	dim3 threads(64, 4);
	dim3 blocks(
		static_cast<unsigned>((C + threads.x - 1) / threads.x),
		static_cast<unsigned>((M_new + threads.y - 1) / threads.y)
	);
	cudaMemsetAsync(gb, 0, C * sizeof(float), getStream());
	sumOneDimKernel << <blocks, threads, 0, getStream() >> > (ga, gb, M, C, scale, K);
}

__global__ void sumPowOneDimKernel(const float* __restrict__ ga, float* __restrict__ gb,
	size_t M, size_t C, float scale, size_t K)
{
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	if (i * K >= M || j >= C) return;
	float value = 0;
	for (int k = 0; k < K; k++) {
		auto base = i * K + k;
		bool f = base >= M;
		value += f ? 0.0f : ga[base * C + j] * ga[base * C + j];
	}
	atomicAdd(&gb[j], value * scale);
}

extern "C" void launchsumPowOneDim(float* ga, float* gb, size_t M, size_t C, float scale, size_t K)
{
	if (M == 0 || C == 0) return;
	size_t M_new = (M + K - 1) / K;
	dim3 threads(64, 4);
	dim3 blocks(
		static_cast<unsigned>((C + threads.x - 1) / threads.x),
		static_cast<unsigned>((M_new + threads.y - 1) / threads.y)
	);
	cudaMemsetAsync(gb, 0, C * sizeof(float), getStream());
	sumPowOneDimKernel << <blocks, threads, 0, getStream() >> > (ga, gb, M, C, scale, K);
}

__global__ void sumElementwiseMulOneDim(const float* __restrict__ ga, const float* __restrict__ gb,
	float* __restrict__ out, size_t M, size_t C,
	float scale, size_t K)
{
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	if (i * K >= M || j >= C) return;
	float value = 0;
	for (int k = 0; k < K; k++) {
		auto base = i * K + k;
		bool f = base >= M;
		value += f ? 0.0f : ga[base * C + j] * gb[base * C + j];
	}
	atomicAdd(&out[j], value * scale);
}

extern "C" void launchSumElementwiseMulOneDim(float* ga, float* gb, float* out, size_t M, size_t C,
	float scale, size_t K)
{
	if (M == 0 || C == 0) return;
	size_t M_new = (M + K - 1) / K;
	dim3 threads(64, 4);
	dim3 blocks(
		static_cast<unsigned>((C + threads.x - 1) / threads.x),
		static_cast<unsigned>((M_new + threads.y - 1) / threads.y)
	);
	cudaMemsetAsync(out, 0, C * sizeof(float), getStream());
	sumElementwiseMulOneDim << <blocks, threads, 0, getStream() >> > (ga, gb, out, M, C, scale, K);
}

__global__ void bnBackwardKernel(const float* __restrict__ grad, const float* __restrict__ gamma, 
	const float* __restrict__ xhat, const float* __restrict__ var, 
	const float* __restrict__ dxhat_mean, const float* __restrict__ dxhat_xhat_mean, 
	float* __restrict__ dx, float eps, size_t M, size_t C, size_t K)
{
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	if (i * K >= M || j >= C) return;
	auto d1 = dxhat_mean[j];
	auto scale = rsqrtf(var[j] + eps);
	for (int k = 0; k < K; k++) {
		auto base = i * K + k;
		if (base >= M) return;
		auto idx = base * C + j;
		auto dxhat = grad[idx] * gamma[j];
		auto d2 = xhat[idx] * dxhat_xhat_mean[j];
		dx[idx] = scale * (dxhat - d1 - d2);
	}
}

extern "C" void launchBNBackward(const float* grad, const float* gamma, const float* xhat,
	const float* var, const float* xhat_mean, const float* dxhat_xhat_mean, float* dx,
	float eps, size_t M, size_t C, size_t K)
{
	if (M == 0 || C == 0) return;
	size_t M_new = (M + K - 1) / K;
	dim3 threads(64, 4);
	dim3 blocks(
		static_cast<unsigned>((C + threads.x - 1) / threads.x),
		static_cast<unsigned>((M_new + threads.y - 1) / threads.y)
	);
	bnBackwardKernel << <blocks, threads, 0, getStream() >> > (grad, gamma, xhat, var, xhat_mean,
		dxhat_xhat_mean, dx, eps, M, C, K);
}

__global__ void sigmaOneDimKernel(float* __restrict__ ga, float* __restrict__ gb,
	float* __restrict__ miu,
	size_t M, size_t C, float scale, size_t K)
{
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	if (i * K >= M || j >= C) return;
	float value = 0;
	for (int k = 0; k < K; k++) {
		auto base = i * K + k;
		bool f = base >= M;
		value += f ? 0.0f : (ga[base * C + j] - miu[j]) * (ga[base * C + j] - miu[j]);
	}
	atomicAdd(&gb[j], value * scale);
} // 这样不用减

extern "C" void launchSigmaOneDim(float* ga, float* gb, float* miu, 
	size_t M, size_t C, float scale, size_t K)
{
	if (M == 0 || C == 0) return;
	size_t M_new = (M + K - 1) / K;
	dim3 threads(64, 4);
	dim3 blocks(
		static_cast<unsigned>((C + threads.x - 1) / threads.x),
		static_cast<unsigned>((M_new + threads.y - 1) / threads.y)
	);
	cudaMemsetAsync(gb, 0, C * sizeof(float), getStream());
	sigmaOneDimKernel << <blocks, threads, 0, getStream() >> > (ga, gb, miu, M, C, scale, K);
}

__global__ void bnOutKernel(const float* __restrict__ x, const float* __restrict__ miu,
	const float* __restrict__ var, float* __restrict__ out,
	const float* __restrict__ gamma, const float* __restrict__ beta, float eps,
	size_t M, size_t C, size_t K)
{
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	if (i * K >= M || j >= C) return;
	auto s = rsqrtf(var[j] + eps);
	for (int k = 0; k < K; k++) {
		auto base = i * K + k;
		if (base >= M) return;
		auto idx = base * C + j;
		auto value = (x[idx] - miu[j]) * s;
		out[idx] = gamma[j] * value + beta[j];
	}
}

extern "C" void launchBNOutKernel(float* x, float* miu, float* var, float* out,
	float* gamma, float* beta, float eps, size_t M, size_t C, size_t K) {
	if (M == 0 || C == 0) return;
	size_t M_new = (M + K - 1) / K;
	dim3 threads(64, 4);
	dim3 blocks(
		static_cast<unsigned>((C + threads.x - 1) / threads.x),
		static_cast<unsigned>((M_new + threads.y - 1) / threads.y)
	);
	bnOutKernel << <blocks, threads, 0, getStream() >> > (x, miu, var, out, gamma, beta,
		eps, M, C, K);
}

__global__ void bnOutAndCacheKernel(const float* __restrict__ x, const float* __restrict__ miu, 
	const float* __restrict__ var, float* __restrict__ out, float* __restrict__ cache,
	const float* __restrict__ gamma, const float* __restrict__ beta, float eps,
	size_t M, size_t C, size_t K)
{
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	if (i * K >= M || j >= C) return;
	auto s = rsqrtf(var[j] + eps);
	for (int k = 0; k < K; k++) {
		auto base = i * K + k;
		if (base >= M) return;
		auto idx = base * C + j;
		auto value = (x[idx] - miu[j]) * s;
		cache[idx] = value;
		out[idx] = gamma[j] * value + beta[j];
	}
}

extern "C" void launchBNOutAndCacheKernel(float* x, float* miu, float* var, float* out, float* cache,
	float* gamma, float* beta, float eps, size_t M, size_t C, size_t K) {
	if (M == 0 || C == 0) return;
	size_t M_new = (M + K - 1) / K;
	dim3 threads(64, 4);
	dim3 blocks(
		static_cast<unsigned>((C + threads.x - 1) / threads.x),
		static_cast<unsigned>((M_new + threads.y - 1) / threads.y)
	);
	bnOutAndCacheKernel << <blocks, threads, 0, getStream() >> > (x, miu, var, out, cache, gamma, beta,
		eps, M, C, K);
}

__global__ void updateRunningMiuAndVarKernel(const float* __restrict__ miu, const float* __restrict__ var,
	float* __restrict__ running_miu, float* __restrict__ running_var, float momentum, size_t M, size_t C) {
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (j >= C) return;
	float var_unbiased = (M > 1) ? var[j] * (float)M / (float)(M - 1) : var[j];
	running_var[j] = (1.0f - momentum) * running_var[j] + momentum * var_unbiased;
	running_miu[j] = (1.0f - momentum) * running_miu[j] + momentum * miu[j];
}

extern "C" void launchUpdateRunningMiuAndVar(float* miu, float* var,
	float* running_miu, float* running_var, float momoentum, size_t M, size_t C) {
	unsigned int threads = 256;
	unsigned int blocks = (threads + C - 1) / threads;
	updateRunningMiuAndVarKernel << <blocks, threads, 0, getStream() >> > (miu, var, running_miu, running_var,
		momoentum, M, C);
}


// linear forward kernel
__global__ void linearForwardKernel(float* __restrict__ x, float* __restrict__ W,
	float* __restrict__ b, float* __restrict__ result,
	size_t in_dim, size_t out_dim, size_t N) {
	// ga is (N, in), W is (out, in), b is (1, out), result is (N, out)
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= N || j >= out_dim) return;
	float value = 0;
	for (size_t k = 0; k < in_dim; k++) {
		value += x[i * in_dim + k] * W[j * in_dim + k];
	}
	value += b[j];
	result[i * out_dim + j] = value;
}

extern "C" void launchLinearForward(float* x, float* W, float* b, float* result,
	size_t in_dim, size_t out_dim, size_t N) {
	dim3 threads = { 16, 16 };
	unsigned int bx = static_cast<unsigned int>((threads.x + out_dim - 1) / threads.x);
	unsigned int by = static_cast<unsigned int>((threads.y + N - 1) / threads.y);
	dim3 blocks{ bx, by };
	linearForwardKernel << <blocks, threads, 0, getStream() >> > (x, W, b, result, in_dim, out_dim, N);
}

// ReLU forward kernel
__global__ void reLUForwardKernel(float* __restrict__ x, float* __restrict__ out, size_t N, size_t D) {
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= N || j >= D) return;
	out[i * D + j] = fmaxf(0.0f, x[i * D + j]);
}

extern "C" void launchReLUForward(float* x, float* out, size_t N, size_t D) {
	dim3 threads = { 16, 16 };
	dim3 blocks = {
		static_cast<unsigned int>((threads.x + D - 1) / threads.x),
		static_cast<unsigned int>((threads.y + N - 1) / threads.y)
	};
	reLUForwardKernel << <blocks, threads, 0, getStream() >> > (x, out, N, D);
}

__global__ void reLU1DForwardKernel(float* __restrict__ ga, float* __restrict__ gb, size_t n) {
	size_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	gb[i] = fmaxf(0.0f, ga[i]);
}

extern "C" void launchReLU1DForward(float* ga, float* gb, size_t n) {
	unsigned int threads = 256;
	unsigned int blocks = (threads + n - 1) / threads;
	reLU1DForwardKernel << <blocks, threads, 0, getStream() >> > (ga, gb, n);
}

// ReLU backward kernel
__global__ void reLUBackwardKernel(float* __restrict__ grad, float* __restrict__ cache,
	float* __restrict__ out, size_t N, size_t D) {
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= N || j >= D) return;
	out[i * D + j] = cache[i * D + j] == 0 ? 0 : grad[i * D + j];
}

extern "C" void launchReLUBackward(float* grad, float* cache, float* out, size_t N, size_t D) {
	dim3 threads = { 16, 16 };
	dim3 blocks = {
		static_cast<unsigned int>((threads.x + D - 1) / threads.x),
		static_cast<unsigned int>((threads.y + N - 1) / threads.y)
	};
	reLUBackwardKernel << <blocks, threads, 0, getStream() >> > (grad, cache, out, N, D);
}

__global__ void reLUBackward1DKernel(float* grad, float* cache, float* out, size_t n) {
	size_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	out[i] = cache[i] == 0 ? 0 : grad[i];
}

extern "C" void launchReLUBackward1D(float* grad, float* cache, float* out, size_t n) {
	unsigned int threads = 256;
	unsigned int blocks = (threads + n - 1) / threads;
	reLUBackward1DKernel << <blocks, threads, 0, getStream() >> > (grad, cache, out, n);
}

// conv2D forward gemm kernel
namespace c2d {
	constexpr int BM = 64;
	constexpr int BN = 64;
	constexpr int BK = 16;
	constexpr int TM = 4;
	constexpr int TN = 4;
	constexpr int PAD = 1;
	constexpr int NTHREADS = (BM / TM) * (BN / TN);   // 256
	constexpr int A_F4 = BM * BK / 4;             // 256
	constexpr int B_F4 = BN * BK / 4;             // 256
}

// C[M,O] = A[M,IKK] * W[O,IKK]^T   （TN GEMM）
// A:   [M][IKK] row-major，M = N*OH*OW
// W:   [O][IKK] row-major
// out: [N][O][OH*OW]
__global__ __launch_bounds__(c2d::NTHREADS)
void conv2DGemmTiledKernel(const float* __restrict__ A,
	const float* __restrict__ W,
	const float* __restrict__ bias,
	float* __restrict__ out,
	size_t M, size_t O, size_t IKK, size_t OHW)
{
	using namespace c2d;
	__shared__ float sA[BM][BK + PAD];
	__shared__ float sB[BN][BK + PAD];
	__shared__ float sOut[BN][BM + PAD];

	const int tx = threadIdx.x, ty = threadIdx.y;
	const int tid = ty * blockDim.x + tx;
	const size_t m0 = (size_t)blockIdx.y * BM;
	const size_t n0 = (size_t)blockIdx.x * BN;

	const bool aligned = (IKK & 3) == 0;

	float acc[TM][TN] = {};

	for (size_t k0 = 0; k0 < IKK; k0 += BK) {
		if (aligned) {
#pragma unroll
			for (int f = tid; f < A_F4; f += NTHREADS) {
				int m = f / (BK / 4), k4 = f % (BK / 4);
				size_t gm = m0 + m;
				float4 v = make_float4(0, 0, 0, 0);
				if (gm < M && (k0 + k4 * 4 + 3) < IKK)
					v = *reinterpret_cast<const float4*>(A + gm * IKK + k0 + k4 * 4);
				sA[m][k4 * 4 + 0] = v.x; sA[m][k4 * 4 + 1] = v.y;
				sA[m][k4 * 4 + 2] = v.z; sA[m][k4 * 4 + 3] = v.w;
			}
#pragma unroll
			for (int f = tid; f < B_F4; f += NTHREADS) {
				int n = f / (BK / 4), k4 = f % (BK / 4);
				size_t gn = n0 + n;
				float4 v = make_float4(0, 0, 0, 0);
				if (gn < O && (k0 + k4 * 4 + 3) < IKK)
					v = *reinterpret_cast<const float4*>(W + gn * IKK + k0 + k4 * 4);
				sB[n][k4 * 4 + 0] = v.x; sB[n][k4 * 4 + 1] = v.y;
				sB[n][k4 * 4 + 2] = v.z; sB[n][k4 * 4 + 3] = v.w;
			}
		}
		else {
#pragma unroll
			for (int f = tid; f < BM * BK; f += NTHREADS) {
				int m = f / BK, kk = f % BK;
				size_t gm = m0 + m, gk = k0 + kk;
				sA[m][kk] = (gm < M && gk < IKK) ? A[gm * IKK + gk] : 0.f;
			}
#pragma unroll
			for (int f = tid; f < BN * BK; f += NTHREADS) {
				int n = f / BK, kk = f % BK;
				size_t gn = n0 + n, gk = k0 + kk;
				sB[n][kk] = (gn < O && gk < IKK) ? W[gn * IKK + gk] : 0.f;
			}
		}
		__syncthreads();

#pragma unroll
		for (int k = 0; k < BK; ++k) {
			float ra[TM], rb[TN];
#pragma unroll
			for (int i = 0; i < TM; ++i) ra[i] = sA[ty * TM + i][k];
#pragma unroll
			for (int j = 0; j < TN; ++j) rb[j] = sB[tx * TN + j][k];
#pragma unroll
			for (int i = 0; i < TM; ++i)
#pragma unroll
				for (int j = 0; j < TN; ++j)
					acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
		}
		__syncthreads();
	}

#pragma unroll
	for (int j = 0; j < TN; ++j)
#pragma unroll
		for (int i = 0; i < TM; ++i)
			sOut[tx * TN + j][ty * TM + i] = acc[i][j];
	__syncthreads();

#pragma unroll
	for (int idx = tid; idx < BN * BM; idx += NTHREADS) {
		int o_local = idx / BM, m_local = idx % BM;
		size_t gm = m0 + m_local, go = n0 + o_local;
		if (gm < M && go < O) {
			size_t n = gm / OHW, is = gm % OHW;
			out[n * OHW * O + go * OHW + is] = sOut[o_local][m_local] + bias[go];
		}
	}
}

extern "C" void launchConv2DGemmKernel(float* A, float* W, float* bias, float* out,
	size_t N, size_t OH, size_t OW,
	size_t I, size_t O, size_t K)
{
	using namespace c2d;
	const size_t OHW = OH * OW;
	const size_t M = N * OHW;
	const size_t IKK = I * K * K;

	dim3 threads(BN / TN, BM / TM);   // (16, 16)
	dim3 blocks((unsigned)((O + BN - 1) / BN),
		(unsigned)((M + BM - 1) / BM));

	conv2DGemmTiledKernel << <blocks, threads, 0, getStream() >> > (
		A, W, bias, out, M, O, IKK, OHW);
}

// conv2D backward reshape kernel
__global__ void conv2DBackwardReshapeKernel(float* __restrict__ grad, float* __restrict__ dP,
	size_t N, size_t O, size_t OH, size_t OW) {
	// grad is (N (O OH OW)), dP is ((N OH OW) O)
	unsigned int n = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int o = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || o >= O || i >= OH * OW) return;
	dP[o + i * O + n * O * OH * OW] = grad[i + o * OH * OW + n * OH * OW * O];
}

extern "C" void launchConv2DBackwardReshape(float* grad, float* dP,
	size_t N, size_t O, size_t OH, size_t OW) {
	auto threads = dim3{ 4, 16, 4 };
	unsigned int dx = static_cast<unsigned int>((threads.x + O - 1) / threads.x);
	unsigned int dy = static_cast<unsigned int>((threads.y + OH * OW - 1) / threads.y);
	unsigned int dz = static_cast<unsigned int>((threads.z + N - 1) / threads.z);
	dim3 blocks = { dx, dy, dz };
	conv2DBackwardReshapeKernel << <blocks, threads, 0, getStream() >> > (grad, dP, N, O, OH, OW);
}

__global__ void avgPool2DForwardCountPadKernel(
	const float* __restrict__ x, float* __restrict__ out,
	size_t N, size_t C, size_t H, size_t W,
	size_t ksize, size_t stride, size_t OH, size_t OW,
	size_t padding, float one_over_k_2)
{
	unsigned int n = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned int c = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || c >= C || i >= OH * OW) return;
	size_t oh = i / OW;
	size_t ow = i % OW;
	const long headh = (long)oh * (long)stride - (long)padding;
	const long headw = (long)ow * (long)stride - (long)padding;
	const size_t base = (size_t)n * C * H * W + (size_t)c * H * W;
	float mvalue = 0.0f;
	for (size_t h = 0; h < ksize; ++h) {
		long curh = headh + (long)h;
		if (curh < 0 || curh >= (long)H) continue;
		for (size_t w = 0; w < ksize; ++w) {
			long curw = headw + (long)w;
			if (curw < 0 || curw >= (long)W) continue;
			mvalue += x[base + (size_t)curh * W + (size_t)curw];
		}
	}
	out[(size_t)n * C * OH * OW + (size_t)c * OH * OW + oh * OW + ow]
		= mvalue * one_over_k_2;
}

__global__ void avgPool2DForwardNotCountPadKernel(
	const float* __restrict__ x, float* __restrict__ out,
	size_t N, size_t C, size_t H, size_t W,
	size_t ksize, size_t stride, size_t OH, size_t OW,
	size_t padding)
{
	unsigned int n = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned int c = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || c >= C || i >= OH * OW) return;
	size_t oh = i / OW;
	size_t ow = i % OW;
	const long headh = (long)oh * (long)stride - (long)padding;
	const long headw = (long)ow * (long)stride - (long)padding;
	const size_t base = (size_t)n * C * H * W + (size_t)c * H * W;
	float mvalue = 0.0f;
	int cnt = 0;
	for (size_t h = 0; h < ksize; ++h) {
		long curh = headh + (long)h;
		if (curh < 0 || curh >= (long)H) continue;
		for (size_t w = 0; w < ksize; ++w) {
			long curw = headw + (long)w;
			if (curw < 0 || curw >= (long)W) continue;
			mvalue += x[base + (size_t)curh * W + (size_t)curw];
			++cnt;
		}
	}
	out[(size_t)n * C * OH * OW + (size_t)c * OH * OW + oh * OW + ow]
		= mvalue / cnt;
}

extern "C" void launchAvgPool2DForward(const float* x, float* out, size_t N, size_t C, size_t H, size_t W,
	size_t ksize, size_t stride, size_t padding, bool isCountPadding) {
	auto threads = dim3{ 32, 2, 4 };
	size_t OH = (H - ksize + 2 * padding) / stride + 1;
	size_t OW = (W - ksize + 2 * padding) / stride + 1;
	unsigned int dx = static_cast<unsigned int>((threads.x + OH * OW - 1) / threads.x);
	unsigned int dy = static_cast<unsigned int>((threads.y + C - 1) / threads.y);
	unsigned int dz = static_cast<unsigned int>((threads.z + N - 1) / threads.z);
	dim3 blocks = { dx, dy, dz };
	if (isCountPadding) {
		avgPool2DForwardCountPadKernel << <blocks, threads, 0, getStream() >> >
			(x, out, N, C, H, W, ksize, stride, OH, OW, padding, 1.0f / (ksize * ksize));
	}
	else {
		avgPool2DForwardNotCountPadKernel << <blocks, threads, 0, getStream() >> >
			(x, out, N, C, H, W, ksize, stride, OH, OW, padding);
	}
}

__global__ void avgPool2DBackwardCountPadKernel(
	const float* __restrict__ grad_out,
	float* __restrict__ grad_in,
	size_t N, size_t C, size_t H, size_t W,
	size_t ksize, size_t stride, size_t OH, size_t OW,
	size_t padding, float one_over_k_2)
{
	unsigned int n = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned int c = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || c >= C || i >= H * W) return;

	const long ih = (long)(i / W);
	const long iw = (long)(i % W);
	const long pad = (long)padding;
	const long s = (long)stride;
	const long k = (long)ksize;

	long oh_lo = cdiv(ih + pad - k + 1, s);
	long oh_hi = fdiv_floor(ih + pad, s);
	long ow_lo = cdiv(iw + pad - k + 1, s);
	long ow_hi = fdiv_floor(iw + pad, s);

	if (oh_lo < 0) oh_lo = 0;
	if (ow_lo < 0) ow_lo = 0;
	if (oh_hi >= (long)OH) oh_hi = (long)OH - 1;
	if (ow_hi >= (long)OW) ow_hi = (long)OW - 1;

	float g = 0.0f;
	if (oh_lo <= oh_hi && ow_lo <= ow_hi) {
		const size_t go_base = (size_t)n * C * OH * OW + (size_t)c * OH * OW;
		for (long oh = oh_lo; oh <= oh_hi; ++oh) {
			const size_t row = go_base + (size_t)oh * OW;
			for (long ow = ow_lo; ow <= ow_hi; ++ow) {
				g += grad_out[row + (size_t)ow];
			}
		}
	}
	grad_in[(size_t)n * C * H * W + (size_t)c * H * W
		+ (size_t)ih * W + (size_t)iw]
		= g * one_over_k_2;
}

__global__ void avgPool2DBackwardNotCountPadKernel(
	const float* __restrict__ grad_out,
	float* __restrict__ grad_in,
	size_t N, size_t C, size_t H, size_t W,
	size_t ksize, size_t stride, size_t OH, size_t OW,
	size_t padding)
{
	unsigned int n = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned int c = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || c >= C || i >= H * W) return;

	const long ih = (long)(i / W);
	const long iw = (long)(i % W);
	const long pad = (long)padding;
	const long s = (long)stride;
	const long k = (long)ksize;

	long oh_lo = cdiv(ih + pad - k + 1, s);
	long oh_hi = fdiv_floor(ih + pad, s);
	long ow_lo = cdiv(iw + pad - k + 1, s);
	long ow_hi = fdiv_floor(iw + pad, s);

	if (oh_lo < 0) oh_lo = 0;
	if (ow_lo < 0) ow_lo = 0;
	if (oh_hi >= (long)OH) oh_hi = (long)OH - 1;
	if (ow_hi >= (long)OW) ow_hi = (long)OW - 1;

	float g = 0.0f;
	if (oh_lo <= oh_hi && ow_lo <= ow_hi) {
		const size_t go_base = (size_t)n * C * OH * OW + (size_t)c * OH * OW;
		for (long oh = oh_lo; oh <= oh_hi; ++oh) {
			long hs = oh * s - pad;  if (hs < 0) hs = 0;
			long he = oh * s - pad + k; if (he > (long)H) he = (long)H;
			long cnt_h = he - hs;
			const size_t row = go_base + (size_t)oh * OW;
			for (long ow = ow_lo; ow <= ow_hi; ++ow) {
				long ws = ow * s - pad;  if (ws < 0) ws = 0;
				long we = ow * s - pad + k; if (we > (long)W) we = (long)W;
				long cnt_w = we - ws;
				g += grad_out[row + (size_t)ow] / (float)(cnt_h * cnt_w);
			}
		}
	}
	grad_in[(size_t)n * C * H * W + (size_t)c * H * W + (size_t)ih * W + (size_t)iw] = g;
}

extern "C" void launchAvgPool2DBackward(const float* grad, float* out, size_t N, size_t C, size_t H, size_t W,
	size_t ksize, size_t stride, size_t padding, bool isCountPadding) {
	auto threads = dim3{ 32, 2, 4 };
	size_t OH = (H - ksize + 2 * padding) / stride + 1;
	size_t OW = (W - ksize + 2 * padding) / stride + 1;
	unsigned int dx = static_cast<unsigned int>((threads.x + H * W - 1) / threads.x);
	unsigned int dy = static_cast<unsigned int>((threads.y + C - 1) / threads.y);
	unsigned int dz = static_cast<unsigned int>((threads.z + N - 1) / threads.z);
	dim3 blocks = { dx, dy, dz };
	if (isCountPadding) {
		avgPool2DBackwardCountPadKernel << <blocks, threads, 0, getStream() >> >
			(grad, out, N, C, H, W, ksize, stride, OH, OW, padding, 1.0f / (ksize * ksize));
	}
	else {
		avgPool2DBackwardNotCountPadKernel << <blocks, threads, 0, getStream() >> >
			(grad, out, N, C, H, W, ksize, stride, OH, OW, padding);
	}
}

// maxpool2D forward kernel
__global__ void maxPool2DForwardKernel(float* __restrict__ x, float* __restrict__ out,
	size_t N, size_t C, size_t H, size_t W,
	size_t ksize, size_t stride, size_t OH, size_t OW, size_t* maxIndex) {
	// ga is (N, (C, H, W)) 
	unsigned int n = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned int c = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || c >= C || i >= OH * OW) return;
	size_t oh = i / OW;
	size_t ow = i % OW;
	size_t headh = oh * stride;
	size_t headw = ow * stride;
	size_t maxIdx = headw + headh * W + c * H * W + n * H * W * C;
	float mvalue = x[maxIdx];
	for (size_t h = 0; h < ksize; h++) {
		for (size_t w = 0; w < ksize; w++) {
			size_t curh = headh + h;
			size_t curw = headw + w;
			size_t idx = curw + curh * W + c * H * W + n * H * W * C;
			if (x[idx] > mvalue) {
				maxIdx = idx;
				mvalue = x[idx];
			}
		}
	}
	out[ow + oh * OW + c * OH * OW + n * OH * OW * C] = mvalue;
	maxIndex[ow + oh * OW + c * OH * OW + n * C * OH * OW] = maxIdx;
}

extern "C" void launchMaxPool2DForward(float* x, float* out, size_t N, size_t C, size_t H, size_t W,
	size_t ksize, size_t stride, size_t* maxIndex) {
	auto threads = dim3{ 16, 4, 4 };
	size_t OH = (H - ksize) / stride + 1;
	size_t OW = (W - ksize) / stride + 1;
	unsigned int dx = static_cast<unsigned int>((threads.x + OH * OW - 1) / threads.x);
	unsigned int dy = static_cast<unsigned int>((threads.y + C - 1) / threads.y);
	unsigned int dz = static_cast<unsigned int>((threads.z + N - 1) / threads.z);
	dim3 blocks = { dx, dy, dz };
	maxPool2DForwardKernel << <blocks, threads, 0, getStream() >> > (x, out, N, C, H, W, ksize, stride, OH, OW, maxIndex);
}

// maxpool2D backward kernel: dx must be zero matrix
__global__ void maxPool2DBackwardKernel(float* __restrict__ grad, float* __restrict__ dx,
	size_t N, size_t C, size_t H, size_t W,
	size_t ksize, size_t stride, size_t OH, size_t OW, size_t* maxIndex) {
	// grad is (N, C, OH, OW), dx is (N, C, H, W)
	unsigned int n = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned int c = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= N || c >= C || i >= OH * OW) return;
	size_t oh = i / OW;
	size_t ow = i % OW;
	size_t idx = ow + oh * OW + c * OH * OW + n * C * OH * OW;
	atomicAdd(&dx[maxIndex[idx]], grad[idx]);
}

extern "C" void launchMaxPool2DBackward(float* grad, float* dX, size_t N, size_t C, size_t H, size_t W,
	size_t ksize, size_t stride, size_t* maxIndex) {
	auto threads = dim3{ 16, 4, 4 };
	size_t OH = (H - ksize) / stride + 1;
	size_t OW = (W - ksize) / stride + 1;
	unsigned int dx = static_cast<unsigned int>((threads.x + OH * OW - 1) / threads.x);
	unsigned int dy = static_cast<unsigned int>((threads.y + C - 1) / threads.y);
	unsigned int dz = static_cast<unsigned int>((threads.z + N - 1) / threads.z);
	dim3 blocks = { dx, dy, dz };
	maxPool2DBackwardKernel << <blocks, threads, 0, getStream() >> > (grad, dX, N, C, H, W, ksize, stride, OH, OW, maxIndex);
}

// embedding forward kernel
__global__ void embeddingForwardKernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ result,
	size_t B, size_t S, size_t D) {
	auto b = blockIdx.y * blockDim.y + threadIdx.y;
	auto s = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= B || s >= S) return;
	// ga is (B, S), w is (V, D)
	auto base = b * S * D + s * D;
	auto idx = (int)x[b * S + s];
	for (auto d = 0; d < D; d++) {
		result[base + d] = w[idx * D + d];
	}
}

extern "C" void launchEmbeddingForward(const float* x, const float* w, float* result, size_t B, size_t S,
	size_t D) {
	if (B <= 0 || S <= 0 || D <= 0) return;
	dim3 threads{ 128, 2 };
	dim3 blocks{
		static_cast<unsigned int>((threads.x + S - 1) / threads.x),
		static_cast<unsigned int>((threads.y + B - 1) / threads.y)
	};
	embeddingForwardKernel << <blocks, threads, 0, getStream() >> > (x, w, result, B, S, D);
}

// embedding backward kernel
__global__ void embeddingBackwardKernel(const float* __restrict__ grad, const float* __restrict__ x, 
	float* __restrict__ dw, size_t B, size_t S, size_t D) {
	unsigned int b = blockIdx.z * blockDim.z + threadIdx.z;
	unsigned int s = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= B || s >= S || d >= D) return;
	// dw is (V, D)
	auto idx = (int)x[b * S + s];
	atomicAdd(&dw[idx * D + d], grad[b * S * D + s * D + d]);
}

extern "C" void launchEmbeddingBackward(const float* grad, const float* x, float* dw, size_t B,
	size_t S, size_t D, size_t V) {
	if (B <= 0 || S <= 0 || D <= 0) return;
	auto threads = dim3{ 4, 32, 2 };
	unsigned int dx = static_cast<unsigned int>((threads.x + D - 1) / threads.x);
	unsigned int dy = static_cast<unsigned int>((threads.y + S - 1) / threads.y);
	unsigned int dz = static_cast<unsigned int>((threads.z + B - 1) / threads.z);
	dim3 blocks = { dx, dy, dz };
	cudaMemsetAsync(dw, 0, sizeof(float) * V * D, getStream());
	embeddingBackwardKernel << <blocks, threads, 0, getStream() >> > (grad, x, dw, B, S, D);
}

// MSE lossfunction forward kernel
__global__ void MSELossForwardKernel(float* __restrict__ pred, float* __restrict__ real,
	size_t M, size_t N, double* loss) {
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= M || j >= N) return;
	float value = (pred[i * N + j] - real[i * N + j]);
	value = value * value / (M * N);
	atomicAdd(loss, value);
}

extern "C" double launchMSELossForward(float* pred, float* real, size_t M, size_t N) {
	dim3 threads{ 16, 16 };
	dim3 blocks{
		static_cast<unsigned int>((threads.x + N - 1) / threads.x),
		static_cast<unsigned int>((threads.y + M - 1) / threads.y)
	};
	double* r;
	cudaMallocAsync_throw(&r, sizeof(double));
	cudaMemset(r, 0, sizeof(double));
	MSELossForwardKernel << <blocks, threads, 0, getStream() >> > (pred, real, M, N, r);
	double result;
	cudaMemcpy(&result, r, sizeof(double), cudaMemcpyDeviceToHost);
	cudaFreeAsync_throw(r);
	return result;
}

// MSE lossFunction backward kernel
__global__ void MSELossBackwardKernel(float* __restrict__ pred, float* __restrict__ real,
	float* __restrict__ out, size_t M, size_t N) {
	unsigned int i = blockIdx.y * blockDim.y + threadIdx.y;
	unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= M || j >= N) return;
	float value = (pred[i * N + j] - real[i * N + j]);
	out[i * N + j] = value * 2 / (M * N);
}

extern "C" void launchMSELossBackwardKernel(float* pred, float* real, float* out, size_t M, size_t N) {
	dim3 threads{ 16, 16 };
	dim3 blocks{
		static_cast<unsigned int>((threads.x + N - 1) / threads.x),
		static_cast<unsigned int>((threads.y + M - 1) / threads.y)
	};
	MSELossBackwardKernel << <blocks, threads, 0, getStream() >> > (pred, real, out, M, N);
}

// log-softmax kernel
__global__ void logSoftmaxKernel(float* __restrict__ input, float* __restrict__ cache,
	float* __restrict__ out, size_t M, size_t N) {
	unsigned int l = blockIdx.x * blockDim.x + threadIdx.x;
	if (l >= M) return;
	float maxValue = input[l * N];
	for (size_t i = 0; i < N; i++) {
		maxValue = max(maxValue, input[l * N + i]);
	}
	float e_s = 0;
	for (size_t i = 0; i < N; i++) {
		e_s += exp(input[l * N + i] - maxValue);
	}
	auto log_e_s = log(e_s);
	for (size_t i = 0; i < N; i++) {
		out[l * N + i] = (input[l * N + i] - maxValue - log_e_s);
		cache[l * N + i] = exp(input[l * N + i] - maxValue) / e_s;
	}
}

extern "C" void launchLogSoftmax(float* input, float* cache, float* out, size_t M, size_t N) {
	unsigned int threads = 256;
	unsigned int blocks = (threads + M - 1) / threads;
	logSoftmaxKernel << <blocks, threads, 0, getStream() >> > (input, cache, out, M, N);
}

__global__ void labelSmoothingKernel(const float* y, float* q, 
	size_t n, float eps_over_N, float one_minus_eps)
{
	size_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	q[i] = one_minus_eps * y[i] + eps_over_N;
}

extern "C" void launchLabelSmoothingKernel(const float* y, float* q, size_t n, float eps, size_t N) {
	unsigned int threads = 256;
	unsigned int blocks = (threads + n - 1) / threads;
	labelSmoothingKernel << <blocks, threads, 0, getStream() >> > (y, q, n, eps / N, 1 - eps);
}

// General update logic with momentum
__global__ void generalUpdateLogicWithMomentum(float* __restrict__ value,
	float* __restrict__ grad, float* __restrict__ velocity,
	size_t n, float learning_rate, float momentum) {
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	velocity[i] = velocity[i] * momentum + grad[i];
	value[i] -= velocity[i] * learning_rate;
}

extern "C" void launchGeneralUpdateWithMomentum(float* value, float* grad, float* velocity,
	size_t n, float learning_rate, float momentum) {
	unsigned int threads = 256;
	unsigned int blocks = (threads + n - 1) / threads;
	generalUpdateLogicWithMomentum << <blocks, threads, 0, getStream() >> > (value, grad, velocity, n, learning_rate, momentum);
}

// Adam update kernel
__global__ void adamUpdateKernel(float* w, float* g, float* m, float* v,
	size_t n, float lr, float b1, float b2, float y, int t, float inv_bc1, float inv_bc2) {
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	// 每个参数
	m[i] = b1 * m[i] + (1 - b1) * g[i];
	v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
	auto m_hat = m[i] * inv_bc1;
	auto v_hat = v[i] * inv_bc2;
	w[i] -= lr * m_hat * rsqrtf(v_hat + y);
}

extern "C" void launchAdamUpdateKernel(float* w, float* g, float* m, float* v, size_t n,
	float lr, float b1, float b2, float y, int t, float inv_bc1, float inv_bc2) {
	unsigned int threads = 256;
	unsigned int blocks = (n + threads - 1) / threads;
	adamUpdateKernel << <blocks, threads, 0, getStream() >> > (w, g, m, v, n, lr, b1, b2, y, t, inv_bc1, inv_bc2);
}

// AdamW update kernel
__global__ void adamWUpdateKernel(float* w, float* g, float* m, float* v,
	size_t n, float lr, float b1, float b2, float y, int t, float inv_bc1, float inv_bc2, float wd) {
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	// 每个参数
	m[i] = b1 * m[i] + (1 - b1) * g[i];
	v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
	auto m_hat = m[i] * inv_bc1;
	auto v_hat = v[i] * inv_bc2;
	w[i] = w[i] * (1 - lr * wd) - lr * m_hat / (sqrtf(v_hat) + y);
}

extern "C" void launchAdamWUpdateKernel(float* w, float* g, float* m, float* v, size_t n,
	float lr, float b1, float b2, float y, int t, float inv_bc1, float inv_bc2, float wd) {
	unsigned int threads = 256;
	unsigned int blocks = (n + threads - 1) / threads;
	adamWUpdateKernel << <blocks, threads, 0, getStream() >> > (w, g, m, v, n, lr, b1, b2, y, t, inv_bc1, inv_bc2, wd);
}

// one hot and 
__global__ void oneHotAndCompareKernel(float* __restrict__ result, float* __restrict__ real,
	size_t M, size_t N, bool* retVector) {
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= M) return;
	float cache = result[i * N];
	size_t pred_idx = 0;
	size_t real_idx = 0;
	for (size_t j = 0; j < N; j++) {
		bool ib = result[i * N + j] > cache;
		cache = max(cache, result[i * N + j]);
		pred_idx = ib ? j : pred_idx;
		real_idx = real[i * N + j] == 1 ? j : real_idx;
	}
	retVector[i] = real_idx == pred_idx;
}

extern "C" bool* launchOneHotAndCompare(float* result, float* real, size_t M, size_t N) {
	unsigned int threads = 256;
	unsigned int blocks = (threads + M - 1) / threads;
	bool* gret;
	cudaMallocAsync_throw(&gret, sizeof(bool) * M);
	oneHotAndCompareKernel << <blocks, threads, 0, getStream() >> > (result, real, M, N, gret);
	bool* retVector = new bool[M];
	cudaMemcpy(retVector, gret, sizeof(bool) * M, cudaMemcpyDeviceToHost);
	cudaFreeAsync_throw(gret);
	return retVector;
}

