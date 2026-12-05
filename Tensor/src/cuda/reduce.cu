#include "cuda_utils.h"
#include <stdexcept>


// block + shared

// split K

struct SumF {
	__device__ __forceinline__ float operator()(float a, float b) const { return a + b; }
};

struct MaxF {
	__device__ __forceinline__ float operator()(float a, float b) const { return max(a, b); }
};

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