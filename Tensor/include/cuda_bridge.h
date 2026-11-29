#pragma once
#include <cstddef>
#include <array>
#include "cuda_utils.h"
// ============================================================================
//  cuda_bridge.h 启动函数声明
// ============================================================================

extern "C" {
	void launchGather(const float* src, float* dst, size_t offset, int rank,
		std::array<size_t, MAX_RANK> shape, std::array<size_t, MAX_RANK> stride, size_t numel);
	void launchFillInplace(float* g, size_t n, float value);
	void launchAdd(float* ga, float* gb, float* gc, size_t n);
	void launchAddInPlace(float* ga, float* gb, size_t M, size_t N);
	void launchAddInPlace1D(float* ga, float* gb, size_t n);
	void launchAdd2dBroadcast(float* ga, float* gb, float* gc, size_t M, size_t N,
		int as0, int as1, int bs0, int bs1);
	void launchSub2dBroadcast(float* ga, float* gb, float* gc, size_t M, size_t N,
		int as0, int as1, int bs0, int bs1);
	void launchAddBroadcast(float* ga, float* gb, float* gc,
		int rank, std::array<size_t, MAX_RANK> cs, std::array<size_t, MAX_RANK> as, std::array<size_t, MAX_RANK> bs, size_t total);
	void launchSubBroadcast(float* ga, float* gb, float* gc,
		int rank, std::array<size_t, MAX_RANK> cs, std::array<size_t, MAX_RANK> as, std::array<size_t, MAX_RANK> bs, size_t total);
	void launchSub(float* ga, float* gb, float* gc, size_t n);
	void launchSubInPlace(float* ga, float* gb, size_t n);
	void launchScaleMul(float* ga, float* gb, size_t n, float value);
	void launchScaleMulInPlace(float* g, size_t n, float value);
	void launchElementwiseMul(float* ga, float* gb, float* gc, size_t n);
	void launchElementwiseMul2DWithBroadcast(float* ga, float* gb, float* gc, size_t M, size_t N,
		int as0, int as1, int bs0, int bs1);
	void launchElementwiseMulInPlace(float* ga, float* gb, size_t n);
	void launchElementwiseMulBroadcast(float* ga, float* gb, float* gc,
		int rank, std::array<size_t, MAX_RANK> cs, std::array<size_t, MAX_RANK> as, std::array<size_t, MAX_RANK> bs, size_t total);
	void launchMatmulNN(const float* ga, const float* gb, float* gc, size_t M, size_t N, size_t K,
		size_t BM, size_t BN, size_t BK);
	void launchBatchMatmulNN(const float* ga, const float* gb, float* gc, size_t M, size_t N,
		size_t K, size_t BM, size_t BN, size_t BK, size_t times);
	void launchMatmulNT(const float* ga, const float* gb, float* gc, size_t M, size_t N, size_t K);
	void launchBatchMatmulNT(const float* ga, const float* gb, float* gc, size_t M, size_t N,
		size_t K, size_t times);
	void launchMatmulTN(const float* ga, const float* gb, float* gc, size_t M, size_t N, size_t K);
	void launchBatchMatmulTN(const float* ga, const float* gb, float* gc, size_t M, size_t N,
		size_t K, size_t times);
	void launchMatmulTNSplitK(const float* ga, const float* gb, float* gc,
		int M, int N, int K, int splits);
	void launchBatchMatmulTNSplitK(const float* ga, const float* gb, float* gc,
		size_t M, size_t N, size_t K, size_t splits, size_t times);
	void launchMatmulTNBetter(float* ga, float* gb, float* gc,
		size_t M, size_t N, size_t K, size_t BM, size_t BN, size_t BK);
	void launchSumRows(float* ga, float* gb, size_t M, size_t N, float scale);
	void launchSumRowsWrap(float* ga, float* gb, size_t M, size_t N, float scale);
	void launchSumCols(float* ga, float* gb, size_t M, size_t N, size_t K);
	double launchSumKernel(float* g, size_t n);
	void launchIm2col(float* ga, float* gb, size_t N, size_t C, size_t H, size_t W, size_t OH, size_t OW,
		size_t ksize, size_t stride, size_t padding);
	void launchCol2im(float* ga, float* gb, size_t N, size_t C, size_t H, size_t W, size_t OH, size_t OW,
		size_t ksize, size_t stride, size_t padding);
	void launchSliceRowsByIndex(float* ga, float* gb, size_t M, size_t N, size_t count, const size_t* idx);
	void launchFillNormal(float* dst, size_t n, float mean, float scale);
	void launchFillUniform(float* dst, size_t n);
	void launchMaskWithScaleInplace(float* in, float scale, size_t lq, size_t lk, size_t batchDim);
	void launchSoftmaxInplace(float* in, size_t batchDim, size_t lk);
	void launchShiftImg(float* ga, float* gb,
		size_t N, size_t C, size_t H, size_t W, const float* random_list, int maxShift);
	void launchFlipHorizontally(float* in, float* out,
		size_t N, size_t C, size_t H, size_t W, bool* isFlip);
	void launchCutoutKernel(float* img, size_t N, size_t C, size_t H, size_t W,
		const float* fnd, int L);
	void launchSumOneDim(float* ga, float* gb, size_t M, size_t C, float scale, size_t K);
	void launchsumPowOneDim(float* ga, float* gb, size_t M, size_t C, float scale, size_t K);
	void launchSumElementwiseMulOneDim(float* ga, float* gb, float* out, size_t M, size_t C,
		float scale, size_t K);
	void launchBNBackward(const float* grad, const float* gamma, const float* xhat,
		const float* var, const float* xhat_mean, const float* xhat_2_mean, float* dx,
		float eps, size_t M, size_t C, size_t K);
	void launchSigmaOneDim(float* ga, float* gb, float* miu,
		size_t M, size_t C, float scale, size_t K);
	void launchBNOutKernel(float* x, float* miu, float* var, float* out,
		float* gamma, float* beta, float eps, size_t M, size_t C, size_t K);
	void launchBNOutAndCacheKernel(float* x, float* miu, float* var, float* out, float* cache,
		float* gamma, float* beta, float eps, size_t M, size_t C, size_t K);
	void launchUpdateRunningMiuAndVar(float* miu, float* var,
		float* running_miu, float* running_var, float momoentum, size_t M, size_t C);
	// kernel for layers
	void launchLinearForward(float* x, float* W, float* b, float* result,
		size_t in_dim, size_t out_dim, size_t N);
	void launchReLUForward(float* x, float* out, size_t N, size_t D);
	void launchReLU1DForward(float* ga, float* gb, size_t n);
	void launchReLUBackward(float* grad, float* cache, float* out, size_t N, size_t D);
	void launchReLUBackward1D(float* grad, float* cache, float* out, size_t n);
	void launchConv2DGemmKernel(float* A, float* kernel, float* bias, float* out,
		size_t N, size_t OH, size_t OW, size_t I, size_t O, size_t K);
	void launchConv2DBackwardReshape(float* grad, float* dP,
		size_t N, size_t O, size_t OH, size_t OW);
	void launchAvgPool2DBackward(const float* grad, float* out, size_t N, size_t C, size_t H, size_t W,
		size_t ksize, size_t stride, size_t padding, bool isCountPadding);
	void launchMaxPool2DForward(float* x, float* out, size_t N, size_t C, size_t H, size_t W,
		size_t ksize, size_t stride, size_t* maxIndex);
	void launchAvgPool2DForward(const float* x, float* out, size_t N, size_t C, size_t H, size_t W,
		size_t ksize, size_t stride, size_t padding, bool isCountPadding);
	void launchMaxPool2DBackward(float* grad, float* dX, size_t N, size_t C, size_t H, size_t W,
		size_t ksize, size_t stride, size_t* maxIndex);
	void launchEmbeddingForward(const float* x, const float* w, float* result, size_t B, size_t S,
		size_t D);
	void launchEmbeddingBackward(const float* grad, const float* x, float* dw, size_t B,
		size_t S, size_t D, size_t V);
	// kernel for lossfunction
	double launchMSELossForward(float* pred, float* real, size_t M, size_t N);
	void launchMSELossBackwardKernel(float* pred, float* real, float* out, size_t M, size_t N);
	void launchLogSoftmax(float* input, float* cache, float* out, size_t M, size_t N);
	void launchLabelSmoothingKernel(const float* y, float* q, size_t n, float eps, size_t N);
	// kernel for optimizer
	void launchGeneralUpdateWithMomentum(float* value, float* grad, float* velocity,
		size_t n, float learning_rate, float momentum);
	void launchAdamUpdateKernel(float* w, float* g, float* m, float* v, size_t n,
		float lr, float b1, float b2, float y, int t, float pow1, float pow2);
	void launchAdamWUpdateKernel(float* w, float* g, float* m, float* v, size_t n,
		float lr, float b1, float b2, float y, int t, float inv_bc1, float inv_bc2, float wd);
	bool* launchOneHotAndCompare(float* result, float* real, size_t M, size_t N); // 记得delete[]
}
