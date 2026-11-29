#pragma once
// ============================================================================
//  T3_Gather.h —— launchGather 的对拍
//
//  gather 是"把一个带 stride 的视图搬成连续布局"的通用手段，contiguous()
//  的非连续分支、以及将来所有视图操作最终都落到它身上。所以它值得单独测，
//  而且**现在就必须测**：Tensor 还没有 slice / transpose，`Tensor::contiguous()`
//  的非连续分支目前根本走不到，如果只测 Tensor 的公开接口，这条路径会一直
//  是盲区，直到某个更晚的功能踩上去才发现。
//
//  【参照实现是重写的】
//  和 MatrixTest 一样，参照实现不复用被测 kernel，而是按"row-major 下
//  下标 → 物理偏移"的定义重新算一遍：
//
//      phys = offset + Σ_i d_i * stride[i]
//
//  d_i 由线性下标反解（最后一维变得最快）。两边同时写错同一个公式的概率很低，
//  而只要任一边偏一点，第一个位置就会红。
//
//  【最容易错的地方】
//  - `phys += phys += ...` 这种双写，等价于 phys = 2*phys + d*stride。
//    它只在全零下标处偶然正确，所以恒等用例（T3.1）可能蒙混过关，
//    必须要有"跳着取"的用例。
//  - offset 传成字面量 0：带偏移的视图会从存储开头读。T3.3 专门撞它。
//
//  【测试清单】
//      T3.1  恒等       {2,3}  stride {3,1}  offset 0
//      T3.2  隔列取     {2,2}  stride {3,2}  offset 0
//      T3.3  带偏移     {2,2}  stride {3,1}  offset 1
//      T3.4  挑行       {2,3}  stride {6,1}  offset 0
//      T3.5  三维       {2,2,2} stride {12,4,1} offset 0
// ============================================================================

#include "TensorTestCommon.h"

namespace tt {

// ---------------------------------------------------------------------------
// 参照实现：按定义重算一遍，不碰被测 kernel
// ---------------------------------------------------------------------------
inline std::vector<float> refGather(const std::vector<float>& src, int rank,
                                    const std::array<size_t, 8>& shape,
                                    const std::array<size_t, 8>& stride,
                                    size_t offset, size_t numel)
{
    std::vector<float> out(numel);
    for (size_t idx = 0; idx < numel; ++idx) {
        size_t phys = offset;
        size_t rem = idx;
        for (int i = rank - 1; i >= 0; --i) {
            const int d = (int)(rem % (size_t)shape[i]);
            rem /= (size_t)shape[i];
            phys += (size_t)d * (size_t)stride[i];
        }
        out[idx] = (phys < src.size()) ? src[phys] : -1e30f;
    }
    return out;
}

// 跑一次 gather 并对拍。shape/stride 只给前 rank 个，arr8 负责补齐。
inline void gatherCase(const char* what,
                       const std::vector<float>& srcFlat, size_t srcNumel,
                       int rank, std::initializer_list<size_t> shape,
                       std::initializer_list<size_t> stride,
                       size_t offset, size_t numel)
{
    Tensor src((int)srcNumel);
    upload(src, srcFlat);
    if (!runAndCheck("upload gather src")) { T_CHECK(false, "%s: 上传失败", what); return; }

    Tensor dst((int)numel);
    upload(dst, std::vector<float>(numel, -999.0f));   // 哨兵：漏写的位置会留下它

    const auto sh8 = arr8(shape);
    const auto st8 = arr8(stride);

    launchGather(src.data(), dst.data(), offset, rank, sh8, st8, numel);
    if (!runAndCheck("launchGather")) { T_CHECK(false, "%s: kernel 失败", what); return; }

    const std::vector<float> got = download(dst);
    const std::vector<float> want = refGather(srcFlat, rank, sh8, st8, offset, numel);

    expectVec(got, want, kExactTol, what);
}

// ---------------------------------------------------------------------------
// T3.1 恒等：从连续布局搬到连续布局
//
// 这一条最弱——它只证明"没把数据搞丢"，全零下标处任何公式都能对。留着是因为
// 它是最便宜的一步：如果连这条都红，说明线程网格或者边界检查写错了，
// 后面几条会比较难读。
// ---------------------------------------------------------------------------
inline void t3_1()
{
    printf("-- T3.1 恒等 gather  {2,3} stride {3,1}\n");
    gatherCase("恒等 gather", makeData(6, 41), 6, 2, { 2, 3 }, { 3, 1 }, 0, 6);
}

// ---------------------------------------------------------------------------
// T3.2 隔列取：从 {2,3} 里取第 0、2 列
//
// stride {3,2} 的意思是"列方向每走一步跳 2 个 float"。这条能抓住所有
// "把 stride 当成 1 用"的实现，也是双写 phys 的第一个照妖镜。
// ---------------------------------------------------------------------------
inline void t3_2()
{
    printf("-- T3.2 隔列 gather  {2,2} stride {3,2}\n");
    gatherCase("隔列 gather", makeData(6, 42), 6, 2, { 2, 2 }, { 3, 2 }, 0, 4);
}

// ---------------------------------------------------------------------------
// T3.3 带偏移：从 {2,3} 的第 1 列开始取两列
//
// 专门撞 offset。调用方把 offset 硬编码成 0 时，这里会从第 0 列读，
// 结果整体左移一列——数据看起来"只是错位"，很容易被误判成 stride 的问题。
// ---------------------------------------------------------------------------
inline void t3_3()
{
    printf("-- T3.3 带偏移的 gather  {2,2} stride {3,1} offset 1\n");
    gatherCase("带偏移 gather", makeData(6, 43), 6, 2, { 2, 2 }, { 3, 1 }, 1, 4);
}

// ---------------------------------------------------------------------------
// T3.4 挑行：从 {4,3} 里取第 0、2 行
//
// 这是 DatasetObject 那种"按索引挑一批样本"的简化版：只跳过整行，列方向
// 完全连续。它是 rank 2 但两个 stride 都大于 1 的情形，和 T3.2 互为补充。
// ---------------------------------------------------------------------------
inline void t3_4()
{
    printf("-- T3.4 挑行 gather  {2,3} stride {6,1}\n");
    gatherCase("挑行 gather", makeData(12, 44), 12, 2, { 2, 3 }, { 6, 1 }, 0, 6);
}

// ---------------------------------------------------------------------------
// T3.5 三维
//
// 前四条都是 rank <= 2，而 gather 的下标反解是个"从最后一维往前"的循环，
// 维数一多，循环边界写错（比如少跑一维、或者最后一维算两次）才会暴露。
// ---------------------------------------------------------------------------
inline void t3_5()
{
    printf("-- T3.5 三维 gather  {2,2,2} stride {12,4,1}（源是 {3,3,4}）\n");
    gatherCase("三维 gather", makeData(36, 45), 36, 3, { 2, 2, 2 }, { 12, 4, 1 }, 0, 8);
}

inline void runT3()
{
    t3_1();
    t3_2();
    t3_3();
    t3_4();
    t3_5();
}

} // namespace tt
