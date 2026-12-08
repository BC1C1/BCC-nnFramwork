#pragma once
// ============================================================================
//  T18_Attention_MultiHead.h —— 多头 causal self-attention 的数值定义
//
//  这一份不测任何算子，因为 MultiHeadAttentionOp 还没写。它测的是**语义**：
//  把"多头"钉死成一个可以用 CPU 三层循环重写、也可以用现有 Tensor 算子拼出来
//  的东西，两条完全不同的实现路径互相对拍。等算子写出来，只需要换掉一处
//  （见文件末尾"怎么接算子"），这份测试立刻变成算子的回归测试。
//
//  【语义，以及为什么这么定】
//
//      x     : (B, S, D)
//      Wq/Wk/Wv : (D, D)，三个都是满秩方阵，H 个头共用
//      dh    = D / H
//
//      Q = x·Wq,  K = x·Wk,  V = x·Wv          —— 都是 (B,S,D)
//      第 h 个头只取 Q/K/V 的第 [h·dh, (h+1)·dh) 列
//      Zh  = Qh·Khᵀ / sqrt(dh)，j > i 置 -inf
//      Ph  = 逐行 softmax（只算 j <= i）
//      Oh  = Ph·Vh                              —— (B,S,dh)
//      O   = concat(O0, …, O_{H-1})             —— (B,S,D)
//
//  两个决定值得单独说：
//
//  1) 缩放是 1/sqrt(dh) 不是 1/sqrt(D)。
//     这在实现里最容易顺手写成 D —— 因为 AttentionOp 里就是 D，而多头时
//     那个 D 已经变成 dh 了。写错不会崩，只会让 H 越大 Z 越尖，训练时表现为
//     "H 一改就得重新调 lr"，很难反查到根因。T18.2 对拍能直接抓住。
//
//  2) 投影矩阵是 (D,D) 而不是每头一份 (D,dh) 或 (dh,dh)。
//     (D,D) 意味着每个头都看得到全部 D 维输入，然后投影到 dh 维；
//     如果先按列把 x 切成 H 份再各自乘 (dh,dh)，每个头就只看得到 1/H 的输入，
//     那是完全不同的（而且通常更差）模型。这两者形状对不上，但都是"多头"，
//     所以必须在这里写死，否则算子写完了发现对不上参照，还得回头猜是谁错了。
//
//  【三层验证，从便宜到贵】
//
//      T18.1  参照自检：H=1 时必须和 T17 的 refAttentionForward 逐位相同。
//             参照实现本身写错了，后面所有对拍都是在比两个错的东西，
//             所以这一步必须先过。复用 T17 那个已经被 T17.1 验过的版本，
//             比再写一遍三层循环有说服力——那是独立的第二实现，不是我抄自己。
//
//      T18.2  主对拍：GPU 拼装 vs CPU 参照。GPU 侧走的是 reshape→permute→
//             broadcast matmul→mask/softmax kernel→permute→reshape，
//             CPU 侧是三层循环 double 累加。两条路径除了"多头是什么"之外
//             没有共享任何东西，所以过了就是真过了。
//
//      T18.3  头隔离：给第 h 个头的 Wq 那 dh 列加一个扰动，输出的第 h 段
//             必须变、其它段必须**逐位不变**。抓的是"头之间串味"——
//             permute 的维序写错、batch 索引把 B 和 H 混了、拼接时步长算错，
//             这三类 bug 都会让某个头的输出混进别的头的贡献，而 T18.2 的
//             整体误差可能还落在容差里看不出来。
//
//  【还没测的部分，写算子时记着】
//      - backward。等算子出来再补中心差分，现在测 forward 就够钉语义了。
//      - 输出投影 Wo。标准 Transformer 在 concat 之后还有一个 (D,D) 投影，
//        这里没算它——它是普通的线性层，T9/T13 那套已经覆盖了同构的东西，
//        加进来只会让"头切错"和"投影写错"两种失败混在一起。
//      - dropout。训练期的随机性和"数值对不对"是两个问题，分开测。
//
//  【怎么接算子】
//  t18_2 / t18_3 里所有 GPU 计算都经过 mhaForwardOnTensor() 这一个函数。
//  算子写好后，把它替换成
//      MultiHeadAttentionOp op(MultiHeadAttentionOp::Config{ H });
//      auto y = op.forward({ x }, true)[0];
//  其余一行都不用改。届时记得额外补一条 H 不整除 D 时期望抛异常。
// ============================================================================

#include "TensorTestCommon.h"
#include "T17_Attention.h"      // 复用 refAttentionForward（T17.1 已经验过它）

#include <cmath>
#include <limits>
#include <stdexcept>

namespace tt {

#if TT_ENABLE_MHA_TEST && TT_ENABLE_ATTENTION_TEST

// ---------------------------------------------------------------------------
// CPU 参照：多头 causal self-attention，三层循环 + double 累加
//   x   : (B, S, D)
//   wq  : (D, D) 行优先，out[i,j] = Σ_k x[i,k]·w[k,j]（和 matmul 的 A(M,K)·B(K,N) 一致）
//   out : (B, S, D)，第 h 个头的 dh 维落在 [h·dh, (h+1)·dh)
// ---------------------------------------------------------------------------
inline std::vector<float> refMHAForward(const std::vector<float>& x,
                                        const std::vector<float>& wq,
                                        const std::vector<float>& wk,
                                        const std::vector<float>& wv,
                                        int B, int S, int D, int H,
                                        const std::vector<float>* wo = nullptr)
{
    if (H <= 0 || D % H != 0) throw std::runtime_error("refMHAForward: D 必须能被 H 整除");
    const int dh = D / H;
    const double scale = 1.0 / std::sqrt((double)dh);

    std::vector<float> out((size_t)B * S * D, 0.0f);
    std::vector<double> Q((size_t)S * D), K((size_t)S * D), V((size_t)S * D);
    std::vector<double> P((size_t)S * S);

    for (int b = 0; b < B; ++b) {
        const float* xb = x.data() + (size_t)b * S * D;

        // Q/K/V = xb · W —— 和头无关，先整体算出来
        for (int i = 0; i < S; ++i) {
            for (int d = 0; d < D; ++d) {
                double aq = 0.0, ak = 0.0, av = 0.0;
                for (int e = 0; e < D; ++e) {
                    const double xv = (double)xb[(size_t)i * D + e];
                    aq += xv * (double)wq[(size_t)e * D + d];
                    ak += xv * (double)wk[(size_t)e * D + d];
                    av += xv * (double)wv[(size_t)e * D + d];
                }
                Q[(size_t)i * D + d] = aq;
                K[(size_t)i * D + d] = ak;
                V[(size_t)i * D + d] = av;
            }
        }

        for (int h = 0; h < H; ++h) {
            const int base = h * dh;

            // 每个头各算一遍自己的 S×S 注意力矩阵
            for (int i = 0; i < S; ++i) {
                double mx = -std::numeric_limits<double>::infinity();
                for (int j = 0; j <= i; ++j) {
                    double acc = 0.0;
                    for (int d = 0; d < dh; ++d)
                        acc += Q[(size_t)i * D + base + d] * K[(size_t)j * D + base + d];
                    P[(size_t)i * S + j] = acc * scale;
                    mx = std::max(mx, P[(size_t)i * S + j]);
                }
                double sum = 0.0;
                for (int j = 0; j <= i; ++j) {
                    P[(size_t)i * S + j] = std::exp(P[(size_t)i * S + j] - mx);
                    sum += P[(size_t)i * S + j];
                }
                for (int j = 0; j <= i; ++j) P[(size_t)i * S + j] /= sum;
                for (int j = i + 1; j < S; ++j) P[(size_t)i * S + j] = 0.0;
            }

            for (int i = 0; i < S; ++i)
                for (int d = 0; d < dh; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j <= i; ++j)
                        acc += P[(size_t)i * S + j] * V[(size_t)j * D + base + d];
                    out[(size_t)b * S * D + (size_t)i * D + base + d] = (float)acc;
                }
        }
    }
    if (wo == nullptr) return out;

    // 可选的输出投影 O = C·Wo。算子层有这一层，参照就必须也有，
    // 否则 dWo 那条梯度根本没有可比的数值参照。
    std::vector<float> proj((size_t)B * S * D, 0.0f);
    for (int b = 0; b < B; ++b)
        for (int i = 0; i < S; ++i)
            for (int j = 0; j < D; ++j) {
                double acc = 0.0;
                for (int e = 0; e < D; ++e)
                    acc += (double)out[(size_t)b * S * D + (size_t)i * D + e]
                         * (double)(*wo)[(size_t)e * D + j];
                proj[(size_t)b * S * D + (size_t)i * D + j] = (float)acc;
            }
    return proj;
}

// loss = Σ O ⊙ G，用来做中心差分
inline double refMHALoss(const std::vector<float>& x,
                         const std::vector<float>& wq,
                         const std::vector<float>& wk,
                         const std::vector<float>& wv,
                         const std::vector<float>& wo,
                         const std::vector<float>& g,
                         int B, int S, int D, int H)
{
    const std::vector<float> o = refMHAForward(x, wq, wk, wv, B, S, D, H, &wo);
    double s = 0.0;
    for (size_t i = 0; i < o.size(); ++i) s += (double)o[i] * (double)g[i];
    return s;
}

// 对一个 vector 的每个元素做中心差分。loss 用 lambda 传进来，这样
// "被扰动的那份"和"loss 里读的那份"天然是同一个对象，不会像固定签名那样
// 传错位置（T17 里就踩过一次：param 传 px、x 传 hx，数值梯度全成 0 了）。
template <typename LossFn>
inline std::vector<float> centralDiffOf(std::vector<float>& param, LossFn loss)
{
    const double eps = 1e-2;
    std::vector<float> num(param.size());

    for (size_t i = 0; i < param.size(); ++i) {
        const float save = param[i];

        param[i] = save + (float)eps;
        const double lp = loss();

        param[i] = save - (float)eps;
        const double lm = loss();

        param[i] = save;
        num[i] = (float)((lp - lm) / (2.0 * eps));
    }
    return num;
}

// ---------------------------------------------------------------------------
// GPU 拼装版：只用现有的 Tensor 算子 + 两个 kernel 把多头搭出来
//
// 加几个空行之前先想清楚这条链为什么是这些形状：
//
//      (B,S,D)   --reshape--> (B,S,H,dh)      D 就是 H 个 dh 并排，纯切分
//                --permute-> (B,H,S,dh)       把 H 提到 S 前面，好当成 batch
//                --reshape-> (B*H,S,dh)       于是"头"变成 batch 维，matmul 直接吃
//      (B*H,S,dh) x (B*H,dh,S) -> (B*H,S,S)   每个头一份注意力矩阵
//      (B*H,S,S) x (B*H,S,dh)  -> (B*H,S,dh)
//                --reshape-> (B,H,S,dh)       原路拆开
//                --permute-> (B,S,H,dh)
//                --reshape-> (B,S,D)          拼回去
//
// 中间两次 permute 之后都不连续，reshape 会自动走 contiguous()，正确性没问题，
// 代价是两趟 gather。多头真进模型时这里是值得优化的一处，但现在先要"对"。
// ---------------------------------------------------------------------------
inline Tensor mhaForwardOnTensor(const Tensor& x,
                                 const Tensor& wq, const Tensor& wk, const Tensor& wv,
                                 size_t B, size_t S, size_t D, size_t H)
{
    if (H <= 0 || D % H != 0) throw std::runtime_error("mhaForwardOnTensor: D 必须能被 H 整除");
    const size_t dh = D / H;

    auto splitHeads = [&](const Tensor& t) {
        return t.reshape({ B, S, H, dh })
                .permute({ 0, 2, 1, 3 })
                .reshape({ B * H, S, dh });
    };

    Tensor q = splitHeads(x.matmul(wq));
    Tensor k = splitHeads(x.matmul(wk));
    Tensor v = splitHeads(x.matmul(wv));

    Tensor z = q.matmul(k.transpose());                       // (B*H, S, S)

    // 缩放用 dh 而不是 D —— 这是多头和单头唯一一处"看起来能照抄"的地方
    launchMaskWithScaleInplace(z.data(), 1.0f / std::sqrt((float)dh), S, S, (size_t)B * H);
    launchSoftmaxInplace(z.data(), (size_t)B * H * S, S);

    Tensor o = z.matmul(v);                                   // (B*H, S, dh)

    return o.reshape({ B, H, S, dh })
            .permute({ 0, 2, 1, 3 })
            .reshape({ B, S, D });
}

// ---------------------------------------------------------------------------
// T18.1 参照自检：H=1 时多头必须退化成单头
//
// 这一条不碰 GPU，纯 CPU。它的作用是给 T18.2 的容差背书：如果这里逐位相同，
// 那 T18.2 差出来的就只可能是 GPU 侧的浮点，不可能是"参照把多头写成了别的
// 东西"。H=1 时 dh == D，缩放也一致，两边应当**完全**相等（同为 double 累加、
// 同一次序），所以尺子用 kExactTol。
// ---------------------------------------------------------------------------
inline void t18_1()
{
    printf("-- T18.1 参照自检：H=1 应退化成 T17 的单头参照\n");
    const int B = 2, S = 5, D = 8;

    const std::vector<float> hx  = makeData((size_t)B * S * D, 1801, -1.0f, 1.0f);
    const std::vector<float> hwq = makeData((size_t)D * D, 1802, -0.5f, 0.5f);
    const std::vector<float> hwk = makeData((size_t)D * D, 1803, -0.5f, 0.5f);
    const std::vector<float> hwv = makeData((size_t)D * D, 1804, -0.5f, 0.5f);

    const std::vector<float> mha    = refMHAForward(hx, hwq, hwk, hwv, B, S, D, 1);
    const std::vector<float> single = refAttentionForward(hx, hwq, hwk, hwv, B, S, D);

    expectVec(mha, single, kExactTol, "MHA(H=1) 对单头参照");
}

// ---------------------------------------------------------------------------
// T18.2 主对拍：GPU 拼装 vs CPU 参照
//
// H 取 1/2/4 三个值。H=2 的 dh=4、H=4 的 dh=2，缩放分别是 1/2 和 1/√2 ——
// 如果谁把 sqrt(dh) 写成 sqrt(D)=2√2，H=1 照样绿，H=2 立刻偏，H=4 偏得最厉害。
// 这正是把 H 铺开测而不是只测一个的原因。
//
// S=5 是奇数且不整除任何东西，causal mask 的最后一行会看到全部 5 个位置、
// 第一行只有 1 个，两种极端都在；B=2 顺带覆盖 batch 维不被头的重排吃掉。
// ---------------------------------------------------------------------------
inline void t18_2()
{
    printf("-- T18.2 GPU 拼装 vs CPU 参照（H = 1 / 2 / 4）\n");
    const int B = 2, S = 5, D = 8;
    const int heads[] = { 1, 2, 4 };

    const std::vector<float> hx = makeData((size_t)B * S * D, 1811, -1.0f, 1.0f);
    Tensor x({ B, S, D });
    upload(x, hx);

    for (int H : heads) {
        const std::vector<float> hwq = makeData((size_t)D * D, 1812 + H, -0.5f, 0.5f);
        const std::vector<float> hwk = makeData((size_t)D * D, 1822 + H, -0.5f, 0.5f);
        const std::vector<float> hwv = makeData((size_t)D * D, 1832 + H, -0.5f, 0.5f);

        Tensor wq({ D, D }); upload(wq, hwq);
        Tensor wk({ D, D }); upload(wk, hwk);
        Tensor wv({ D, D }); upload(wv, hwv);

        Tensor y = mhaForwardOnTensor(x, wq, wk, wv, B, S, D, H);
        if (!runAndCheck("mha forward")) { T_CHECK(false, "H=%d 时 kernel 失败", H); continue; }

        printf("     H=%d  %s\n", H, describe(y).c_str());

        T_CHECK(y.rank() == 3, "H=%d 时输出 rank 应为 3，实际 %d", H, y.rank());
        if (y.rank() != 3) continue;
        T_CHECK((int)y.dim(0) == B && (int)y.dim(1) == S && (int)y.dim(2) == D,
                "H=%d 时输出形状应为 {%d,%d,%d}，实际 {%d,%d,%d}",
                H, B, S, D, (int)y.dim(0), (int)y.dim(1), (int)y.dim(2));

        expectVec(download(y), refMHAForward(hx, hwq, hwk, hwv, B, S, D, H),
                  1e-4, "mha forward");
    }
}

// ---------------------------------------------------------------------------
// T18.3 头隔离：扰动第 h 头的 Wq 那 dh 列
//
// 只改 Wq 的第 h 段列，几何上是"把第 h 个头的查询方向拧一下"。因为 Q 的第 h 段
// 只由 Wq 的第 h 段列决定，而第 h 个头的 Z 只吃 Q 的第 h 段，所以影响必须
// 严格限制在输出的第 h 段。
//
// 判定用 1e-6 而不是位级相等：同一份数据跑两次同一条 kernel 路径本该逐位一致，
// 但真出现 -0 和 +0 之类的差别没必要让它红。1e-6 依然比"串味"造成的
// O(0.1) 差异小五个数量级。
// ---------------------------------------------------------------------------
inline void t18_3()
{
    printf("-- T18.3 头之间互不干扰\n");
    const int B = 1, S = 4, D = 8, H = 4;
    const int dh = D / H;

    const std::vector<float> hx  = makeData((size_t)B * S * D, 1841, -1.0f, 1.0f);
    const std::vector<float> hwq = makeData((size_t)D * D, 1842, -0.5f, 0.5f);
    const std::vector<float> hwk = makeData((size_t)D * D, 1843, -0.5f, 0.5f);
    const std::vector<float> hwv = makeData((size_t)D * D, 1844, -0.5f, 0.5f);

    Tensor x({ B, S, D });  upload(x, hx);
    Tensor wk({ D, D });    upload(wk, hwk);
    Tensor wv({ D, D });    upload(wv, hwv);

    Tensor wq0({ D, D });   upload(wq0, hwq);
    Tensor y0 = mhaForwardOnTensor(x, wq0, wk, wv, B, S, D, H);
    if (!runAndCheck("mha forward(base)")) { T_CHECK(false, "kernel 失败"); return; }

    const std::vector<float> base = download(y0);

    for (int h = 0; h < H; ++h) {
        std::vector<float> pwq = hwq;
        for (int r = 0; r < D; ++r)
            for (int c = h * dh; c < (h + 1) * dh; ++c)
                pwq[(size_t)r * D + c] += 0.1f;

        Tensor wq1({ D, D }); upload(wq1, pwq);
        Tensor y1 = mhaForwardOnTensor(x, wq1, wk, wv, B, S, D, H);
        if (!runAndCheck("mha forward(perturb)")) { T_CHECK(false, "kernel 失败"); continue; }

        const std::vector<float> got = download(y1);

        int changedInside = 0, changedOutside = 0;
        for (int b = 0; b < B; ++b)
            for (int i = 0; i < S; ++i)
                for (int d = 0; d < D; ++d) {
                    const size_t idx = ((size_t)b * S + i) * D + d;
                    const bool inHead = (d >= h * dh && d < (h + 1) * dh);
                    const bool moved = std::fabs((double)base[idx] - (double)got[idx]) > 1e-6;
                    if (inHead && moved) ++changedInside;
                    if (!inHead && moved) ++changedOutside;
                }

        T_CHECK(changedOutside == 0,
                "扰动第 %d 头的 Wq 列，却有 %d 个其它头的元素跟着变了", h, changedOutside);
        T_CHECK(changedInside > 0,
                "扰动第 %d 头的 Wq 列，它自己那一段一个元素都没变（头没被用上？）", h);
    }
}

// ---------------------------------------------------------------------------
// T18.4 MultiHeadAttentionOp::forward 对参照
//
// 这一条才是"多头"这件事真正的验收：T18.2 验的是语义，这里验的是算子。
// 前面那些全绿、这一条红，是完全可能的，而且已经发生过——T18 一开始只测
// mhaForwardOnTensor，算子有 bug 也照样绿。
//
// H 取 2 和 4：D=8 时 dh 分别是 4 和 2，两个头的缩放系数差得够远，
// 谁把 1/sqrt(dh) 写成 1/sqrt(D) 或者 1/sqrt(H) 都会在这一条现形。
// ---------------------------------------------------------------------------
inline void t18_4()
{
    printf("-- T18.4 MultiHeadAttentionOp::forward 对参照（H = 2 / 4）\n");
    const int B = 2, S = 5, D = 8;
    const int heads[] = { 1, 2, 4 };

    const std::vector<float> hx = makeData((size_t)B * S * D, 1851, -1.0f, 1.0f);
    Tensor x({ B, S, D });
    upload(x, hx);

    for (size_t H : heads) {
        MultiHeadAttentionOp op(MultiHeadAttentionOp::MultiHeadAttentionConfig{ H },
                                QString("T18_mha_%1").arg(H));
        Operator& base = op;

        QVector<Tensor> y;
        try {
            y = base.forward({ x }, true);
        }
        catch (const std::exception& e) {
            T_CHECK(false, "H=%d 时 forward 抛出异常：%s", H, e.what());
            continue;
        }
        if (!runAndCheck("MultiHeadAttentionOp::forward")) {
            T_CHECK(false, "H=%d 时 kernel 失败", H);
            continue;
        }
        if (y.size() != 1) { T_CHECK(false, "H=%d 时 forward 应返回 1 个张量", H); continue; }

        printf("     H=%d  %s\n", H, describe(y[0]).c_str());

        T_CHECK(y[0].rank() == 3, "H=%d 时输出 rank 应为 3，实际 %d", H, y[0].rank());
        if (y[0].rank() != 3) continue;
        T_CHECK((int)y[0].dim(0) == B && (int)y[0].dim(1) == S && (int)y[0].dim(2) == D,
                "H=%d 时输出形状应为 {%d,%d,%d}，实际 {%d,%d,%d}",
                H, B, S, D, (int)y[0].dim(0), (int)y[0].dim(1), (int)y[0].dim(2));

        // forward 之后 reshape() 才建权重，现在才能读
        auto params = op.getParams();
        if (params.size() != 4) { T_CHECK(false, "H=%d 时 getParams 应返回 4 组", H); continue; }

        const std::vector<float> hwq = download(*params[0].w);
        const std::vector<float> hwk = download(*params[1].w);
        const std::vector<float> hwv = download(*params[2].w);
        const std::vector<float> hwo = download(*params[3].w);

        expectVec(download(y[0]), refMHAForward(hx, hwq, hwk, hwv, B, S, D, H, &hwo),
                  1e-4, "MHA op forward");
    }
}

// ---------------------------------------------------------------------------
// T18.5 MultiHeadAttentionOp::backward：dx / dWq / dWk / dWv / dWo 对中心差分
//
// 走的是 T17.3 那套：固定 loss = Σ O ⊙ G，对每个参数做 (f(θ+ε) - f(θ-ε))/2ε。
// 不推公式，因为多头反向里 Q/K/V 要拆成头、dZ 要拼回去，推一遍再实现一遍
// 等于把同一个东西错两次。
//
// 参照里加了 Wo，所以 dWo 也有得比；这一项要是错，通常错在 C 的 view 顺序
// （(B,S,D) 直接当 (B*S,D) 是对的，反过来 permute 之后再 view 就废了）。
// ---------------------------------------------------------------------------
inline void t18_5()
{
    printf("-- T18.5 MultiHeadAttentionOp::backward（H=2，中心差分）\n");
    const int B = 2, S = 4, D = 8, H = 2;

    const std::vector<float> hx = makeData((size_t)B * S * D, 1861, -1.0f, 1.0f);
    Tensor x({ B, S, D });
    upload(x, hx);

    MultiHeadAttentionOp op(MultiHeadAttentionOp::MultiHeadAttentionConfig{ H },
                            QString("T18_mha_bw"));
    Operator& base = op;

    QVector<Tensor> y;
    try {
        y = base.forward({ x }, true);
    }
    catch (const std::exception& e) {
        T_CHECK(false, "forward 抛出异常：%s", e.what());
        return;
    }
    if (!runAndCheck("MultiHeadAttentionOp forward")) { T_CHECK(false, "forward 失败"); return; }
    if (y.size() != 1 || y[0].rank() != 3) {
        T_CHECK(false, "forward 输出不是 (B,S,D)，backward 无法按约定解析");
        return;
    }

    auto params = op.getParams();
    if (params.size() != 4) { T_CHECK(false, "getParams 应返回 4 组，实际 %d", params.size()); return; }

    std::vector<float> pq = download(*params[0].w);
    std::vector<float> pk = download(*params[1].w);
    std::vector<float> pv = download(*params[2].w);
    std::vector<float> po = download(*params[3].w);

    // loss = Σ O ⊙ G，则 dL/dO = G
    const std::vector<float> hg = makeData((size_t)B * S * D, 1871, -1.0f, 1.0f);
    Tensor g({ B, S, D });
    upload(g, hg);

    QVector<Tensor> d;
    try {
        d = base.backward({ g });
    }
    catch (const std::exception& e) {
        T_CHECK(false, "backward 抛出异常：%s", e.what());
        return;
    }
    if (!runAndCheck("MultiHeadAttentionOp::backward")) { T_CHECK(false, "backward 失败"); return; }
    if (d.size() != 1) { T_CHECK(false, "backward 应返回 1 个张量，实际 %d", d.size()); return; }

    // lambda 捕获全部引用：扰动谁，loss 里读到的就是谁
    std::vector<float> px = hx;
    auto L = [&]() { return refMHALoss(px, pq, pk, pv, po, hg, B, S, D, H); };

    const std::vector<float> numDx  = centralDiffOf(px, L);
    const std::vector<float> numWq  = centralDiffOf(pq, L);
    const std::vector<float> numWk  = centralDiffOf(pk, L);
    const std::vector<float> numWv  = centralDiffOf(pv, L);
    const std::vector<float> numWo  = centralDiffOf(po, L);

    expectVec(download(d[0]), numDx, 1e-2, "MHA dx");
    expectVec(download(*params[0].g), numWq, 1e-2, "MHA dWq");
    expectVec(download(*params[1].g), numWk, 1e-2, "MHA dWk");
    expectVec(download(*params[2].g), numWv, 1e-2, "MHA dWv");
    expectVec(download(*params[3].g), numWo, 1e-2, "MHA dWo");
}

inline void runT18()
{
    t18_1();
    t18_2();
    t18_3();
    t18_4();
    t18_5();
}

#else

inline void runT18()
{
    printf("-- 跳过：需要 TT_ENABLE_MHA_TEST 和 TT_ENABLE_ATTENTION_TEST（后者提供 refAttentionForward）\n");
}

#endif

} // namespace tt
