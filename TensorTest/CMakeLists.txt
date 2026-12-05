add_executable(TensorTest
    include/TensorTestCommon.h
    include/T1_Basic.h
    include/T2_Copy.h
    include/T3_Gather.h
    include/T4_Arithmetic.h
    include/T5_Clone.h
    include/T6_View.h
    include/T7_Ops.h
    include/T8_Matmul.h
    include/T9_Reduce.h
    include/T10_Conv.h
    include/T11_RowIndex.h
    include/T12_BatchNorm.h
    include/T13_BatchNormOp.h
    include/T14_MatmulBench.h
    include/T15_LabelSmoothing.h
    include/T16_AvgPool.h
    include/T17_Attention.h
    include/T18_Attention_MultiHead.h
    include/T19_LayerNorm.h
    include/T20_ReduceTo.h
    include/TensorTest.h
    src/main.cpp
    # T14 里有一个 split-K 的 __global__ 原型，必须是 .cu 才编得过。
    # 它只测吞吐、不进 Tensor 库。
    src/T14_matmul_bench.cu
    # T16 的 avgpool 原型同理：三个 __global__ 只在本测试目标里编译。
    src/T16_avgpool.cu
)

target_include_directories(TensorTest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    # T13 直接测 MachineLearning 的 BatchNormOp。那个类是 header-only 的
    # （Operators/Operator.h），所以只借头文件，不链 MachineLearning ——
    # VM / Model / main 一条都不进来。
    ${CMAKE_SOURCE_DIR}/MachineLearning/Operators
)

# 只依赖 Tensor，不依赖 Matrix。Tensor 项目存在的意义之一就是能独立于
# Matrix 编译，测试也不该把这条线搅回去。
# Qt5::Core 只为 T13 的 QVector（Operator.h 的接口用它），T12 及以前的组
# 完全不碰 Qt。
target_link_libraries(TensorTest PRIVATE Tensor Qt5::Core CUDA::cudart)
