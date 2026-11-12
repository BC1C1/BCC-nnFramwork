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
    include/TensorTest.h
    src/main.cpp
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
target_link_libraries(TensorTest PRIVATE Tensor Qt5::Core)
