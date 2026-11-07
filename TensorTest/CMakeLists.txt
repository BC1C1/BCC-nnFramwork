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
    include/TensorTest.h
    src/main.cpp
)

target_include_directories(TensorTest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# 只依赖 Tensor，不依赖 Matrix。Tensor 项目存在的意义之一就是能独立于
# Matrix 编译，测试也不该把这条线搅回去。
target_link_libraries(TensorTest PRIVATE Tensor)
