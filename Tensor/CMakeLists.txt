add_library(Tensor STATIC
include/Tensor.h
include/cuda_utils.h
include/cuda_bridge.h
src/Tensor.cpp
src/Tensor.cu
src/cuda/elementwise.cu
src/cuda/reduce.cu
)

# PUBLIC 对外暴露 include 目录
target_include_directories(Tensor PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(Tensor PUBLIC cxx_std_17)

# AVX2 指令集优化
if(MSVC)
    target_compile_options(Tensor PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
else()
    target_compile_options(Tensor PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mavx2>)
endif()

# gatherKernel 把 std::array 当参数并在 device 里 operator[] 取值。
# std::array::operator[] 是 constexpr 成员函数，nvcc 需要这个开关才允许在
# __global__ 里调用它，否则报 "calling a __host__ function from a __global__
# function is not allowed"。
target_compile_options(Tensor PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# 链接依赖
target_link_libraries(Tensor PUBLIC 
    OpenMP::OpenMP_CXX 
    CUDA::cudart 
    CUDA::curand
)