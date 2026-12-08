cmake_minimum_required(VERSION 3.20)
project(MachineLearning LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_compile_definitions(PROJECT_ROOT_DIR="${CMAKE_SOURCE_DIR}")
set(CMAKE_CUDA_ARCHITECTURES 89)

# CUDA 13.x 自带的 CCCL（cuda/std）要求 cl.exe 使用「标准预处理器」，
# 否则 cuda/std/__cccl/preprocessor.h 直接 #error：
#   "MSVC/cl.exe with traditional preprocessor is used. ... Please switch to
#    the standard conforming preprocessor by passing /Zc:preprocessor to cl.exe"
#
# 两边都要加：.cu 由 nvcc 调 cl.exe，得经 -Xcompiler 转发；.cpp 只要
# include 了 CUDA 头（Tensor.cpp 就是）同样会撞上，直接加在 CXX 上。
# 只对 MSVC 生效，clang/gcc 没有这个开关。
if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Qt5 REQUIRED COMPONENTS Core)

add_subdirectory(Tensor)
# TensorTest 现在链接 MachineLearningLib（端到端测试需要整个 VM），
# 所以 MachineLearning 必须先定义，否则 target 找不到。
add_subdirectory(MachineLearning)
add_subdirectory(TensorTest)

# add_subdirectory(Matrix)
# add_subdirectory(MatrixTest)