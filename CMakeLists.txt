cmake_minimum_required(VERSION 3.24)
project(gpu_nbody_cuda LANGUAGES CXX CUDA)

option(NBODY_ENABLE_NVTX "Enable NVTX ranges for Nsight profiling" OFF)

find_package(CUDAToolkit REQUIRED)

add_executable(nbody
    src/main.cu
)

target_include_directories(nbody PRIVATE include)
target_compile_features(nbody PRIVATE cxx_std_17)
set_target_properties(nbody PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
)

if(NBODY_ENABLE_NVTX)
    target_compile_definitions(nbody PRIVATE NBODY_USE_NVTX=1)
    if(TARGET CUDA::nvToolsExt)
        target_link_libraries(nbody PRIVATE CUDA::nvToolsExt)
    else()
        message(FATAL_ERROR "NVTX library not found. Install the CUDA Nsight/NVTX components or configure with -DNBODY_ENABLE_NVTX=OFF.")
    endif()
endif()
