cmake_minimum_required(VERSION 3.22)
project(aegis_bev LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(AEGIS_ENABLE_CUDA "Build CUDA kernels and TensorRT 10 IPluginV3 plugins" ON)
option(AEGIS_BUILD_TESTS "Build C++ unit and parity tests" ON)

if(AEGIS_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    # Default to Turing sm_75 (Kaggle Tesla T4 x2); override via -DCMAKE_CUDA_ARCHITECTURES=...
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()

    # Emit register count, shared-memory bytes, and zero-spill verification on every build
    string(APPEND CMAKE_CUDA_FLAGS " --ptxas-options=-v -lineinfo --expt-relaxed-constexpr")

    find_package(CUDAToolkit REQUIRED)

    if(DEFINED TENSORRT_ROOT)
        find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ${TENSORRT_ROOT}/include REQUIRED)
        find_library(TENSORRT_LIBRARY NAMES nvinfer libnvinfer.so.10 libnvinfer.so.10.9.0 HINTS ${TENSORRT_ROOT}/lib ${TENSORRT_ROOT}/lib/x86_64-linux-gnu REQUIRED)
        find_library(TENSORRT_PLUGIN_LIBRARY NAMES nvinfer_plugin libnvinfer_plugin.so.10 libnvinfer_plugin.so.10.9.0 HINTS ${TENSORRT_ROOT}/lib ${TENSORRT_ROOT}/lib/x86_64-linux-gnu)
    else()
        find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS /usr/include /usr/include/x86_64-linux-gnu)
        find_library(TENSORRT_LIBRARY NAMES nvinfer libnvinfer.so.10 HINTS /usr/lib /usr/lib/x86_64-linux-gnu)
        find_library(TENSORRT_PLUGIN_LIBRARY NAMES nvinfer_plugin libnvinfer_plugin.so.10 HINTS /usr/lib /usr/lib/x86_64-linux-gnu)
    endif()
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/csrc/include)

if(AEGIS_ENABLE_CUDA)
    add_library(aegis_cuda_kernels SHARED
        csrc/kernels/imu_deskew.cu
        csrc/kernels/aegis4d_splat.cu
    )
    target_include_directories(aegis_cuda_kernels PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/csrc/include
    )
    target_link_libraries(aegis_cuda_kernels PUBLIC CUDA::cudart)

    if(TENSORRT_INCLUDE_DIR AND TENSORRT_LIBRARY)
        find_library(NVONNXPARSER_LIBRARY NAMES nvonnxparser libnvonnxparser.so libnvonnxparser.so.10 libnvonnxparser.so.10.9.0 HINTS ${TENSORRT_ROOT}/lib ${TENSORRT_ROOT}/lib/x86_64-linux-gnu /tmp/trt_libs /usr/lib /usr/lib/x86_64-linux-gnu)

        add_library(bev_scatter_plugin SHARED
            csrc/trt_plugins/bev_scatter_plugin.cpp
            csrc/trt_plugins/bev_scatter_kernel.cu
        )
        target_include_directories(bev_scatter_plugin PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/csrc/include
            ${CMAKE_CURRENT_SOURCE_DIR}/csrc/trt_plugins
            ${TENSORRT_INCLUDE_DIR}
        )
        target_link_libraries(bev_scatter_plugin PUBLIC
            CUDA::cudart
            ${TENSORRT_LIBRARY}
        )

        add_library(aegis_runtime STATIC
            csrc/engine/perception_engine.cpp
            csrc/engine/latency_profiler.cpp
            $<$<BOOL:${NVONNXPARSER_LIBRARY}>:csrc/engine/trt_builder.cpp>
        )
        target_include_directories(aegis_runtime PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/csrc/include
            ${CMAKE_CURRENT_SOURCE_DIR}/csrc/trt_plugins
            ${TENSORRT_INCLUDE_DIR}
        )
        target_link_libraries(aegis_runtime PUBLIC
            aegis_cuda_kernels
            bev_scatter_plugin
            CUDA::cudart
            ${TENSORRT_LIBRARY}
            $<$<BOOL:${NVONNXPARSER_LIBRARY}>:${NVONNXPARSER_LIBRARY}>
        )

        if(AEGIS_BUILD_TESTS)
            add_executable(aegis_cuda_trt_smoke
                csrc/tests/cuda_trt_smoke.cpp
            )
            target_link_libraries(aegis_cuda_trt_smoke PRIVATE
                aegis_cuda_kernels
                bev_scatter_plugin
                CUDA::cudart
                ${TENSORRT_LIBRARY}
                $<$<BOOL:${TENSORRT_PLUGIN_LIBRARY}>:${TENSORRT_PLUGIN_LIBRARY}>
            )

            if(NVONNXPARSER_LIBRARY)
                add_executable(aegis_trt_e2e_bench
                    csrc/tests/trt_e2e_bench.cpp
                )
                target_link_libraries(aegis_trt_e2e_bench PRIVATE
                    aegis_runtime
                    aegis_cuda_kernels
                    bev_scatter_plugin
                    CUDA::cudart
                    ${TENSORRT_LIBRARY}
                    ${NVONNXPARSER_LIBRARY}
                    $<$<BOOL:${TENSORRT_PLUGIN_LIBRARY}>:${TENSORRT_PLUGIN_LIBRARY}>
                )

                add_executable(aegis_trt_v2_ekf_bench
                    csrc/tests/trt_v2_ekf_bench.cpp
                )
                target_link_libraries(aegis_trt_v2_ekf_bench PRIVATE
                    aegis_runtime
                    aegis_cuda_kernels
                    bev_scatter_plugin
                    CUDA::cudart
                    ${TENSORRT_LIBRARY}
                    ${NVONNXPARSER_LIBRARY}
                    $<$<BOOL:${TENSORRT_PLUGIN_LIBRARY}>:${TENSORRT_PLUGIN_LIBRARY}>
                )

                add_executable(aegis4d_trt_bench
                    csrc/tests/aegis4d_trt_bench.cpp
                )
                target_link_libraries(aegis4d_trt_bench PRIVATE
                    aegis_runtime
                    aegis_cuda_kernels
                    CUDA::cudart
                    ${TENSORRT_LIBRARY}
                    ${NVONNXPARSER_LIBRARY}
                )
            endif()
        endif()
    else()
        message(WARNING "TensorRT headers/libraries not found; skipping bev_scatter_plugin target. Pass -DTENSORRT_ROOT=/path/to/trt")
    endif()
endif()
