cmake_minimum_required(VERSION 3.19)
cmake_policy(SET CMP0114 NEW)

message(STATUS "Enable the VirtGPU/Virglrenderer backend library")

quant_tensor_add_backend_library(quant-tensor-virtgpu-backend
                         backend.cpp
                         backend-dispatched.cpp
                         backend-dispatched-backend.cpp
                         backend-dispatched-device.cpp
                         backend-dispatched-buffer.cpp
                         backend-dispatched-buffer-type.cpp
                         shared/api_remoting.h
                         shared/apir_backend.h
                         shared/apir_cs.h
                         apir_cs_quant_tensor-rpc-back.cpp)

target_compile_options(quant-tensor-virtgpu-backend PRIVATE -std=c++20)

# Add include directory for quant_tensor_backend_impl.h and other core headers
target_include_directories(quant-tensor-virtgpu-backend PRIVATE ../..)
