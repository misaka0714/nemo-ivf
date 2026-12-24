cmake_minimum_required(VERSION 3.20)
project(nemo_ivf_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_package(Boost REQUIRED COMPONENTS program_options)
find_package(OpenMP REQUIRED)

set(FAISS_INCLUDE_DIR "" CACHE PATH "Directory containing faiss/Clustering.h")
set(FAISS_LIBRARY "" CACHE FILEPATH "Path to the GPU-enabled FAISS library")
if(NOT EXISTS "${FAISS_INCLUDE_DIR}/faiss/Clustering.h")
    message(FATAL_ERROR "Set FAISS_INCLUDE_DIR to the FAISS source include root")
endif()
if(NOT EXISTS "${FAISS_LIBRARY}")
    message(FATAL_ERROR "Set FAISS_LIBRARY to a GPU-enabled libfaiss.so")
endif()
get_filename_component(FAISS_LIBRARY_DIR "${FAISS_LIBRARY}" DIRECTORY)

function(add_nemo_cpp_target target source)
    add_executable(${target} ${source})
    target_include_directories(${target} PRIVATE "${FAISS_INCLUDE_DIR}")
    target_link_libraries(${target} PRIVATE
        "${FAISS_LIBRARY}"
        CUDA::cudart
        Boost::program_options
        OpenMP::OpenMP_CXX)
    set_target_properties(${target} PROPERTIES BUILD_RPATH "${FAISS_LIBRARY_DIR}")
endfunction()

add_nemo_cpp_target(gpu_kmeans_ivf gpu_kmeans_ivf.cpp)
add_nemo_cpp_target(test_joint_ivf_pipeline_opt test_joint_ivf_pipeline.cpp)
