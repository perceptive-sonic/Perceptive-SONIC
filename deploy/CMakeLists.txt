cmake_minimum_required(VERSION 3.20)
project(perceptive_sonic_deploy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-O3 -ffast-math)

set(UNITREE_SDK2_ROOT "" CACHE PATH "Path to the Unitree SDK2 checkout")
if(NOT EXISTS "${UNITREE_SDK2_ROOT}/CMakeLists.txt")
  message(FATAL_ERROR "Set UNITREE_SDK2_ROOT to a Unitree SDK2 checkout")
endif()
set(BUILD_EXAMPLES OFF CACHE BOOL "Build Unitree SDK2 examples" FORCE)
add_subdirectory("${UNITREE_SDK2_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/unitree_sdk2")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(TensorRT REQUIRED COMPONENTS nvinfer nvinfer_plugin nvonnxparser)
find_package(realsense2 REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc photo)
find_package(PkgConfig REQUIRED)
pkg_check_modules(ZMQ REQUIRED IMPORTED_TARGET libzmq)
find_path(MSGPACK_INCLUDE_DIR msgpack.hpp REQUIRED)

set(DEPLOY_CORE "${CMAKE_CURRENT_SOURCE_DIR}/src/g1/g1_deploy_onnx_ref")
add_library(deploy_support STATIC
  src/TRTInference/InferenceEngine.cpp
  src/audio_thread/audio_thread.cpp
  "${DEPLOY_CORE}/src/cnpy.cpp"
  "${DEPLOY_CORE}/src/file_sink.cpp"
  "${DEPLOY_CORE}/src/fk.cpp"
  "${DEPLOY_CORE}/src/state_logger.cpp"
  "${DEPLOY_CORE}/src/motor_gain_scaling.cpp"
  "${DEPLOY_CORE}/src/depth/depth_provider.cpp"
)
target_include_directories(deploy_support PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/audio_thread"
  "${DEPLOY_CORE}/include"
  "${MSGPACK_INCLUDE_DIR}"
  "${TensorRT_INCLUDE_DIRS}"
  "${OpenCV_INCLUDE_DIRS}"
)
target_compile_definitions(deploy_support PUBLIC WITH_REALSENSE WITH_OPENCV HAS_ROS2=0)
target_link_libraries(deploy_support PUBLIC
  unitree_sdk2 Threads::Threads ZLIB::ZLIB Eigen3::Eigen CUDA::cudart
  PkgConfig::ZMQ ${TensorRT_LIBRARIES}
  ${OpenCV_LIBS}
)
if(TARGET realsense2::realsense2)
  target_link_libraries(deploy_support PUBLIC realsense2::realsense2)
else()
  target_include_directories(deploy_support PUBLIC ${realsense2_INCLUDE_DIR})
  target_link_libraries(deploy_support PUBLIC ${realsense2_LIBRARY})
endif()

add_executable(perceptive_sonic_deploy "${DEPLOY_CORE}/src/g1_deploy_onnx_ref.cpp")
target_link_libraries(perceptive_sonic_deploy PRIVATE deploy_support)
set_target_properties(perceptive_sonic_deploy PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)
