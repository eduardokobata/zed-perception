cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "72;87" CACHE STRING "CUDA architectures")
endif()
if(NOT CMAKE_CUDA_COMPILER AND EXISTS /usr/local/cuda/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
endif()

project(cone_perception LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(lifecycle_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(cone_perception_msgs REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(ZED 4 REQUIRED)

find_library(NVINFER_LIBRARY nvinfer
  HINTS /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu)
if(NOT NVINFER_LIBRARY)
  message(FATAL_ERROR "libnvinfer not found (TensorRT is part of JetPack)")
endif()

add_library(cone_perception_core SHARED
  src/capture/zed_capture.cpp
  src/inference/trt_detector.cpp
  src/inference/cuda_kernels.cu
  src/spatial/zed_object_projector.cpp
  src/pipeline.cpp
)
target_include_directories(cone_perception_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${ZED_INCLUDE_DIRS}
)
target_link_directories(cone_perception_core PUBLIC ${ZED_LIBRARY_DIR})
target_link_libraries(cone_perception_core PUBLIC
  ${ZED_LIBRARIES}
  ${NVINFER_LIBRARY}
  CUDA::cudart
)
if(TARGET CUDA::cuda_driver)
  target_link_libraries(cone_perception_core PUBLIC CUDA::cuda_driver)
else()
  message(STATUS "libcuda not found at build time; allowing unresolved symbols from shared libs (resolved at runtime)")
  target_link_options(cone_perception_core PUBLIC "-Wl,--allow-shlib-undefined")
endif()

add_library(cone_perception_node SHARED src/ros/cone_perception_node.cpp)
target_include_directories(cone_perception_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(cone_perception_node
  rclcpp rclcpp_lifecycle rclcpp_components lifecycle_msgs std_msgs cone_perception_msgs)
target_link_libraries(cone_perception_node cone_perception_core)

rclcpp_components_register_node(cone_perception_node
  PLUGIN "cone_perception::ConePerceptionNode"
  EXECUTABLE cone_perception_exe)

install(TARGETS cone_perception_core cone_perception_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_postprocess test/test_postprocess.cpp)
  target_include_directories(test_postprocess PRIVATE include)
endif()

ament_export_include_directories(include)
ament_export_libraries(cone_perception_core cone_perception_node)
ament_package()
