cmake_minimum_required(VERSION 3.15)
project(BDO_Automata_ONNX)

set(CMAKE_CXX_STANDARD 17)


include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}) 
link_directories(${CMAKE_CURRENT_SOURCE_DIR}/lib)

add_executable(BDO_Automata_ONNX main.cpp)

target_link_libraries(BDO_Automata_ONNX onnxruntime)