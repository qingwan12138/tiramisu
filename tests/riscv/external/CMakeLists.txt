cmake_minimum_required(VERSION 3.22)
project(ExternalGenerator LANGUAGES CXX)

find_package(Tiramisu CONFIG REQUIRED)
add_executable(generator generator.cpp)
target_link_libraries(generator PRIVATE Tiramisu::tiramisu)
