set(SOURCES
tiramisu_expr.cpp
tiramisu_block.cpp
tiramisu_core.cpp
tiramisu_codegen_halide.cpp
tiramisu_codegen_c.cpp
tiramisu_debug.cpp
tiramisu_function.cpp
tiramisu_utils.cpp
tiramisu_codegen_halide_lowering.cpp
tiramisu_codegen_from_halide.cpp
tiramisu_mpi.cpp
tiramisu_codegen_cuda.cpp
tiramisu_externs.cpp
)

set(HEADERS
${CMAKE_SOURCE_DIR}/include/tiramisu/block.h
${CMAKE_SOURCE_DIR}/include/tiramisu/core.h
${CMAKE_SOURCE_DIR}/include/tiramisu/cuda_ast.h
${CMAKE_SOURCE_DIR}/include/tiramisu/debug.h
${CMAKE_SOURCE_DIR}/include/tiramisu/expr.h
${CMAKE_SOURCE_DIR}/include/tiramisu/externs.h
${CMAKE_SOURCE_DIR}/include/tiramisu/macros.h
${CMAKE_SOURCE_DIR}/include/tiramisu/mpi_comm.h
${CMAKE_SOURCE_DIR}/include/tiramisu/riscv_runtime.h
${CMAKE_SOURCE_DIR}/include/tiramisu/riscv_dispatch.h
${CMAKE_SOURCE_DIR}/include/tiramisu/riscv_parallel.h
${CMAKE_SOURCE_DIR}/include/tiramisu/riscv_team.h
${CMAKE_SOURCE_DIR}/include/tiramisu/type.h
${CMAKE_SOURCE_DIR}/include/tiramisu/utils.h
${CMAKE_SOURCE_DIR}/include/tiramisu/tiramisu.h
)

add_library(tiramisu SHARED ${SOURCES})
set(SCHEDULE_HEADERS
  ${CMAKE_SOURCE_DIR}/include/tiramisu/schedule/register_block.h
  ${CMAKE_SOURCE_DIR}/include/tiramisu/schedule/register_plan.h
  ${CMAKE_SOURCE_DIR}/include/tiramisu/schedule/dynamic_block.h
  ${CMAKE_SOURCE_DIR}/include/tiramisu/schedule/ordered_output.h)

if(_tiramisu_sdk_script)
  set(_sdk_headers "")
  foreach(_header IN LISTS HEADERS SCHEDULE_HEADERS)
    file(RELATIVE_PATH _relative "${CMAKE_SOURCE_DIR}" "${_header}")
    list(APPEND _sdk_headers "${_relative}")
  endforeach()
  set(_tiramisu_sdk_headers "${_sdk_headers}" PARENT_SCOPE)
  set(_sdk_stamp "${CMAKE_CURRENT_BINARY_DIR}/public-headers.sha256")
  configure_file(../cmake/CheckTiramisuSdk.cmake.in "${_tiramisu_sdk_script}" @ONLY)

  # Archives can preserve older mtimes. Recheck the bytes every build, but
  # only touch the shared object prerequisite when the public API changes.
  add_custom_target(tiramisu_sdk_headers
    COMMAND "${CMAKE_COMMAND}" -D_sdk_action=build -P "${_tiramisu_sdk_script}"
    BYPRODUCTS "${_sdk_stamp}" VERBATIM)
  add_dependencies(tiramisu tiramisu_sdk_headers)
  set_property(SOURCE ${SOURCES} APPEND PROPERTY OBJECT_DEPENDS "${_sdk_stamp}")
  add_custom_command(TARGET tiramisu POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -D_sdk_action=linked "-D_sdk_library=$<TARGET_FILE:tiramisu>"
            -P "${_tiramisu_sdk_script}" VERBATIM)
  # Run before installing even the first schedule header.
  install(CODE "
    set(_sdk_action preinstall)
    set(_sdk_library \"$<TARGET_FILE:tiramisu>\")
    include(\"${_tiramisu_sdk_script}\")")
endif()

install(FILES ${SCHEDULE_HEADERS} DESTINATION include/tiramisu/schedule)
if (Halide_VERSION_MAJOR EQUAL 14)
  target_compile_definitions(tiramisu PRIVATE TIRAMISU_HALIDE_14)
endif()
# The installed package resolves the matching shared dependencies at its new
# location. Keep the producer's imported Halide targets and ISL path private
# to the build tree, including for generators built in this project.
target_link_libraries(tiramisu
  "$<BUILD_INTERFACE:Halide::Halide>"
  "$<BUILD_INTERFACE:Halide::Runtime>"
  "$<BUILD_INTERFACE:Halide::Tools>"
  "$<BUILD_INTERFACE:${ISLLib}>")
target_link_libraries(tiramisu Threads::Threads)
target_compile_features(tiramisu INTERFACE cxx_std_17)
set_target_properties(tiramisu
  PROPERTIES
  LIBRARY_OUTPUT_NAME tiramisu
  EXPORT_NAME tiramisu
  PUBLIC_HEADER "${HEADERS}"
  )
get_filename_component(_tiramisu_isl_include "${ISL_INCLUDE_DIRECTORY}" ABSOLUTE
  BASE_DIR "${CMAKE_SOURCE_DIR}")
target_include_directories(tiramisu PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>"
  "$<BUILD_INTERFACE:${_tiramisu_isl_include}>")

if (${USE_AUTO_SCHEDULER})
add_subdirectory(auto_scheduler)
endif()
