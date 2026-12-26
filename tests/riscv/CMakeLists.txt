add_executable(riscv_aot_generator generator.cpp)
target_link_libraries(riscv_aot_generator PRIVATE tiramisu)

get_target_property(runtime_includes Halide::Runtime INTERFACE_INCLUDE_DIRECTORIES)
find_path(RISCV_HALIDE_INCLUDE HalideBuffer.h HINTS ${runtime_includes} NO_DEFAULT_PATH REQUIRED)

foreach(platform IN ITEMS host rv64)
    add_test(NAME riscv_aot_${platform}
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/run.sh"
                "$<TARGET_FILE:riscv_aot_generator>" "${RISCV_HALIDE_INCLUDE}"
                "${platform}" "${CMAKE_CURRENT_BINARY_DIR}/${platform}")
    set_tests_properties(riscv_aot_${platform} PROPERTIES TIMEOUT 180 LABELS riscv)
endforeach()
