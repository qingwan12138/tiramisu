get_target_property(runtime_includes Halide::Runtime INTERFACE_INCLUDE_DIRECTORIES)
find_path(RISCV_HALIDE_INCLUDE HalideBuffer.h HINTS ${runtime_includes} NO_DEFAULT_PATH REQUIRED)

if (WITH_RISCV_TESTS)
    add_executable(riscv_aot_generator generator.cpp)
    target_link_libraries(riscv_aot_generator PRIVATE tiramisu)
    foreach(platform IN ITEMS host rv64)
        add_test(NAME riscv_aot_${platform}
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/run.sh"
                    "$<TARGET_FILE:riscv_aot_generator>" "${RISCV_HALIDE_INCLUDE}"
                    "${platform}" "${CMAKE_CURRENT_BINARY_DIR}/${platform}")
        set_tests_properties(riscv_aot_${platform} PROPERTIES TIMEOUT 180 LABELS riscv)
    endforeach()
endif()

if (WITH_RVV_TESTS)
    add_executable(rvv_generator rvv_generator.cpp)
    target_link_libraries(rvv_generator PRIVATE tiramisu)
    add_test(NAME rvv_x100
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/rvv.sh"
                "$<TARGET_FILE:rvv_generator>" "${RISCV_HALIDE_INCLUDE}"
                "${CMAKE_CURRENT_BINARY_DIR}/x100")
    add_executable(rvv_types_generator rvv_types_generator.cpp)
    target_link_libraries(rvv_types_generator PRIVATE tiramisu)
    add_test(NAME rvv_x100_types
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/rvv-types.sh"
                "$<TARGET_FILE:rvv_types_generator>" "${RISCV_HALIDE_INCLUDE}"
                "${CMAKE_CURRENT_BINARY_DIR}/x100/types")
    set_tests_properties(rvv_x100 rvv_x100_types PROPERTIES TIMEOUT 180 LABELS "riscv;rvv")
endif()
