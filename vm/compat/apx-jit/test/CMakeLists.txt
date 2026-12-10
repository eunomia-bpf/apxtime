# Unit tests for APX JIT module

# Find GTest
find_package(GTest REQUIRED)

# Find LLVM
find_package(LLVM REQUIRED CONFIG)
# Link the shared libLLVM-22 (distro static archives are not consumable)
set(LLVM_LINK_LLVM_DYLIB ON)

# Get LLVM libraries
llvm_map_components_to_libnames(llvm_libs
  Core
  Support
  Target
  X86CodeGen
  X86AsmParser
  X86Desc
  X86Info
  OrcJIT
  MCJIT
  native
  nativecodegen
  MCDisassembler
  X86Disassembler
)

# APX Feature Detection Tests
add_executable(apx_feature_test apx_feature_test.cpp)

target_link_libraries(apx_feature_test
    PRIVATE
        bpftime_apx_jit
        ${LLVM_LIBS_DYLIB}
        GTest::gtest
        GTest::gtest_main
        spdlog::spdlog
)

target_include_directories(apx_feature_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${LLVM_INCLUDE_DIRS}
)

target_compile_definitions(apx_feature_test PRIVATE ${LLVM_DEFINITIONS})
target_link_options(apx_feature_test PRIVATE "-Wl,-rpath,/usr/lib/llvm-22/lib")

# Register with CTest
include(GoogleTest)
gtest_discover_tests(apx_feature_test)

# Lifting + ORC recompilation tests (run under SDE for APX execution)
add_executable(apx_lifter_test apx_lifter_test.cpp)
target_link_libraries(apx_lifter_test
    PRIVATE
        "-Wl,--whole-archive" bpftime_apx_jit "-Wl,--no-whole-archive"
        ${LLVM_LIBS_DYLIB}
        GTest::gtest
        GTest::gtest_main
        spdlog::spdlog
        pthread
        dl
)
target_include_directories(apx_lifter_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${LLVM_INCLUDE_DIRS}
)
target_compile_definitions(apx_lifter_test PRIVATE ${LLVM_DEFINITIONS})
target_link_options(apx_lifter_test PRIVATE "-Wl,-rpath,/usr/lib/llvm-22/lib")
gtest_discover_tests(apx_lifter_test)

# Hot-patch detour tests (x86-64 patching, APX-independent — runs on host)
add_executable(apx_patch_test apx_patch_test.cpp)
target_link_libraries(apx_patch_test
    PRIVATE
        "-Wl,--whole-archive" bpftime_apx_jit "-Wl,--no-whole-archive"
        ${LLVM_LIBS_DYLIB}
        GTest::gtest
        GTest::gtest_main
        spdlog::spdlog
        pthread
        dl
)
target_include_directories(apx_patch_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${LLVM_INCLUDE_DIRS}
)
target_compile_definitions(apx_patch_test PRIVATE ${LLVM_DEFINITIONS})
target_link_options(apx_patch_test PRIVATE "-Wl,-rpath,/usr/lib/llvm-22/lib")
gtest_discover_tests(apx_patch_test)

# eBPF apx_llvm factory + AOT encoding tests (run under SDE for APX)
add_executable(apx_ebpf_jit_test apx_ebpf_jit_test.cpp)
target_link_libraries(apx_ebpf_jit_test
    PRIVATE
        "-Wl,--whole-archive" bpftime_apx_jit "-Wl,--no-whole-archive"
        "-Wl,--whole-archive" bpftime_llvm_vm "-Wl,--no-whole-archive"
        ${LLVM_LIBS_DYLIB}
        GTest::gtest
        GTest::gtest_main
        spdlog::spdlog
        pthread
        dl
)
target_include_directories(apx_ebpf_jit_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
        ${CMAKE_CURRENT_SOURCE_DIR}/../../compat/include
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${LLVM_INCLUDE_DIRS}
)
target_compile_definitions(apx_ebpf_jit_test PRIVATE ${LLVM_DEFINITIONS})
target_link_options(apx_ebpf_jit_test PRIVATE "-Wl,-rpath,/usr/lib/llvm-22/lib")
gtest_discover_tests(apx_ebpf_jit_test)
