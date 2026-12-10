# APX-aware JIT backend for bpftime
# This module provides APX (Advanced Performance Extensions) optimizations
# for the LLVM JIT when running on APX-capable Intel CPUs.

cmake_minimum_required(VERSION 3.16)

project(bpftime_apx_jit
  VERSION 1.0.0
  DESCRIPTION "APX-aware LLVM JIT backend for bpftime"
  LANGUAGES CXX
)

# Option to enable/disable APX JIT
option(BPFTIME_ENABLE_APX_JIT "Enable APX-aware JIT backend" ON)

if(NOT BPFTIME_ENABLE_APX_JIT)
  message(STATUS "APX JIT backend disabled")
  return()
endif()

# Find required packages
find_package(LLVM REQUIRED CONFIG)
# Link the shared libLLVM-22 (distro static archives are not consumable)
set(LLVM_LINK_LLVM_DYLIB ON)

message(STATUS "APX JIT: Found LLVM ${LLVM_PACKAGE_VERSION}")
message(STATUS "APX JIT: Using LLVMConfig.cmake in: ${LLVM_DIR}")

# Check LLVM version - APX requires LLVM 18+ for full support
if(LLVM_VERSION_MAJOR LESS 15)
  message(WARNING "APX JIT: LLVM ${LLVM_VERSION_MAJOR} may have limited APX support. LLVM 18+ recommended.")
endif()

# Option to enable Rellume-based x86-64 lifter
option(BPFTIME_APX_ENABLE_RELLUME "Enable Rellume-based x86-64 to LLVM IR lifter" ON)

# Try to find Rellume
# APX JIT library sources
set(APX_JIT_SOURCES
  apx_cpu_features.cpp
  compat_apx_llvm.cpp
  apx_hotpath_manager.cpp
  apx_code_manager.cpp
)

# Add lifter sources
set(APX_LIFTER_SOURCES
  lifter/rellume_lifter.cpp
)

# Create APX JIT library
add_library(bpftime_apx_jit STATIC ${APX_JIT_SOURCES} ${APX_LIFTER_SOURCES})

# Object form of the factory-registration TU, embedded by the preload agent
# (same pattern as bpftime_llvm_vm_obj in llvm-vm)
add_library(bpftime_apx_jit_factory_obj OBJECT compat_apx_llvm.cpp)
add_dependencies(bpftime_apx_jit_factory_obj bpftime_vm_compat spdlog::spdlog)
target_include_directories(bpftime_apx_jit_factory_obj PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../include
  ${SPDLOG_INCLUDE}
  ${LLVM_INCLUDE_DIRS})
target_compile_definitions(bpftime_apx_jit_factory_obj PRIVATE
  ${LLVM_DEFINITIONS} SPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_INFO)
target_compile_features(bpftime_apx_jit_factory_obj PUBLIC cxx_std_20)
add_library(bpftime_apx_jit_obj ALIAS bpftime_apx_jit_factory_obj)

# Include directories
target_include_directories(bpftime_apx_jit
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/lifter
    ${LLVM_INCLUDE_DIRS}
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

# Rellume integration: vendored copy at third_party/rellume is built with
# meson (see VENDORED.md there). Only the x86_64 architecture is enabled and
# only the library target is built (tests/examples lag LLVM 22 API changes).
set(RELLUME_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/rellume)
set(RELLUME_BUILD_DIR ${CMAKE_BINARY_DIR}/third_party/rellume-build)
set(HAVE_RELLUME FALSE)

if(BPFTIME_APX_ENABLE_RELLUME AND EXISTS ${RELLUME_SRC_DIR}/meson.build)
  find_program(MESON_EXE meson)
  find_program(NINJA_EXE ninja)
  if(MESON_EXE AND NINJA_EXE)
    message(STATUS "APX JIT: Building vendored rellume with meson at ${RELLUME_BUILD_DIR}")
    # meson must find the SAME llvm-config as this CMake project (meson picks
    # llvm-config from PATH; LLVM_TOOLS_BINARY_DIR points at the matching bin/)
    execute_process(
      COMMAND ${CMAKE_COMMAND} -E env
              "PATH=${LLVM_TOOLS_BINARY_DIR}:$ENV{PATH}"
              ${MESON_EXE} setup ${RELLUME_BUILD_DIR} ${RELLUME_SRC_DIR}
              -Dwith_x86_64=true -Dwith_rv64=false -Dwith_aarch64=false
              --buildtype=debugoptimized --default-library=static
              --reconfigure
      RESULT_VARIABLE rellume_setup_rc)
    if(rellume_setup_rc EQUAL 0)
      execute_process(
        COMMAND ${NINJA_EXE} -C ${RELLUME_BUILD_DIR}
                src/librellume.a subprojects/fadec/libfadec.a
        RESULT_VARIABLE rellume_build_rc)
      if(rellume_build_rc EQUAL 0)
        # Unified include tree: rellume.h + generated cpustruct .inc under rellume/
        file(MAKE_DIRECTORY ${RELLUME_BUILD_DIR}/include-shim/rellume)
        file(COPY ${RELLUME_SRC_DIR}/include/rellume/rellume.h
             DESTINATION ${RELLUME_BUILD_DIR}/include-shim/rellume)
        foreach(inc cpustruct-x86_64.inc cpustruct-x86_64-private.inc)
          if(EXISTS ${RELLUME_BUILD_DIR}/data/rellume/${inc})
            file(COPY ${RELLUME_BUILD_DIR}/data/rellume/${inc}
                 DESTINATION ${RELLUME_BUILD_DIR}/include-shim/rellume)
          endif()
        endforeach()
        add_library(rellume STATIC IMPORTED GLOBAL)
        set_target_properties(rellume PROPERTIES
          IMPORTED_LOCATION ${RELLUME_BUILD_DIR}/src/librellume.a
          INTERFACE_LINK_LIBRARIES ${RELLUME_BUILD_DIR}/subprojects/fadec/libfadec.a
          INTERFACE_INCLUDE_DIRECTORIES ${RELLUME_BUILD_DIR}/include-shim)
        set(HAVE_RELLUME TRUE)
        message(STATUS "APX JIT: Rellume static lib ready")
      else()
        message(WARNING "APX JIT: rellume ninja build failed (${rellume_build_rc})")
      endif()
    else()
      message(WARNING "APX JIT: rellume meson setup failed (${rellume_setup_rc}); lifting disabled")
    endif()
  else()
    message(WARNING "APX JIT: meson/ninja not found; rellume lifting disabled")
  endif()
endif()

if(HAVE_RELLUME)
  target_link_libraries(bpftime_apx_jit PUBLIC rellume)
  target_compile_definitions(bpftime_apx_jit PRIVATE HAVE_RELLUME=1)
else()
  message(STATUS "APX JIT: Rellume not available, using fallback lifter")
endif()

# LLVM definitions
target_compile_definitions(bpftime_apx_jit PRIVATE ${LLVM_DEFINITIONS})

# Link against the shared libLLVM-22. Ubuntu does not export a shared
# IMPORTED target from LLVMExports.cmake and its static archives are not
# consumable (missing User allocation symbols), so link the .so directly.
set(LLVM_LIBS_DYLIB "-L${LLVM_LIBRARY_DIRS}" "-lLLVM-22"
    "-Wl,-rpath,${LLVM_LIBRARY_DIRS}")

target_link_libraries(bpftime_apx_jit
  PUBLIC
    ${LLVM_LIBS_DYLIB}
  PRIVATE
    spdlog::spdlog
)

# Compiler features
target_compile_features(bpftime_apx_jit PUBLIC cxx_std_20)

# Platform-specific settings
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  message(STATUS "APX JIT: Building for x86_64 with CPUID support")
  target_compile_definitions(bpftime_apx_jit PRIVATE BPFTIME_HAS_X86_CPUID=1)
else()
  message(STATUS "APX JIT: Building for ${CMAKE_SYSTEM_PROCESSOR} - APX features unavailable")
endif()

# Compiler-specific flags for APX support
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "14.0")
    message(STATUS "APX JIT: GCC ${CMAKE_CXX_COMPILER_VERSION} has APX inline asm support")
    target_compile_definitions(bpftime_apx_jit PRIVATE BPFTIME_COMPILER_SUPPORTS_APX_ASM=1)
  endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL "19.0")
    message(STATUS "APX JIT: Clang ${CMAKE_CXX_COMPILER_VERSION} has APX inline asm support")
    target_compile_definitions(bpftime_apx_jit PRIVATE BPFTIME_COMPILER_SUPPORTS_APX_ASM=1)
  endif()
endif()

# Install targets
install(TARGETS bpftime_apx_jit
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)

install(FILES
  apx_cpu_features.hpp
  compat_apx_llvm.hpp
  apx_hotpath_manager.hpp
  lifter/rellume_lifter.hpp
  DESTINATION include/bpftime/apx
)

# Unit tests
if(BPFTIME_ENABLE_UNIT_TESTING)
  add_subdirectory(test)
endif()

# Benchmarks
add_subdirectory(benchmark)
