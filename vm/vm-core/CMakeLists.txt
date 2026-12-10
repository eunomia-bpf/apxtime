cmake_minimum_required(VERSION 3.15)

add_library(bpftime_vm STATIC ./src/ebpf-vm.cpp)

target_include_directories(bpftime_vm PRIVATE ./include INTERFACE ./include)


if(${BPFTIME_LLVM_JIT})
  add_dependencies(bpftime_vm bpftime_vm_compat spdlog "bpftime_llvm_vm")
  target_link_libraries(bpftime_vm PUBLIC bpftime_vm_compat spdlog "bpftime_llvm_vm")
endif()

if(${BPFTIME_UBPF_JIT})
  add_dependencies(bpftime_vm bpftime_vm_compat spdlog "bpftime_ubpf_vm")
  target_link_libraries(bpftime_vm PUBLIC bpftime_vm_compat spdlog "bpftime_ubpf_vm")
endif()


# APX-aware VM backend (registered via the "apx_llvm" VM factory)
if(TARGET bpftime_apx_jit)
  add_dependencies(bpftime_vm bpftime_apx_jit)
  target_link_libraries(bpftime_vm PUBLIC bpftime_apx_jit)
endif()
