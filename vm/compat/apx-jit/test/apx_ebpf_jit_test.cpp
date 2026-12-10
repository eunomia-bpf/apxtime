// SPDX-License-Identifier: MIT
// eBPF JIT through the apx_llvm VM factory — run under SDE: sde64 -future -- ...
#include <gtest/gtest.h>
#include <cstdlib>
#include "bpftime_vm_compat.hpp"

// r0 = 42 ; exit  (deterministic return value)
static const uint8_t PROG[] = {
    0xb7, 0x00, 0x00, 0x00, 0x2a, 0x00, 0x00, 0x00, // r0 = 42
    0x95, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // exit
};

TEST(ApxEbpfJit, FactoryAndExec)
{
    ::setenv("BPFTIME_APX_ENABLED", "1", 1);
    auto vm = bpftime::vm::compat::create_vm_instance("apx_llvm");
    ASSERT_NE(vm, nullptr);
    ASSERT_EQ(vm->load_code(PROG, sizeof(PROG)), 0);
    auto fn = vm->compile();
    ASSERT_TRUE(fn.has_value());
    uint64_t mem = 0;
    uint64_t ret = 0;
    ASSERT_EQ(vm->exec(&mem, sizeof(mem), ret), 0);
    EXPECT_EQ(ret, 42);
}

TEST(ApxEbpfJit, AotWithApx)
{
    ::setenv("BPFTIME_LLVM_CPU", "generic", 1);
    ::setenv("BPFTIME_LLVM_FEATURES", "+egpr,+ndd,+nf", 1);
    auto vm = bpftime::vm::compat::create_vm_instance("llvm");
    ASSERT_NE(vm, nullptr);
    ASSERT_EQ(vm->load_code(PROG, sizeof(PROG)), 0);
    auto obj = vm->do_aot_compile(false);
    ASSERT_FALSE(obj.empty());
    // REX2 (0xd5) or EVEX (0x62) leading bytes present in the AOT object
    bool apx_encoding = false;
    for (size_t i = 0; i + 1 < obj.size(); i++) {
        if (obj[i] == 0xd5 || obj[i] == 0x62) {
            apx_encoding = true;
            break;
        }
    }
    EXPECT_TRUE(apx_encoding) << "AOT object lacks APX encodings";
}
