// SPDX-License-Identifier: MIT
// Tests for rellume lifting + ORC-based APX recompilation.
// NOTE: APX-feature JIT output traps (SIGILL) on non-APX hosts.
// Run under SDE:  sde64 -future -- ./apx_lifter_test

#include <gtest/gtest.h>
#include <spdlog/spdlog.h>

#include <cstdint>

#include "apx_code_manager.hpp"
#include "apx_cpu_features.hpp"

using namespace bpftime::vm::apx;

namespace {
// Guest function (x86-64): max(a, b) — the canonical rellume example.
//   mov rax, rdi ; cmp rdi, rsi ; jge +3 ; mov rax, rsi ; ret
const uint8_t GUEST_MAX[] = { 0x48, 0x89, 0xf8, 0x48, 0x39, 0xf7,
			      0x7d, 0x03, 0x48, 0x89, 0xf0, 0xc3 };
} // namespace

// noinline+default-visibility so it has a stable prologue to lift
extern "C" __attribute__((noinline)) uint64_t guest_sum4(const uint64_t *p)
{
	return p[0] + p[1] + p[2] + p[3];
}

namespace {
using SysV6 = int64_t (*)(int64_t, int64_t, int64_t, int64_t, int64_t,
			  int64_t);
} // namespace

TEST(ApxCodeManager, TranslateBufferMax)
{
	APXCodeManager mgr;
	ASSERT_TRUE(mgr.initialize());
	auto *fn = mgr.translate_buffer(GUEST_MAX, sizeof(GUEST_MAX), 0,
					"apx_wrap_max");
	ASSERT_NE(fn, nullptr);
	auto f = reinterpret_cast<SysV6>(fn);
	EXPECT_EQ(f(3, 7, 0, 0, 0, 0), 7);
	EXPECT_EQ(f(9, 2, 0, 0, 0, 0), 9);
	EXPECT_EQ(f(-5, -2, 0, 0, 0, 0), -2); // jge: signed compare
}

TEST(ApxCodeManager, TranslateLiveFunction)
{
	// Lift a real process function directly from memory.
	APXCodeManager mgr;
	ASSERT_TRUE(mgr.initialize());
	static const uint64_t data[4] = { 1, 2, 3, 4 };
	auto *fn = mgr.translate_live(reinterpret_cast<uint64_t>(&guest_sum4),
				      "apx_wrap_sum4");
	ASSERT_NE(fn, nullptr);
	auto f = reinterpret_cast<SysV6>(fn);
	EXPECT_EQ(f(reinterpret_cast<int64_t>(data), 0, 0, 0, 0, 0), 10);
}
