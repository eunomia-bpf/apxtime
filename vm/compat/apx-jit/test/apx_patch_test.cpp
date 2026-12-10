// SPDX-License-Identifier: MIT
// Hot-patch detour tests — x86-64 patching logic, APX-independent.
#include <gtest/gtest.h>
#include <cstdint>
#include <cstring>
#include "apx_hotpath_manager.hpp"

using namespace bpftime::vm::apx;

extern "C" __attribute__((noinline)) int64_t patch_target(int64_t a, int64_t b)
{
	return a * 3 + b;
}
extern "C" __attribute__((noinline)) int64_t patch_target2(int64_t a, int64_t b)
{
	return a * 3 + b + 1;
}

TEST(HotPatch, ProbeAndApplyDetour)
{
	// volatile function pointer: the compiler must not CSE identical calls
	// across the patch/restore transitions (it cannot see self-modification)
	int64_t (*volatile tp)(int64_t, int64_t) = patch_target;

	// probe: find a safe overwrite boundary at &patch_target
	size_t n = probe_patch_site(reinterpret_cast<uint8_t *>(&patch_target));
	ASSERT_GT(n, size_t(0));
	ASSERT_GE(n, size_t(14));

	// Redirect patch_target -> patch_target2 (same ABI, +1 semantics)
	uint8_t saved[64];
	ASSERT_TRUE(apply_detour(reinterpret_cast<uint8_t *>(&patch_target),
				  reinterpret_cast<void *>(&patch_target2),
				  n, saved, sizeof(saved)));

	// Original call now executes patch_target2
	EXPECT_EQ(tp(5, 1), 5 * 3 + 1 + 1);
	EXPECT_EQ(tp(0, 0), 1);

	// Restore
	restore_detour(reinterpret_cast<uint8_t *>(&patch_target), saved, n);
	EXPECT_EQ(tp(5, 1), 16);
	EXPECT_EQ(tp(2, 3), 9);
}
