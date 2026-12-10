# Vendored rellume

Source: https://github.com/aengelke/rellume
Commit: 62a32d40154ef4735c2ee230ee090c12375e695b (master, 2025-06)
License: LGPL-2.1 (see LICENSE)
Reason for vendoring: LLVM 22 compat patches may be needed; CMake bridge in
vm/compat/apx-jit/CMakeLists.txt builds it with meson.

Local patches:
- `src/callconv.cc`: guard `ToArch()` RV64/AArch64 cases with
  `RELLUME_WITH_RV64`/`RELLUME_WITH_AARCH64` (upstream breaks on
  single-architecture builds).

Subprojects:
- `subprojects/fadec`: vendored from https://github.com/aengelke/fadec
  (x86-64 instruction decoder required by rellume; upstream clones it as a
  meson subproject).

Build notes: only the x86_64 architecture is enabled; build the library
target `src/librellume.a` (tests/examples are not built — they lag LLVM 22
API changes).
