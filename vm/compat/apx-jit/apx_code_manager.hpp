/* SPDX-License-Identifier: MIT
 *
 * APX Code Manager
 *
 * Owns an ORC LLJIT instance configured with APX target features and
 * provides lift -> optimize -> JITLink-load -> lookup for x86-64 functions.
 */

#ifndef _BPFTIME_APX_CODE_MANAGER_HPP
#define _BPFTIME_APX_CODE_MANAGER_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace bpftime::vm::apx {

/**
 * @brief Lift-and-recompile engine for APX DBT
 *
 * translate_live/translate_buffer lift the guest function with rellume,
 * generate a SysV-ABI wrapper in IR
 * (int64_t wrapper(rdi, rsi, rdx, rcx, r8, r9)), run the O2 pipeline, and
 * load via LLJIT::addIRModule (JITLink relocates + links). The returned
 * pointer has standard x86-64 SysV ABI: patch sites jump here directly and
 * the return value is the guest RAX.
 */
class APXCodeManager {
public:
    APXCodeManager();
    ~APXCodeManager();

    /// Build the LLJIT instance (APX features when available+enabled).
    /// @return false if the JIT could not be created
    bool initialize();

    /// Whether APX features are used for code generation
    bool is_apx_active() const;

    /// Lift the function at src_addr directly from process memory.
    /// @param src_addr guest function address (also used as rellume pc_base)
    /// @param symbol   symbol name for the SysV-ABI wrapper
    /// @return wrapper entry, or nullptr on failure
    void *translate_live(uint64_t src_addr, const std::string &symbol);

    /// Lift from a caller-held buffer (copied to scratch memory).
    /// @param pc_base_addr original virtual base for rip-relative refs
    void *translate_buffer(const uint8_t *code, size_t size,
                           uint64_t pc_base_addr, const std::string &symbol);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace bpftime::vm::apx

#endif // _BPFTIME_APX_CODE_MANAGER_HPP
