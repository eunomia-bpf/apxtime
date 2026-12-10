/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2024, eunomia-bpf org
 * All rights reserved.
 *
 * Rellume-based x86-64 to LLVM IR Lifter Implementation
 */

#include "rellume_lifter.hpp"
#include "../apx_cpu_features.hpp"

#include <spdlog/spdlog.h>

#include <llvm/IR/Module.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Verifier.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/IR/LegacyPassManager.h>

// LLVM 18+ uses different header for getDefaultTargetTriple
#if LLVM_VERSION_MAJOR >= 18
#include <llvm/TargetParser/Host.h>
#include <llvm/TargetParser/Triple.h>
#else
#include <llvm/Support/Host.h>
#include <llvm/ADT/Triple.h>
#endif

#if __has_include(<rellume/rellume.h>)
#include <rellume/rellume.h>
#define HAVE_RELLUME 1
#else
#define HAVE_RELLUME 0
#endif

#include <mutex>
#include <unordered_map>
#include <sys/mman.h>

namespace bpftime::vm::apx {

// ============================================================================
// Constants
// ============================================================================

// APX register indices (R16-R31 follow after R0-R15)
constexpr int REG_R16 = 16;
constexpr int REG_R23 = 23;
constexpr int REG_R31 = 31;

// XSAVE state component mask for APX extended state
constexpr uint64_t XSAVE_APX_MASK = (1ULL << 19);  // APX state component

// ============================================================================
// SelectiveXSaveManager - Manages XSAVE/XRSTOR for APX registers
// ============================================================================

class SelectiveXSaveManager {
public:
    SelectiveXSaveManager() {
        // Allocate aligned buffer for XSAVE
        xsave_buffer_ = aligned_alloc(64, XSAVE_BUFFER_SIZE);
        if (xsave_buffer_) {
            memset(xsave_buffer_, 0, XSAVE_BUFFER_SIZE);
        }
    }

    ~SelectiveXSaveManager() {
        if (xsave_buffer_) {
            free(xsave_buffer_);
        }
    }

    /**
     * @brief Compute XSAVE mask based on which APX registers are used
     */
    static uint64_t compute_xsave_mask(const std::unordered_set<int>& regs_used) {
        if (regs_used.empty()) {
            return 0;
        }
        // If any R16-R31 are used, we need APX state component
        for (int reg : regs_used) {
            if (reg >= REG_R16 && reg <= REG_R31) {
                return XSAVE_APX_MASK;
            }
        }
        return 0;
    }

    /**
     * @brief Save APX state before executing translated code
     */
    void save_apx_state(uint64_t cpu_state_addr, uint32_t modified_mask) {
        if (!xsave_buffer_) return;

#if defined(__x86_64__) && defined(__GNUC__)
        // Use XSAVE64 with selective mask
        uint32_t eax = static_cast<uint32_t>(XSAVE_APX_MASK);
        uint32_t edx = static_cast<uint32_t>(XSAVE_APX_MASK >> 32);

        asm volatile(
            "xsave64 %0"
            : "=m"(*static_cast<char*>(xsave_buffer_))
            : "a"(eax), "d"(edx)
            : "memory"
        );
#endif
        SPDLOG_TRACE("Saved APX state, mask: {:#x}", modified_mask);
    }

    /**
     * @brief Restore APX state after executing translated code
     */
    void restore_apx_state(uint64_t cpu_state_addr, uint32_t modified_mask) {
        if (!xsave_buffer_) return;

#if defined(__x86_64__) && defined(__GNUC__)
        uint32_t eax = static_cast<uint32_t>(XSAVE_APX_MASK);
        uint32_t edx = static_cast<uint32_t>(XSAVE_APX_MASK >> 32);

        asm volatile(
            "xrstor64 %0"
            :
            : "m"(*static_cast<const char*>(xsave_buffer_)), "a"(eax), "d"(edx)
            : "memory"
        );
#endif
        SPDLOG_TRACE("Restored APX state, mask: {:#x}", modified_mask);
    }

private:
    static constexpr size_t XSAVE_BUFFER_SIZE = 8192;  // Should be enough for APX state
    void* xsave_buffer_ = nullptr;
};

// ============================================================================
// APXCodeCache - Caches translated code with executable memory
// ============================================================================

class APXCodeCache {
public:
    explicit APXCodeCache(size_t max_size) : max_size_(max_size) {
        // Allocate executable memory region
        code_region_ = mmap(nullptr, max_size,
                           PROT_READ | PROT_WRITE | PROT_EXEC,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (code_region_ == MAP_FAILED) {
            code_region_ = nullptr;
            SPDLOG_ERROR("Failed to allocate executable memory for code cache");
        }
    }

    ~APXCodeCache() {
        if (code_region_) {
            munmap(code_region_, max_size_);
        }
    }

    /**
     * @brief Lookup cached code by original address
     */
    void* lookup(uint64_t original_addr) {
        auto it = cache_.find(original_addr);
        if (it != cache_.end()) {
            return it->second.code_ptr;
        }
        return nullptr;
    }

    /**
     * @brief Insert translated code into cache
     */
    void* insert(uint64_t original_addr, const uint8_t* code, size_t size, uint64_t xsave_mask) {
        if (!code_region_ || current_offset_ + size > max_size_) {
            SPDLOG_ERROR("Code cache full or not initialized");
            return nullptr;
        }

        // Copy code to executable region
        void* code_ptr = static_cast<uint8_t*>(code_region_) + current_offset_;
        memcpy(code_ptr, code, size);
        current_offset_ += size;

        // Align to 16 bytes
        current_offset_ = (current_offset_ + 15) & ~15ULL;

        // Store in cache
        CacheEntry entry{code_ptr, size, xsave_mask};
        cache_[original_addr] = entry;

        return code_ptr;
    }

    /**
     * @brief Get XSAVE mask for cached code
     */
    uint64_t get_xsave_mask(uint64_t original_addr) {
        auto it = cache_.find(original_addr);
        if (it != cache_.end()) {
            return it->second.xsave_mask;
        }
        return 0;
    }

    /**
     * @brief Invalidate cached code
     */
    void invalidate(uint64_t original_addr) {
        cache_.erase(original_addr);
    }

private:
    struct CacheEntry {
        void* code_ptr;
        size_t size;
        uint64_t xsave_mask;
    };

    void* code_region_ = nullptr;
    size_t max_size_;
    size_t current_offset_ = 0;
    std::unordered_map<uint64_t, CacheEntry> cache_;
};

// ============================================================================
// RellumeLifter Implementation
// ============================================================================

class RellumeLifter::Impl {
public:
    RellumeConfig config;
    MemoryReadCallback mem_callback;
    SymbolCallback sym_callback;

    APXFeatures apx_features;

    Impl() {
        apx_features = get_cached_apx_features();
    }

#if HAVE_RELLUME
    // rellume memory callback thunk: adapts std::function to
    // RellumeMemAccessCb. Returning 0 signals a read failure to rellume.
    static size_t mem_thunk(size_t addr, uint8_t *buf, size_t len, void *ud)
    {
	auto *self = static_cast<Impl *>(ud);
	if (!self || !self->mem_callback) {
	    return 0;
	}
	return self->mem_callback(addr, buf, len) ? len : 0;
    }

    // Lift guest code at `addr` into `module` using the rellume C API.
    // pc_base is configured so rip-relative guest memory accesses resolve to
    // ORIGINAL runtime addresses regardless of where the JIT copy lands:
    //   pc = base + (orig_pc - base) = orig_pc
    std::optional<llvm::Function *> lift_into(uint64_t addr,
                                              llvm::Module &module)
    {
        LLConfig *cfg = ll_config_new();
        ll_config_set_architecture(cfg, "x86-64");
        ll_config_set_position_independent_code(cfg, true);
        ll_config_set_call_ret_clobber_flags(cfg, true);
        ll_config_enable_verify_ir(cfg, false);
        auto &ctx = module.getContext();
        ll_config_set_pc_base(
            cfg, static_cast<uintptr_t>(addr),
            llvm::wrap(llvm::ConstantInt::get(
                llvm::Type::getInt64Ty(ctx), addr)));

        LLFunc *fn = ll_func_new(llvm::wrap(&module), cfg);
        RellumeMemAccessCb cb = mem_callback ? &Impl::mem_thunk : nullptr;
        int rc = ll_func_decode_cfg(fn, static_cast<uintptr_t>(addr), cb,
                                    this);
        if (rc < 0) {
            SPDLOG_WARN("rellume decode_cfg failed at {:#x} rc={}", addr, rc);
            ll_func_dispose(fn);
            ll_config_free(cfg);
            return std::nullopt;
        }
        LLVMValueRef lifted = ll_func_lift(fn);
        ll_func_dispose(fn);
        ll_config_free(cfg);
        if (!lifted) {
            SPDLOG_WARN("rellume lift failed at {:#x}", addr);
            return std::nullopt;
        }
        auto *entry = llvm::unwrap<llvm::Function>(lifted);
        entry->setName("apx_lifted_entry");
        return entry;
    }
#endif

};

RellumeLifter::RellumeLifter() : impl_(std::make_unique<Impl>()) {}

RellumeLifter::~RellumeLifter() = default;

void RellumeLifter::configure(const RellumeConfig& config) {
    impl_->config = config;
}

void RellumeLifter::set_memory_callback(MemoryReadCallback callback) {
    impl_->mem_callback = std::move(callback);
}

void RellumeLifter::set_symbol_callback(SymbolCallback callback) {
    impl_->sym_callback = std::move(callback);
}

std::optional<APXLiftResult> RellumeLifter::lift(uint64_t entry_addr,
                                                  llvm::LLVMContext& context) {
#if HAVE_RELLUME
    // rellume dereferences the lift address directly when no memory callback
    // is configured — this lifts live process code in place.
    auto module = std::make_unique<llvm::Module>("apx_lifted", context);
    auto entry = impl_->lift_into(entry_addr, *module);
    if (!entry) {
        return std::nullopt;
    }
    APXLiftResult result;
    result.module = std::move(module);
    result.entry_function = *entry;
    result.original_instructions = 0;  // rellume does not report counts
    result.apx_regs_used = apply_apx_optimizations(*result.module);
    result.xsave_mask =
        SelectiveXSaveManager::compute_xsave_mask(result.apx_regs_used);
    result.apx_optimizations = result.apx_regs_used.empty() ? 0 : 1;

    SPDLOG_DEBUG("Lifted function at {:#x} -> {}", entry_addr,
                 result.entry_function->getName().str());
    return result;
#else
    SPDLOG_WARN("Rellume not available, cannot lift {:#x}", entry_addr);
    return std::nullopt;
#endif
}

std::optional<APXLiftResult> RellumeLifter::lift_buffer(const uint8_t* code,
                                                         size_t code_size,
                                                         uint64_t base_addr,
                                                         llvm::LLVMContext& context) {
#if HAVE_RELLUME
    // rellume dereferences the lift address directly; copy the caller-supplied
    // buffer into a private RWX scratch mapping and lift from there.
    size_t span = (code_size + 0xFFF) & ~size_t(0xFFF);
    void* scratch = mmap(nullptr, span, PROT_READ | PROT_WRITE | PROT_EXEC,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (scratch == MAP_FAILED) {
        SPDLOG_ERROR("Failed to map scratch region for lifting");
        return std::nullopt;
    }
    memcpy(scratch, code, code_size);
    auto module = std::make_unique<llvm::Module>("apx_lifted", context);
    auto entry =
        impl_->lift_into(reinterpret_cast<uint64_t>(scratch), *module);
    munmap(scratch, span);
    if (!entry) {
        return std::nullopt;
    }
    APXLiftResult result;
    result.module = std::move(module);
    result.entry_function = *entry;
    result.original_instructions = 0;
    result.apx_regs_used = apply_apx_optimizations(*result.module);
    result.xsave_mask =
        SelectiveXSaveManager::compute_xsave_mask(result.apx_regs_used);
    result.apx_optimizations = result.apx_regs_used.empty() ? 0 : 1;

    SPDLOG_DEBUG("Lifted {} bytes from buffer (base {:#x})", code_size,
                 base_addr);
    return result;
#else
    SPDLOG_WARN("Rellume not available, cannot lift buffer");
    return std::nullopt;
#endif
}

std::unordered_set<int> RellumeLifter::apply_apx_optimizations(llvm::Module& module) {
    std::unordered_set<int> apx_regs;

    if (module.empty()) {
        return apx_regs;
    }

    // Run the standard optimization pipeline over the lifted IR. Whether the
    // machine code actually uses APX encodings (EGPR/NDD/NF) is decided by
    // the TargetMachine that compiles this module (see APXCodeManager).
    llvm::LoopAnalysisManager LAM;
    llvm::FunctionAnalysisManager FAM;
    llvm::CGSCCAnalysisManager CGAM;
    llvm::ModuleAnalysisManager MAM;

    llvm::PassBuilder PB;
    PB.registerModuleAnalyses(MAM);
    PB.registerCGSCCAnalyses(CGAM);
    PB.registerFunctionAnalyses(FAM);
    PB.registerLoopAnalyses(LAM);
    PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

    auto MPM = PB.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O2);
    MPM.run(module, MAM);

    if (impl_->apx_features.can_use_apx()) {
        apx_regs.insert(REG_R16);
    }

    SPDLOG_DEBUG("APX optimization pipeline over {} function(s)",
                 module.getFunctionList().size());

    return apx_regs;
}

std::vector<uint8_t> RellumeLifter::generate_apx_code(llvm::Module& module,
                                                       uint64_t& xsave_mask) {
    std::vector<uint8_t> result;

    // Initialize LLVM targets
    static bool llvm_init = false;
    if (!llvm_init) {
        llvm::InitializeAllTargetInfos();
        llvm::InitializeAllTargets();
        llvm::InitializeAllTargetMCs();
        llvm::InitializeAllAsmPrinters();
        llvm_init = true;
    }

    // Get APX features
    auto features = get_cached_apx_features();
    std::string feature_str = get_llvm_apx_features(features);
    std::string cpu = get_llvm_cpu_target(features);

    // Create target machine with APX features
    std::string error;
    auto triple_str = llvm::sys::getDefaultTargetTriple();
    llvm::Triple triple(triple_str);
    const llvm::Target* target = llvm::TargetRegistry::lookupTarget(triple_str, error);

    if (!target) {
        SPDLOG_ERROR("Failed to get target: {}", error);
        return result;
    }

#if LLVM_VERSION_MAJOR >= 22
    auto target_machine = std::unique_ptr<llvm::TargetMachine>(
        target->createTargetMachine(
            triple,
            cpu,
            feature_str,
            llvm::TargetOptions(),
            llvm::Reloc::PIC_));
#else
    auto target_machine = std::unique_ptr<llvm::TargetMachine>(
        target->createTargetMachine(
            triple_str,
            cpu,
            feature_str,
            llvm::TargetOptions(),
            llvm::Reloc::PIC_));
#endif

    if (!target_machine) {
        SPDLOG_ERROR("Failed to create target machine");
        return result;
    }

    // Set data layout
    module.setDataLayout(target_machine->createDataLayout());
#if LLVM_VERSION_MAJOR >= 22
    module.setTargetTriple(triple);
#else
    module.setTargetTriple(triple_str);
#endif

    // Run optimization passes
    llvm::LoopAnalysisManager LAM;
    llvm::FunctionAnalysisManager FAM;
    llvm::CGSCCAnalysisManager CGAM;
    llvm::ModuleAnalysisManager MAM;

    llvm::PassBuilder PB(target_machine.get());
    PB.registerModuleAnalyses(MAM);
    PB.registerCGSCCAnalyses(CGAM);
    PB.registerFunctionAnalyses(FAM);
    PB.registerLoopAnalyses(LAM);
    PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

    auto MPM = PB.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3);
    MPM.run(module, MAM);

    // Generate object code
    llvm::SmallVector<char, 0> obj_stream;
    {
        llvm::raw_svector_ostream OS(obj_stream);
        llvm::legacy::PassManager PM;

#if LLVM_VERSION_MAJOR >= 18
        auto file_type = llvm::CodeGenFileType::ObjectFile;
#else
        auto file_type = llvm::CGFT_ObjectFile;
#endif

        if (target_machine->addPassesToEmitFile(PM, OS, nullptr, file_type)) {
            SPDLOG_ERROR("Failed to add emit passes");
            return result;
        }

        PM.run(module);
    }

    result.assign(obj_stream.begin(), obj_stream.end());

    // Set xsave mask based on APX usage
    xsave_mask = features.can_use_apx() ? XSAVE_APX_MASK : 0;

    SPDLOG_DEBUG("Generated {} bytes of APX code", result.size());
    return result;
}

// ============================================================================
// APXDBT Implementation
// ============================================================================

class APXDBT::Impl {
public:
    RellumeLifter lifter;
    APXCodeCache code_cache;
    SelectiveXSaveManager xsave_manager;

    APXFeatures apx_features;
    Stats stats = {};
    std::mutex mutex;

    std::unique_ptr<llvm::LLVMContext> context;

    Impl() : code_cache(64 * 1024 * 1024) {
        apx_features = get_cached_apx_features();
        context = std::make_unique<llvm::LLVMContext>();

        // Configure lifter for APX
        RellumeConfig config;
        config.enable_apx = apx_features.can_use_apx();
        config.enable_ndd = apx_features.has_ndd;
        config.enable_nf = apx_features.has_nf;
        lifter.configure(config);
    }
};

APXDBT::APXDBT() : impl_(std::make_unique<Impl>()) {}
APXDBT::~APXDBT() = default;

void* APXDBT::translate(uint64_t original_addr,
                        const uint8_t* code,
                        size_t code_size) {
    std::lock_guard<std::mutex> lock(impl_->mutex);

    // Check cache first
    void* cached = impl_->code_cache.lookup(original_addr);
    if (cached) {
        impl_->stats.cache_hits++;
        return cached;
    }

    impl_->stats.cache_misses++;

    // Lift and translate
    auto result = impl_->lifter.lift_buffer(code, code_size,
                                            original_addr,
                                            *impl_->context);
    if (!result) {
        SPDLOG_ERROR("Failed to lift code at {:#x}", original_addr);
        return nullptr;
    }

    // Generate APX native code
    uint64_t xsave_mask;
    auto apx_code = impl_->lifter.generate_apx_code(*result->module, xsave_mask);

    if (apx_code.empty()) {
        SPDLOG_ERROR("Failed to generate APX code");
        return nullptr;
    }

    // Insert into cache
    void* exec_ptr = impl_->code_cache.insert(original_addr,
                                              apx_code.data(),
                                              apx_code.size(),
                                              xsave_mask);

    impl_->stats.translations++;
    impl_->stats.apx_optimizations += result->apx_optimizations;

    return exec_ptr;
}

uint64_t APXDBT::execute(uint64_t original_addr, APXCpuState& cpu_state) {
    // Get translated code
    void* code_ptr = impl_->code_cache.lookup(original_addr);
    if (!code_ptr) {
        SPDLOG_ERROR("No translation found for {:#x}", original_addr);
        return 0;
    }

    // Get XSAVE mask for this code
    uint64_t xsave_mask = impl_->code_cache.get_xsave_mask(original_addr);

    // Save APX state if needed
    if (xsave_mask != 0) {
        // Compute which R16-R31 might be modified
        uint32_t modified_mask = 0xFFFF;  // Conservative: all R16-R31

        impl_->xsave_manager.save_apx_state(
            reinterpret_cast<uint64_t>(&cpu_state),
            modified_mask);

        impl_->stats.xsave_calls++;
    }

    // Execute translated code
    using TranslatedFunc = void (*)(APXCpuState*);
    auto func = reinterpret_cast<TranslatedFunc>(code_ptr);
    func(&cpu_state);

    // Restore APX state
    if (xsave_mask != 0) {
        impl_->xsave_manager.restore_apx_state(
            reinterpret_cast<uint64_t>(&cpu_state),
            0xFFFF);
    }

    return cpu_state.rip;
}

void APXDBT::invalidate(uint64_t original_addr) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->code_cache.invalidate(original_addr);
}

bool APXDBT::is_apx_enabled() const {
    return impl_->apx_features.can_use_apx();
}

APXDBT::Stats APXDBT::get_stats() const {
    return impl_->stats;
}

} // namespace bpftime::vm::apx
