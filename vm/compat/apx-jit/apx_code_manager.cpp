/* SPDX-License-Identifier: MIT
 *
 * APX Code Manager implementation
 */

#include "apx_code_manager.hpp"
#include "apx_cpu_features.hpp"
#include "lifter/rellume_lifter.hpp"

#include <spdlog/spdlog.h>

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/TargetParser/Host.h>
#include <llvm/TargetParser/Triple.h>

namespace bpftime::vm::apx {

// ---------------------------------------------------------------------------
// Guest CPU-state layout (rellume cpustruct-x86_64.json), in i64 slot indices:
//   0:rip 1:rax 2:rcx 3:rdx 4:rbx 5:rsp 6:rbp 7:rsi 8:rdi
//   9:r8 10:r9 11:r10 12:r11 13:r12 14:r13 15:r14 16:r15
//   17: flag bytes (0x88..0x8f: zf sf pf cf of af df pad)
//   18:fsbase 19:gsbase 20+: xmm0-15 (untouched by the wrapper)
// ---------------------------------------------------------------------------
namespace {
constexpr unsigned CPU_SLOTS = 52;          // 416 bytes
constexpr unsigned SLOT_RIP = 0;
constexpr unsigned SLOT_RAX = 1;
constexpr unsigned SLOT_RCX = 2;
constexpr unsigned SLOT_RDX = 3;
constexpr unsigned SLOT_RSP = 5;
constexpr unsigned SLOT_RBP = 6;
constexpr unsigned SLOT_RSI = 7;
constexpr unsigned SLOT_RDI = 8;
constexpr unsigned SLOT_R8 = 9;
constexpr unsigned SLOT_R9 = 10;
constexpr unsigned SLOT_FLAGS = 17;         // 0x88..0x8f
constexpr unsigned GUEST_STACK_SLOTS = 512; // 4 KiB private guest stack
} // namespace

class APXCodeManager::Impl {
public:
    std::unique_ptr<llvm::orc::LLJIT> jit;
    bool apx_active = false;

    bool initialize()
    {
        using namespace llvm;
        using namespace llvm::orc;
        // Register the x86 target (extern "C" symbols from TargetSelect.h).
        // Covers JIT codegen and the MC disassembler used for patch probing.
        static bool target_registered = []() {
            LLVMInitializeX86TargetInfo();
            LLVMInitializeX86Target();
            LLVMInitializeX86TargetMC();
            LLVMInitializeX86AsmParser();
            LLVMInitializeX86AsmPrinter();
            LLVMInitializeX86Disassembler();
            return true;
        }();
        (void)target_registered;
        auto features = get_cached_apx_features();
        apx_active = features.can_use_apx() && is_apx_enabled_by_env();
        std::string cpu = "generic";
        std::string feat_str;
        if (apx_active) {
            feat_str = get_llvm_apx_features(features);
            cpu = get_llvm_cpu_target(features);
            SPDLOG_INFO("APX CodeManager: target cpu={} features={}", cpu,
                        feat_str);
        }
        // (extra parens avoid the most-vexing-parse under clang)
        JITTargetMachineBuilder builder(
            Triple{llvm::sys::getProcessTriple()});
        builder.setCPU(cpu);
        if (!feat_str.empty()) {
            builder.setFeatures(feat_str);
        }
        builder.setRelocationModel(Reloc::PIC_);
        builder.setCodeModel(CodeModel::Small);
        auto jit_exp =
            LLJITBuilder().setJITTargetMachineBuilder(std::move(builder)).create();
        if (!jit_exp) {
            SPDLOG_ERROR("APX CodeManager: LLJIT creation failed: {}",
                         toString(jit_exp.takeError()));
            return false;
        }
        jit = std::move(*jit_exp);
        return true;
    }

    /// Shared path: add wrapper to the lifted module, optimize, load via
    /// JITLink, look up the wrapper symbol.
    void *finish_translation(std::unique_ptr<llvm::LLVMContext> ctx,
                             std::unique_ptr<llvm::Module> module,
                             uint64_t pc_base, const std::string &symbol)
    {
        llvm::Function *lifted =
            module->getFunction("apx_lifted_entry");
        if (!lifted) {
            SPDLOG_ERROR("APX CodeManager: lifted entry missing for {}",
                         symbol);
            return nullptr;
        }
        // Rename the rellume entry and build the SysV-ABI wrapper
        lifted->setName(symbol + ".lifted");
        build_wrapper(*module, *lifted, pc_base, symbol);

        // Pin the module to the JIT's code model BEFORE running the
        // optimization pipeline (layout-dependent passes assert otherwise)
        module->setTargetTriple(jit->getTargetTriple());
        module->setDataLayout(jit->getDataLayout());

        // Temporary diagnostics (APX_DEBUG_DUMP=1): dump + verify pre-pipeline
        if (::getenv("APX_DEBUG_DUMP")) {
            std::string verrs;
            llvm::raw_string_ostream vos(verrs);
            for (auto &F : *module) {
                bool bad = llvm::verifyFunction(F, &vos);
                SPDLOG_WARN("DBG fn={} bad={}\n{}", F.getName().str(),
                            (int)bad, vos.str());
                vos.flush();
            }
            llvm::errs() << "=== PRE-PIPELINE MODULE ===\n";
            module->print(llvm::errs(), nullptr);
        }

        // Default O3 pipeline over the lifted IR (rellume output is
        // unoptimized). NOTE: this was temporarily a hand-picked
        // SAFE_PIPELINE while bpftime linked the clangir fork — that build
        // had a deterministic AnalysisManager/use-list defect (instcombine
        // and friends crashed on lifted IR; default pipelines were unusable).
        // bpftime now links official LLVM 22.1.8, where the default pipeline
        // handles rellume IR cleanly.
        {
            // Declaration order matters: destroyed in reverse, so MAM (whose
            // results reference the inner managers through cross-registered
            // proxies) must die FIRST.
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
            auto MPM =
                PB.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3);
            MPM.run(*module, MAM);
        }

        {
            std::string errs;
            llvm::raw_string_ostream os(errs);
            if (llvm::verifyModule(*module, &os)) {
                SPDLOG_ERROR("APX CodeManager: module verification failed: {}",
                             os.str());
                return nullptr;
            }
        }

        if (auto err = jit->addIRModule(llvm::orc::ThreadSafeModule(
                std::move(module), std::move(ctx)))) {
            SPDLOG_ERROR("APX CodeManager: addIRModule failed: {}",
                         toString(std::move(err)));
            return nullptr;
        }
        auto sym = jit->lookup(symbol);
        if (!sym) {
            SPDLOG_ERROR("APX CodeManager: lookup({}) failed: {}", symbol,
                         toString(sym.takeError()));
            return nullptr;
        }
        void *ptr = sym->toPtr<void *>();
        SPDLOG_DEBUG("APX CodeManager: {} -> {}", symbol,
                     static_cast<void *>(ptr));
        return ptr;
    }

    /// Generate the SysV-ABI wrapper IR:
    ///   i64 wrapper(i64 rdi, i64 rsi, i64 rdx, i64 rcx, i64 r8, i64 r9)
    /// Fills the rellume cpu struct, calls the lifted function, returns RAX.
    void build_wrapper(llvm::Module &module, llvm::Function &lifted,
                       uint64_t pc_base, const std::string &symbol)
    {
        using namespace llvm;
        LLVMContext &ctx = module.getContext();
        auto *i64 = Type::getInt64Ty(ctx);
        FunctionType *fty =
            FunctionType::get(i64, std::vector<Type *>(6, i64), false);
        Function *wrap =
            Function::Create(fty, Function::ExternalLinkage, symbol, &module);
        BasicBlock *bb = BasicBlock::Create(ctx, "entry", wrap);
        IRBuilder<> b(bb);

        // cpu struct + private guest stack (guest push/pop never touch the
        // host stack this frame lives on). LLVM 22 IRBuilder has no align
        // parameter — set it on the returned instructions.
        auto *cpu_alloc = b.CreateAlloca(i64, b.getInt64(CPU_SLOTS), "cpu");
        cpu_alloc->setAlignment(Align(16));
        auto *gstack_alloc =
            b.CreateAlloca(i64, b.getInt64(GUEST_STACK_SLOTS), "gstack");
        gstack_alloc->setAlignment(Align(16));
        Value *cpu = cpu_alloc;
        Value *gstack = gstack_alloc;

        // Zero the whole cpu struct first: rellume-lifted code reads slots we
        // do not initialize (unused GPRs, xmm area) — garbage there can
        // produce misbehavior (e.g. divide-by-zero SIGFPE in guest code).
        for (unsigned slot = 0; slot < CPU_SLOTS; slot++) {
            b.CreateStore(ConstantInt::get(i64, 0),
                          b.CreateGEP(i64, cpu, { b.getInt64(slot) }));
        }
        auto st = [&](unsigned slot, Value *v) {
            // cpu points at a scalar i64 — GEP takes a single index
            Value *loc = b.CreateGEP(i64, cpu, { b.getInt64(slot) });
            b.CreateStore(v, loc);
        };
        st(SLOT_RDI, wrap->getArg(0));
        st(SLOT_RSI, wrap->getArg(1));
        st(SLOT_RDX, wrap->getArg(2));
        st(SLOT_RCX, wrap->getArg(3));
        st(SLOT_R8, wrap->getArg(4));
        st(SLOT_R9, wrap->getArg(5));
        st(SLOT_RIP, ConstantInt::get(i64, pc_base));
        st(SLOT_FLAGS, ConstantInt::get(i64, 0));
        // rsp -> 16-byte-aligned top of the private guest stack
        Value *gtop =
            b.CreateGEP(i64, gstack, { b.getInt64(GUEST_STACK_SLOTS) });
        Value *gtop_i = b.CreatePtrToInt(gtop, i64);
        Value *rsp = b.CreateAnd(gtop_i, ConstantInt::get(i64, ~UINT64_C(15)));
        st(SLOT_RSP, rsp);
        st(SLOT_RBP, rsp);

        // call lifted(cpu) — rellume ABI: void f(cpu*)
        b.CreateCall(&lifted, { cpu });
        Value *rax_loc = b.CreateGEP(i64, cpu, { b.getInt64(SLOT_RAX) });
        Value *rax = b.CreateLoad(i64, rax_loc);
        b.CreateRet(rax);
    }
};

APXCodeManager::APXCodeManager() : impl_(std::make_unique<Impl>()) {}
APXCodeManager::~APXCodeManager() = default;

bool APXCodeManager::initialize()
{
    return impl_->initialize();
}

bool APXCodeManager::is_apx_active() const
{
    return impl_->apx_active;
}

void *APXCodeManager::translate_live(uint64_t src_addr,
                                     const std::string &symbol)
{
    auto ctx = std::make_unique<llvm::LLVMContext>();
    RellumeLifter lifter;
    auto lifted = lifter.lift(src_addr, *ctx);
    if (!lifted) {
        SPDLOG_WARN("APX CodeManager: lift failed for {:#x}", src_addr);
        return nullptr;
    }
    return impl_->finish_translation(std::move(ctx),
                                     std::move(lifted->module), src_addr,
                                     symbol);
}

void *APXCodeManager::translate_buffer(const uint8_t *code, size_t size,
                                       uint64_t pc_base_addr,
                                       const std::string &symbol)
{
    auto ctx = std::make_unique<llvm::LLVMContext>();
    RellumeLifter lifter;
    auto lifted = lifter.lift_buffer(code, size, pc_base_addr, *ctx);
    if (!lifted) {
        SPDLOG_WARN("APX CodeManager: buffer lift failed for {}", symbol);
        return nullptr;
    }
    return impl_->finish_translation(std::move(ctx),
                                     std::move(lifted->module), pc_base_addr,
                                     symbol);
}

} // namespace bpftime::vm::apx
