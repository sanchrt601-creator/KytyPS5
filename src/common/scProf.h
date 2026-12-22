#pragma once
// SC: lightweight per-section timers for the KytyPS5 SC fork. Printed with the SC VRAM log.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>

namespace ScProf {

enum Section : int {
	DrawTotal,
	DispatchTotal,
	DrawPrepare,
	DrawTargets,
	DrawExecute,
	Bda,
	GarbageCollector,
	Bindings,
	GraphicsBindings,
	CommitBindings,
	VertexBuffers,
	PipelineLookup,
	PendingOps,
	TextureUpload,
	TextureUpdate,
	HeapRebind,
	HeapChangedFast,
	HeapChangedScan,
	HeapRepoint,
	HeapRetryDcc,
	HeapRetryHeld,
	HeapPending,
	Count
};

inline std::atomic<uint64_t> g_ns[Count] {};
inline std::atomic<uint64_t> g_calls[Count] {};
inline const char*           g_names[Count] = {"draws (total)", "dispatches (total)",
                                               "draw prepare (shaders/descriptors)",
                                               "draw render targets", "draw execute",
                                               "BDA memory sync", "garbage collector",
                                               "  bindings: textures/buffers per stage",
                                               "  graphics bindings (targets/feedback)",
                                               "  commit bindings (descriptor writes)",
                                               "  vertex buffers", "  pipeline lookup",
                                               "  pending scheduler operations",
                                               "  texture uploads", "  texture update/sync",
                                               "  texture heap rebind (per draw/dispatch)",
                                               "    heap changes (SC fast lookup)",
                                               "    heap changes (full scan)",
                                               "    heap repoint", "    heap retry (DCC clears)",
                                               "    heap retry (held textures)",
                                               "    heap pending (new textures)"};

struct Timer {
	Section                                        section;
	std::chrono::steady_clock::time_point          start = std::chrono::steady_clock::now();
	explicit Timer(Section s): section(s) {}
	~Timer() {
		const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
		                    std::chrono::steady_clock::now() - start)
		                    .count();
		g_ns[section].fetch_add(static_cast<uint64_t>(ns), std::memory_order_relaxed);
		g_calls[section].fetch_add(1, std::memory_order_relaxed);
	}
};

// SC: true on threads that are rebuilding pipelines from the cache at startup.
inline thread_local bool g_in_warmup = false;

inline bool EnvOn(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr && value[0] == '1';
}

} // namespace ScProf

#define SC_PROF_CAT2(a, b) a##b
#define SC_PROF_CAT(a, b) SC_PROF_CAT2(a, b)
#define SC_PROF(section) ::ScProf::Timer SC_PROF_CAT(sc_prof_timer_, __LINE__)(::ScProf::section)
