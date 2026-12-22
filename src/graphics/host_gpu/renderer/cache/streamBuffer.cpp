#include "graphics/host_gpu/renderer/cache/streamBuffer.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/profiler.h"
#include "common/scProf.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <utility>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

// SC: memory statistics and optional placement of large guest-memory buffers in system RAM.
std::atomic<uint64_t> g_sc_buf_device_bytes {0};
std::atomic<uint64_t> g_sc_buf_host_bytes {0};
std::atomic<uint64_t> g_sc_img_bytes {0};
std::atomic<uint64_t> g_sc_other_buf_bytes[4] {}; // by MemoryUsage
std::atomic<uint64_t> g_sc_pinned_skips {0};
std::atomic<uint64_t> g_sc_gc_candidates {0};

static uint64_t ScHostBufferThreshold() {
	static const uint64_t threshold = [] {
		const char* value = std::getenv("KYTY_HOST_BUFFERS_MB");
		if (value == nullptr || value[0] == '\0') {
			return uint64_t {0};
		}
		const auto mb = std::strtoull(value, nullptr, 10);
		std::printf("SC host buffers: guest-memory buffers of %llu MB or more go to system RAM\n",
		            static_cast<unsigned long long>(mb));
		return static_cast<uint64_t>(mb) * 1024ull * 1024ull;
	}();
	return threshold;
}

static std::mutex                                       g_sc_img_mutex;
static std::map<std::pair<int, int>, std::pair<int64_t, int64_t>> g_sc_img_by_format; // bytes, count

void ScImageStatsAdd(int format, int kind, int64_t bytes) {
	std::lock_guard lock(g_sc_img_mutex);
	auto& entry = g_sc_img_by_format[{format, kind}];
	entry.first += bytes;
	entry.second += bytes >= 0 ? 1 : -1;
}

void ScImagePoolLog();
extern std::atomic<uint64_t> g_sc_new_image[8];

void ScMemoryStatsLog(uint64_t vram_used, uint64_t vram_budget, VmaAllocator allocator) {
	static auto     next   = std::chrono::steady_clock::now();
	static auto     since  = std::chrono::steady_clock::now();
	static uint64_t frames = 0;
	const auto      now    = std::chrono::steady_clock::now();
	frames++; // Called once per guest frame (suspend point).
	if (now < next) {
		return;
	}
	next = now + std::chrono::seconds(10);
	const double elapsed = std::max(1e-3, std::chrono::duration<double>(now - since).count());
	std::printf("SC FRAME: %.2f fps, VRAM %.2f / %.2f GB\n", static_cast<double>(frames) / elapsed,
	            static_cast<double>(vram_used) / 1073741824.0,
	            static_cast<double>(vram_budget) / 1073741824.0);
	frames = 0;
	since  = now;
	if (allocator != nullptr) {
		// SC: VMA view of each heap: blocks reserved vs bytes actually allocated in them.
		const VkPhysicalDeviceMemoryProperties* props = nullptr;
		vmaGetMemoryProperties(allocator, &props);
		VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
		vmaGetHeapBudgets(allocator, budgets);
		for (uint32_t heap = 0; props != nullptr && heap < props->memoryHeapCount; heap++) {
			const auto& st = budgets[heap].statistics;
			std::printf("SC HEAP %u (%s): reserved blocks %.2f GB in %u blocks, allocated %.2f GB in %u allocations, "
			            "driver usage %.2f GB\n",
			            heap,
			            (props->memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? "VRAM" : "RAM",
			            static_cast<double>(st.blockBytes) / 1073741824.0, st.blockCount,
			            static_cast<double>(st.allocationBytes) / 1073741824.0, st.allocationCount,
			            static_cast<double>(budgets[heap].usage) / 1073741824.0);
		}
	}
	ScImagePoolLog();
	{
		uint64_t n[8];
		for (int i = 0; i < 8; i++) n[i] = g_sc_new_image[i].exchange(0);
		std::printf("SC CHURN new images (10 s): not cached %llu, other format %llu, too small %llu, "
		            "depth as color %llu, expanded %llu, replaced %llu, stencil %llu, other %llu\n",
		            (unsigned long long)n[0], (unsigned long long)n[1], (unsigned long long)n[2],
		            (unsigned long long)n[3], (unsigned long long)n[4], (unsigned long long)n[5],
		            (unsigned long long)n[6], (unsigned long long)n[7]);
	}
	std::printf("SC VRAM   other buffers: device %.2f GB, upload %.2f GB, download %.2f GB, stream %.2f GB\n",
	            static_cast<double>(g_sc_other_buf_bytes[0].load()) / 1073741824.0,
	            static_cast<double>(g_sc_other_buf_bytes[1].load()) / 1073741824.0,
	            static_cast<double>(g_sc_other_buf_bytes[2].load()) / 1073741824.0,
	            static_cast<double>(g_sc_other_buf_bytes[3].load()) / 1073741824.0);
	std::printf("SC VRAM: game buffers %.2f GB in VRAM, %.2f GB in system RAM, images %.2f GB\n",
	            static_cast<double>(g_sc_buf_device_bytes.load()) / 1073741824.0,
	            static_cast<double>(g_sc_buf_host_bytes.load()) / 1073741824.0,
	            static_cast<double>(g_sc_img_bytes.load()) / 1073741824.0);
	std::printf("SC VRAM   GC: %llu old images examined, %llu kept because the game's texture heap pins them\n",
	            static_cast<unsigned long long>(g_sc_gc_candidates.exchange(0)),
	            static_cast<unsigned long long>(g_sc_pinned_skips.exchange(0)));
	{
		static const char* kinds[] = {"texture", "target", "depth"};
		std::vector<std::pair<std::pair<int, int>, std::pair<int64_t, int64_t>>> rows;
		{
			std::lock_guard lock(g_sc_img_mutex);
			rows.assign(g_sc_img_by_format.begin(), g_sc_img_by_format.end());
		}
		std::sort(rows.begin(), rows.end(),
		          [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
		for (size_t i = 0; i < rows.size() && i < 10; i++) {
			if (rows[i].second.first <= 0) {
				break;
			}
			std::printf("SC VRAM   images format %d (%s): %.2f GB in %lld images\n",
			            rows[i].first.first, kinds[rows[i].first.second % 3],
			            static_cast<double>(rows[i].second.first) / 1073741824.0,
			            static_cast<long long>(rows[i].second.second));
		}
	}
	{
		static uint64_t last_ns[ScProf::Count] {};
		static uint64_t last_calls[ScProf::Count] {};
		static auto     last_time = now;
		const double    seconds   = std::max(
            1e-3, std::chrono::duration<double>(now - last_time).count());
		last_time = now;
		for (int i = 0; i < ScProf::Count; i++) {
			const auto ns    = ScProf::g_ns[i].load();
			const auto calls = ScProf::g_calls[i].load();
			std::printf("SC PROF   %-36s %7.1f ms/s  %8.0f calls/s\n", ScProf::g_names[i],
			            static_cast<double>(ns - last_ns[i]) / 1e6 / seconds,
			            static_cast<double>(calls - last_calls[i]) / seconds);
			last_ns[i]    = ns;
			last_calls[i] = calls;
		}
	}
	std::fflush(stdout);
}

namespace {

constexpr size_t WATCHES_INITIAL_RESERVE = 0x4000;
constexpr size_t WATCHES_RESERVE_CHUNK   = 0x1000;

constexpr vk::AccessFlags MEMORY_ACCESS =
    vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;

[[nodiscard]] VmaAllocationCreateFlags AllocationFlags(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::Upload:
		case MemoryUsage::Stream:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT |
			       VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
		case MemoryUsage::Download:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
		case MemoryUsage::DeviceLocal: return {};
	}
	return {};
}

[[nodiscard]] VmaMemoryUsage AllocationUsage(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::DeviceLocal:
		case MemoryUsage::Stream: return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		case MemoryUsage::Upload:
		case MemoryUsage::Download: return VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
	}
	return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
}

[[nodiscard]] bool AlignUp(uint64_t value, uint64_t alignment, uint64_t& result) {
	if (alignment == 0) {
		result = value;
		return true;
	}
	const auto aligned = Common::AlignUp(value, alignment);
	if (aligned < value) {
		return false;
	}
	result = aligned;
	return true;
}

} // namespace

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
               uint64_t cpu_address, vk::BufferUsageFlags flags, uint64_t size)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(usage), m_cpu_address(cpu_address),
      m_size(size) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(graphics.allocator == nullptr || size == 0);

	vk::BufferCreateInfo buffer_info {};
	buffer_info.size        = size;
	buffer_info.usage       = flags;

	const bool with_bda = bool(flags & vk::BufferUsageFlagBits::eShaderDeviceAddress);
	VmaAllocationCreateInfo allocation_info {};
	allocation_info.flags =
	    VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | AllocationFlags(usage);
	allocation_info.usage = AllocationUsage(usage);
	allocation_info.preferredFlags = usage == MemoryUsage::DeviceLocal
	                                     ? VkMemoryPropertyFlags {}
	                                     : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

	VmaAllocationInfo allocation_result {};
	VkBuffer          native_buffer = VK_NULL_HANDLE;
	vk::Result        result        = vk::Result::eErrorUnknown;
	const auto        host_threshold = ScHostBufferThreshold();
	if (usage == MemoryUsage::DeviceLocal && with_bda && host_threshold != 0 &&
	    size >= host_threshold) {
		VmaAllocationCreateInfo host_info = allocation_info;
		host_info.flags                   = 0;
		host_info.usage                   = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
		result = static_cast<vk::Result>(vmaCreateBuffer(
		    graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &host_info,
		    &native_buffer, &m_allocation, &allocation_result));
	}
	if (result != vk::Result::eSuccess) {
		native_buffer = VK_NULL_HANDLE;
		result        = static_cast<vk::Result>(vmaCreateBuffer(
		    graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &allocation_info,
		    &native_buffer, &m_allocation, &allocation_result));
	}
	if (result != vk::Result::eSuccess) {
		graphics.LogMemoryBudget();
	}
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);

	m_buffer = native_buffer;
	if (with_bda) {
		vk::BufferDeviceAddressInfo address_info {};
		address_info.buffer = m_buffer;
		m_device_address    = graphics.device.getBufferAddress(address_info);
		EXIT_IF(m_device_address == 0);
	}

	VkMemoryPropertyFlags properties = 0;
	vmaGetAllocationMemoryProperties(graphics.allocator, m_allocation, &properties);
	m_coherent = (properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
	if (usage == MemoryUsage::DeviceLocal && with_bda) {
		((properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 ? g_sc_buf_device_bytes
		                                                         : g_sc_buf_host_bytes) += size;
	} else {
		g_sc_other_buf_bytes[static_cast<int>(usage) & 3] += size;
	}
	if (allocation_result.pMappedData != nullptr) {
		m_mapped = {static_cast<uint8_t*>(allocation_result.pMappedData),
		            static_cast<size_t>(size)};
	}
}

Buffer::~Buffer() {
	if (m_buffer != nullptr && m_allocation != nullptr && m_usage == MemoryUsage::DeviceLocal &&
	    m_device_address != 0) {
		VkMemoryPropertyFlags properties = 0;
		vmaGetAllocationMemoryProperties(m_graphics->allocator, m_allocation, &properties);
		((properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 ? g_sc_buf_device_bytes
		                                                         : g_sc_buf_host_bytes) -= m_size;
	} else if (m_buffer != nullptr && m_allocation != nullptr) {
		g_sc_other_buf_bytes[static_cast<int>(m_usage) & 3] -= m_size;
	}
	if (m_buffer != nullptr) {
		vmaDestroyBuffer(m_graphics->allocator, m_buffer, m_allocation);
	}
}

void Buffer::Flush(uint64_t offset, uint64_t size) {
	EXIT_IF(m_mapped.empty() || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaFlushAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

void Buffer::Invalidate(uint64_t offset, uint64_t size) {
	EXIT_IF(m_usage != MemoryUsage::Download || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaInvalidateAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

vk::BufferMemoryBarrier Buffer::Barrier(uint64_t offset, uint64_t size, vk::AccessFlags source,
                                        vk::AccessFlags destination) const {
	if (Handle() == nullptr || size == 0 || offset > Size() || size > Size() - offset) {
		EXIT("Buffer: invalid DMA barrier, handle=%p offset=0x%016" PRIx64 " size=0x%016" PRIx64
		     " capacity=0x%016" PRIx64 "\n",
		     static_cast<const void*>(Handle()), offset, size, Size());
	}
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask       = source;
	barrier.dstAccessMask       = destination;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = Handle();
	barrier.offset              = offset;
	barrier.size                = size;
	return barrier;
}

void Buffer::CopyFrom(CommandBuffer& command, const Buffer& source, uint64_t source_offset,
                      uint64_t destination_offset, uint64_t size) {
	if (size == 0 || source_offset > source.Size() || size > source.Size() - source_offset ||
	    destination_offset > Size() || size > Size() - destination_offset) {
		EXIT("Buffer: invalid copy range\n");
	}
	if (source.Handle() == Handle() && source_offset < destination_offset + size &&
	    destination_offset < source_offset + size) {
		EXIT("Buffer: overlapping self-copy\n");
	}
	command.EndRendering();
	const vk::BufferMemoryBarrier before[] = {
	    source.Barrier(source_offset, size, vk::AccessFlagBits::eMemoryWrite,
	                   vk::AccessFlagBits::eTransferRead),
	    Barrier(destination_offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite),
	};
	const auto native = command.Handle();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 2, before, 0, nullptr);
	const vk::BufferCopy copy {source_offset, destination_offset, size};
	native.copyBuffer(source.Handle(), Handle(), 1, &copy);
	const vk::BufferMemoryBarrier after[] = {
	    source.Barrier(source_offset, size, vk::AccessFlagBits::eTransferRead, MEMORY_ACCESS),
	    Barrier(destination_offset, size, vk::AccessFlagBits::eTransferWrite, MEMORY_ACCESS),
	};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 2, after, 0, nullptr);
}

void Buffer::Fill(uint64_t offset, uint64_t size, uint32_t value) {
	if (((offset | size) & 3u) != 0) {
		EXIT("Buffer: fill range must be dword aligned\n");
	}
	auto& command = Scheduler().Current();
	command.EndRendering();
	const auto before = Barrier(offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite);
	const auto native = command.Handle();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 1, &before, 0, nullptr);
	native.fillBuffer(Handle(), offset, size, value);
	const auto after = Barrier(offset, size, vk::AccessFlagBits::eTransferWrite, MEMORY_ACCESS);
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &after, 0, nullptr);
}

StreamBuffer::StreamBuffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
                           uint64_t size)
    : Buffer(graphics, scheduler, usage, 0,
             AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, size),
      m_current_watches(WATCHES_INITIAL_RESERVE), m_previous_watches(WATCHES_INITIAL_RESERVE) {}

bool StreamBuffer::NormalizeReservation(bool coherent, uint64_t atom, uint64_t& size,
                                        uint64_t& alignment) {
	if (coherent) {
		return true;
	}
	if (!AlignUp(size, atom, size)) {
		return false;
	}
	const auto divisor = std::gcd(alignment, atom);
	if (alignment != 0 && alignment / divisor > UINT64_MAX / atom) {
		return false;
	}
	alignment = alignment == 0 ? atom : alignment / divisor * atom;
	return true;
}

std::pair<uint8_t*, uint64_t> StreamBuffer::Map(uint64_t size, uint64_t alignment,
                                                bool allow_wait) {
	if (Mapped().empty()) {
		return {nullptr, 0};
	}
	uint64_t   mapped_size = size;
	const auto atom        = Graphics().physical_device_properties.limits.nonCoherentAtomSize;
	if (!NormalizeReservation(IsCoherent(), atom, mapped_size, alignment)) {
		return {nullptr, 0};
	}
	if (mapped_size > Size()) {
		return {nullptr, 0};
	}

	uint64_t aligned_offset = 0;
	if (!AlignUp(m_offset, alignment, aligned_offset)) {
		return {nullptr, 0};
	}

	const bool wrap = aligned_offset > Size() - mapped_size;
	if (wrap) {
		aligned_offset = 0;
	}

	auto wait_cursor = wrap ? size_t {0} : m_wait_cursor;
	auto wait_bound  = wrap ? uint64_t {0} : m_wait_bound;
	auto invalidation_mark =
	    wrap ? std::optional<size_t> {m_current_watch_cursor} : m_invalidation_mark;
	auto& pending_watches = wrap ? m_current_watches : m_previous_watches;
	if (!WaitPendingOperations(pending_watches, invalidation_mark, aligned_offset + mapped_size,
	                           allow_wait, wait_cursor, wait_bound)) {
		return {nullptr, 0};
	}

	if (wrap) {
		m_invalidation_mark    = invalidation_mark;
		m_current_watch_cursor = 0;
		std::swap(m_previous_watches, m_current_watches);
		m_lap_start += Size();
	}
	m_wait_cursor = wait_cursor;
	m_wait_bound  = wait_bound;
	m_offset      = aligned_offset;
	m_mapped_size = mapped_size;
	return {Mapped().data() + m_offset, m_offset};
}

void StreamBuffer::Commit() {
	if (Usage() != MemoryUsage::Download && m_mapped_size != 0) {
		Flush(m_offset, m_mapped_size);
	}

	m_offset += m_mapped_size;
	const auto tick = Scheduler().CurrentTick();
	if (m_current_watch_cursor != 0 && m_current_watches[m_current_watch_cursor - 1].tick == tick) {
		m_current_watches[m_current_watch_cursor - 1].upper_bound = m_offset;
		return;
	}
	if (m_current_watch_cursor + 1 >= m_current_watches.size()) {
		m_current_watches.resize(m_current_watches.size() + WATCHES_RESERVE_CHUNK);
	}
	auto& watch       = m_current_watches[m_current_watch_cursor++];
	watch.upper_bound = m_offset;
	watch.tick        = tick;
}

StreamBuffer::Download StreamBuffer::MapDownload(uint64_t size, uint64_t alignment) {
	if (const auto [mapped, offset] = Map(size, alignment); mapped != nullptr) {
		Commit();
		return {this, mapped, offset, nullptr};
	}
	auto owner = std::make_unique<Buffer>(Graphics(), Scheduler(), Usage(), 0, AllFlags, size);
	return {owner.get(), owner->Mapped().data(), 0, std::move(owner)};
}

uint64_t StreamBuffer::Copy(const void* source, uint64_t size, uint64_t alignment) {
	EXIT_IF(source == nullptr);
	const auto [data, offset] = Map(size, alignment);
	EXIT_IF(data == nullptr);
	std::memcpy(data, source, static_cast<size_t>(size));
	Commit();
	return offset;
}

bool StreamBuffer::WaitPendingOperations(const std::vector<Watch>& watches,
                                         std::optional<size_t>     invalidation_mark,
                                         uint64_t requested_upper_bound, bool allow_wait,
                                         size_t& wait_cursor, uint64_t& wait_bound) {
	if (!invalidation_mark.has_value()) {
		return true;
	}
	while (requested_upper_bound > wait_bound && wait_cursor < *invalidation_mark) {
		const auto& watch = watches[wait_cursor];
		if (!Scheduler().IsFree(watch.tick) && !allow_wait) {
			return false;
		}
		Scheduler().Wait(watch.tick);
		if (Usage() == MemoryUsage::Download) {
			Scheduler().WaitPriorityOperations(watch.tick);
		}
		wait_bound = watch.upper_bound;
		++wait_cursor;
	}
	return true;
}

} // namespace Libs::Graphics
