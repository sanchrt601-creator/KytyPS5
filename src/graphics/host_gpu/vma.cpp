#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <cstdlib>
#include <atomic>
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <unordered_map>
#include <deque>
#include <mutex>
#include <vector>
#include <cinttypes>

namespace Libs::Graphics {

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		return false;
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (allocator == nullptr) {
		return;
	}
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
}

void GraphicContext::LogMemoryBudget() const {
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = physical_device_memory_properties;
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += budgets[heap].usage;
		}
	}
	return usage;
}

uint32_t GraphicContext::GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const auto count = physical_device_memory_properties.memoryHeapCount;
	for (uint32_t heap = 0; heap < count; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		heaps[heap] = {.usage        = budgets[heap].usage,
		               .budget       = budgets[heap].budget,
		               .allocations  = budgets[heap].statistics.allocationCount,
		               .device_local = static_cast<bool>(properties.flags &
		                                                 vk::MemoryHeapFlagBits::eDeviceLocal)};
	}
	return count;
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget = 0;
	uint64_t local  = 0;
	uint64_t usage  = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			budget += CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	if (discrete) {
		return budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0});
}

extern std::atomic<uint64_t> g_sc_img_bytes;
void ScImageStatsAdd(int format, int kind, int64_t bytes);

// 0 = sampled only (texture), 1 = render target / storage, 2 = depth
static int ScImageKind(vk::ImageUsageFlags usage) {
	if (usage & vk::ImageUsageFlagBits::eDepthStencilAttachment) return 2;
	if (usage & (vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eStorage)) return 1;
	return 0;
}

// SC: texture lite. The image is sparse-resident; every mip level from 1 and the mip tail get
// memory, level 0 gets none (views clamp sampling past it), which cuts a mipmapped texture to
// about a quarter of its size. Returns false to fall back to a normal image.
static bool ScCreateLiteImage(GraphicContext& graphics, const vk::ImageCreateInfo& image_info,
                              const VmaAllocationCreateInfo& alloc_info, VulkanImage& image) {
	auto& device = graphics.device;
	vk::Image handle = nullptr;
	if (device.createImage(&image_info, nullptr, &handle) != vk::Result::eSuccess || handle == nullptr) {
		return false;
	}
	vk::MemoryRequirements requirements {};
	device.getImageMemoryRequirements(handle, &requirements);
	uint32_t count = 0;
	device.getImageSparseMemoryRequirements(handle, &count, nullptr);
	std::vector<vk::SparseImageMemoryRequirements> sparse(count);
	device.getImageSparseMemoryRequirements(handle, &count, sparse.data());
	const vk::SparseImageMemoryRequirements* color    = nullptr;
	const vk::SparseImageMemoryRequirements* metadata = nullptr;
	for (const auto& entry: sparse) {
		if (entry.formatProperties.aspectMask & vk::ImageAspectFlagBits::eColor) color = &entry;
		if (entry.formatProperties.aspectMask & vk::ImageAspectFlagBits::eMetadata) metadata = &entry;
	}
	const auto fail = [&] {
		device.destroyImage(handle, nullptr);
		return false;
	};
	if (color == nullptr || color->imageMipTailFirstLod < 1 || requirements.alignment == 0) {
		return fail();
	}
	const auto  block       = requirements.alignment;
	const auto& granularity = color->formatProperties.imageGranularity;
	const auto  tail_first  = std::min(color->imageMipTailFirstLod, image_info.mipLevels);
	const auto  align_up    = [&](vk::DeviceSize value) { return (value + block - 1) / block * block; };
	const auto  divide_up   = [](uint32_t value, uint32_t by) { return (value + by - 1) / std::max(by, 1u); };

	struct LevelBind {
		uint32_t       layer;
		uint32_t       level;
		vk::Extent3D   extent;
		vk::DeviceSize offset;
	};
	struct TailBind {
		vk::DeviceSize          resource_offset;
		vk::DeviceSize          size;
		vk::DeviceSize          offset;
		vk::SparseMemoryBindFlags flags;
	};
	std::vector<LevelBind> levels;
	std::vector<TailBind>  tails;
	vk::DeviceSize         total = 0;
	for (uint32_t layer = 0; layer < image_info.arrayLayers; layer++) {
		for (uint32_t level = 1; level < tail_first; level++) {
			const vk::Extent3D extent {std::max(image_info.extent.width >> level, 1u),
			                           std::max(image_info.extent.height >> level, 1u),
			                           std::max(image_info.extent.depth >> level, 1u)};
			const vk::DeviceSize blocks =
			    static_cast<vk::DeviceSize>(divide_up(extent.width, granularity.width)) *
			    divide_up(extent.height, granularity.height) * divide_up(extent.depth, granularity.depth);
			levels.push_back({layer, level, extent, total});
			total += blocks * block;
		}
	}
	const auto add_tails = [&](const vk::SparseImageMemoryRequirements& entry, vk::SparseMemoryBindFlags flags) {
		if (entry.imageMipTailFirstLod >= image_info.mipLevels || entry.imageMipTailSize == 0) return;
		const bool single = static_cast<bool>(entry.formatProperties.flags &
		                                      vk::SparseImageFormatFlagBits::eSingleMiptail);
		const uint32_t tail_count = single ? 1u : image_info.arrayLayers;
		for (uint32_t layer = 0; layer < tail_count; layer++) {
			tails.push_back({entry.imageMipTailOffset + layer * entry.imageMipTailStride,
			                 entry.imageMipTailSize, total, flags});
			total += align_up(entry.imageMipTailSize);
		}
	};
	add_tails(*color, {});
	if (metadata != nullptr) add_tails(*metadata, vk::SparseMemoryBindFlagBits::eMetadata);
	if (total == 0) {
		return fail();
	}

	VkMemoryRequirements memory {};
	memory.size           = total;
	memory.alignment      = block;
	memory.memoryTypeBits = requirements.memoryTypeBits;
	VmaAllocationCreateInfo lite_alloc = alloc_info;
	lite_alloc.flags &= ~VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	VmaAllocation     allocation = nullptr;
	VmaAllocationInfo info {};
	if (vmaAllocateMemory(graphics.allocator, &memory, &lite_alloc, &allocation, &info) != VK_SUCCESS) {
		return fail();
	}

	std::vector<vk::SparseImageMemoryBind> image_binds;
	image_binds.reserve(levels.size());
	for (const auto& bind: levels) {
		vk::SparseImageMemoryBind entry {};
		entry.subresource  = vk::ImageSubresource {vk::ImageAspectFlagBits::eColor, bind.level, bind.layer};
		entry.offset       = vk::Offset3D {0, 0, 0};
		entry.extent       = bind.extent;
		entry.memory       = info.deviceMemory;
		entry.memoryOffset = info.offset + bind.offset;
		image_binds.push_back(entry);
	}
	std::vector<vk::SparseMemoryBind> opaque_binds;
	opaque_binds.reserve(tails.size());
	for (const auto& tail: tails) {
		vk::SparseMemoryBind entry {};
		entry.resourceOffset = tail.resource_offset;
		entry.size           = tail.size;
		entry.memory         = info.deviceMemory;
		entry.memoryOffset   = info.offset + tail.offset;
		entry.flags          = tail.flags;
		opaque_binds.push_back(entry);
	}
	vk::SparseImageMemoryBindInfo       image_bind_info {};
	image_bind_info.image     = handle;
	image_bind_info.bindCount = static_cast<uint32_t>(image_binds.size());
	image_bind_info.pBinds    = image_binds.data();
	vk::SparseImageOpaqueMemoryBindInfo opaque_bind_info {};
	opaque_bind_info.image     = handle;
	opaque_bind_info.bindCount = static_cast<uint32_t>(opaque_binds.size());
	opaque_bind_info.pBinds    = opaque_binds.data();
	vk::BindSparseInfo bind_info {};
	bind_info.imageBindCount       = image_binds.empty() ? 0u : 1u;
	bind_info.pImageBinds          = &image_bind_info;
	bind_info.imageOpaqueBindCount = opaque_binds.empty() ? 0u : 1u;
	bind_info.pImageOpaqueBinds    = &opaque_bind_info;

	vk::Fence           fence = nullptr;
	vk::FenceCreateInfo fence_info {};
	vk::Result          result = device.createFence(&fence_info, nullptr, &fence);
	if (result == vk::Result::eSuccess) {
		Common::LockGuard lock(graphics.queue_mutex);
		result = graphics.queue.bindSparse(1, &bind_info, fence);
	}
	if (result == vk::Result::eSuccess) {
		result = device.waitForFences(1, &fence, VK_TRUE, UINT64_MAX);
	}
	if (fence != nullptr) device.destroyFence(fence, nullptr);
	if (result != vk::Result::eSuccess) {
		vmaFreeMemory(graphics.allocator, allocation);
		return fail();
	}

	image.image      = handle;
	image.allocation = allocation;
	g_sc_img_bytes += info.size;
	ScImageStatsAdd(static_cast<int>(image_info.format), ScImageKind(image_info.usage),
	                static_cast<int64_t>(info.size));
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1) < 3) {
		LOGF("SC texture lite: %ux%u levels=%u layers=%u -> %" PRIu64 " KB\n", image_info.extent.width,
		     image_info.extent.height, image_info.mipLevels, image_info.arrayLayers,
		     static_cast<uint64_t>(info.size / 1024));
	}
	return true;
}

// SC: image recycling (KYTY_IMAGE_POOL_MB=N). The guest creates and frees thousands of images per
// minute; on NVIDIA each fresh allocation adds driver-side memory that is not returned (the VMA
// view stays at ~6 GB while the driver reports 9+ GB). Freed images go to a pool and an identical
// request takes one back instead of allocating again (same idea as RPCS3 PR #19500).
namespace {
struct ScPoolKey {
	vk::ImageCreateFlags  flags;
	vk::ImageType         type;
	vk::Format            format;
	uint32_t              width, height, depth, levels, layers;
	vk::SampleCountFlagBits samples;
	vk::ImageTiling       tiling;
	vk::ImageUsageFlags   usage;
	bool operator==(const ScPoolKey&) const = default;
};
struct ScPoolKeyHash {
	size_t operator()(const ScPoolKey& k) const {
		uint64_t h = 1469598103934665603ull;
		const auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
		mix(static_cast<uint32_t>(k.flags)); mix(static_cast<uint32_t>(k.type));
		mix(static_cast<uint32_t>(k.format)); mix(k.width); mix(k.height); mix(k.depth);
		mix(k.levels); mix(k.layers); mix(static_cast<uint32_t>(k.samples));
		mix(static_cast<uint32_t>(k.tiling)); mix(static_cast<uint32_t>(k.usage));
		return static_cast<size_t>(h);
	}
};
struct ScPooled {
	vk::Image     image;
	VmaAllocation allocation;
	uint64_t      size;
	uint64_t      stamp;
	ScPoolKey     key;
	std::chrono::steady_clock::time_point freed;
};
std::mutex                                                                g_sc_pool_mutex;
std::unordered_map<ScPoolKey, std::vector<ScPooled>, ScPoolKeyHash>      g_sc_pool;
std::deque<std::pair<uint64_t, ScPoolKey>>                                g_sc_pool_order;
uint64_t                                                                  g_sc_pool_bytes = 0;
uint64_t                                                                  g_sc_pool_stamp = 0;
std::atomic<uint64_t> g_sc_pool_hits {0};
std::atomic<uint64_t> g_sc_pool_misses {0};

uint64_t ScPoolLimit() {
	static const uint64_t limit = [] {
		const char* value = std::getenv("KYTY_IMAGE_POOL_MB");
		return value != nullptr ? std::strtoull(value, nullptr, 10) * 1024ull * 1024ull : 0ull;
	}();
	return limit;
}

ScPoolKey ScMakeKey(const vk::ImageCreateInfo& info) {
	return {info.flags, info.imageType, info.format, info.extent.width, info.extent.height,
	        info.extent.depth, info.mipLevels, info.arrayLayers, info.samples, info.tiling, info.usage};
}

// Destroys pooled images, oldest first, until the pool holds at most `keep` bytes.
void ScPoolTrim(VmaAllocator allocator, uint64_t keep) {
	while (g_sc_pool_bytes > keep && !g_sc_pool_order.empty()) {
		const uint64_t  stamp = g_sc_pool_order.front().first;
		const ScPoolKey key   = g_sc_pool_order.front().second;
		g_sc_pool_order.pop_front();
		auto bucket = g_sc_pool.find(key);
		if (bucket == g_sc_pool.end()) continue;
		auto& entries = bucket->second;
		const auto found = std::find_if(entries.begin(), entries.end(),
		                                [&](const ScPooled& e) { return e.stamp == stamp; });
		if (found == entries.end()) continue;
		g_sc_pool_bytes -= found->size;
		vmaDestroyImage(allocator, found->image, found->allocation);
		entries.erase(found);
		if (entries.empty()) g_sc_pool.erase(bucket);
	}
}
} // namespace

void ScImagePoolLog() {
	if (ScPoolLimit() == 0) return;
	std::lock_guard lock(g_sc_pool_mutex);
	std::printf("SC POOL: recycled images %llu / new %llu, pool holds %.2f GB\n",
	            static_cast<unsigned long long>(g_sc_pool_hits.load()),
	            static_cast<unsigned long long>(g_sc_pool_misses.load()),
	            static_cast<double>(g_sc_pool_bytes) / 1073741824.0);
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);

	VmaAllocationCreateInfo alloc_info {};
	alloc_info.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
	alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	{
		// SC: KYTY_DEDICATED_IMAGES_MB=N gives images of N MB or more their own memory block, so
		// freeing one returns its memory at once instead of leaving holes in shared blocks.
		static const uint64_t dedicated_bytes = [] {
			const char* value = std::getenv("KYTY_DEDICATED_IMAGES_MB");
			return value != nullptr ? std::strtoull(value, nullptr, 10) * 1024ull * 1024ull : 0ull;
		}();
		const auto pixels = static_cast<uint64_t>(image_info.extent.width) * image_info.extent.height *
		                    image_info.extent.depth * image_info.arrayLayers;
		if (dedicated_bytes != 0 && pixels * 4u >= dedicated_bytes) {
			alloc_info.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
		}
	}

	const bool lite_requested =
	    static_cast<bool>(image_info.flags & vk::ImageCreateFlagBits::eSparseResidency);
	if (lite_requested && ScCreateLiteImage(*this, image_info, alloc_info, image)) {
		image.format       = image_info.format;
		image.image_type   = image_info.imageType;
		image.extent       = image_info.extent;
		image.layers       = image_info.arrayLayers;
		image.mip_levels   = image_info.mipLevels;
		image.samples      = static_cast<uint32_t>(image_info.samples);
		image.usage        = image_info.usage;
		image.flags        = image_info.flags;
		image.state        = {.layout = image_info.initialLayout};
		image.sc_lite_skip = 1;
		image.subresource_states.clear();
		return true;
	}
	auto dense_info = image_info;
	dense_info.flags &= ~(vk::ImageCreateFlagBits::eSparseBinding | vk::ImageCreateFlagBits::eSparseResidency);

	if (ScPoolLimit() != 0 && dense_info.pNext == nullptr &&
	    dense_info.initialLayout == vk::ImageLayout::eUndefined) {
		std::lock_guard lock(g_sc_pool_mutex);
		// A freed image is only handed out again after a quarantine: the GPU may still read the
		// old one for a few frames after the guest released it.
		static const auto quarantine = [] {
			const char* value = std::getenv("KYTY_IMAGE_POOL_DELAY_MS");
			return std::chrono::milliseconds(value != nullptr ? std::atoi(value) : 3000);
		}();
		const auto bucket = g_sc_pool.find(ScMakeKey(dense_info));
		const auto now    = std::chrono::steady_clock::now();
		if (bucket != g_sc_pool.end() && !bucket->second.empty() &&
		    now - bucket->second.front().freed >= quarantine) {
			const auto pooled = bucket->second.front();
			bucket->second.erase(bucket->second.begin());
			if (bucket->second.empty()) g_sc_pool.erase(bucket);
			g_sc_pool_bytes -= pooled.size;
			g_sc_pool_hits++;
			image.image      = pooled.image;
			image.allocation = pooled.allocation;
			g_sc_img_bytes += pooled.size;
			ScImageStatsAdd(static_cast<int>(dense_info.format), ScImageKind(dense_info.usage),
			                static_cast<int64_t>(pooled.size));
			image.format       = dense_info.format;
			image.image_type   = dense_info.imageType;
			image.extent       = dense_info.extent;
			image.layers       = dense_info.arrayLayers;
			image.mip_levels   = dense_info.mipLevels;
			image.samples      = static_cast<uint32_t>(dense_info.samples);
			image.usage        = dense_info.usage;
			image.flags        = dense_info.flags;
			image.state        = {.layout = vk::ImageLayout::eUndefined};
			image.sc_lite_skip = 0;
			image.sc_poolable  = true;
			image.subresource_states.clear();
			return true;
		}
		g_sc_pool_misses++;
	}

	vk::Image::CType native_image = VK_NULL_HANDLE;
	auto              result       = static_cast<vk::Result>(
	    vmaCreateImage(allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(dense_info),
	                   &alloc_info, &native_image, &image.allocation, nullptr));
	if (result != vk::Result::eSuccess && ScPoolLimit() != 0) {
		{
			std::lock_guard lock(g_sc_pool_mutex);
			ScPoolTrim(allocator, 0);
		}
		native_image = VK_NULL_HANDLE;
		image.allocation = nullptr;
		result = static_cast<vk::Result>(
		    vmaCreateImage(allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(dense_info),
		                   &alloc_info, &native_image, &image.allocation, nullptr));
	}
	image.image = native_image;
	if (result != vk::Result::eSuccess) {
		LogMemoryBudget();
		return false;
	}

	{
		VmaAllocationInfo info {};
		vmaGetAllocationInfo(allocator, image.allocation, &info);
		g_sc_img_bytes += info.size;
		ScImageStatsAdd(static_cast<int>(image_info.format), ScImageKind(image_info.usage),
		                static_cast<int64_t>(info.size));
	}
	image.format     = image_info.format;
	image.image_type = image_info.imageType;
	image.extent     = image_info.extent;
	image.layers     = image_info.arrayLayers;
	image.mip_levels = image_info.mipLevels;
	image.samples    = static_cast<uint32_t>(image_info.samples);
	image.usage      = image_info.usage;
	image.flags      = dense_info.flags;
	image.state      = {.layout = image_info.initialLayout};
	image.sc_lite_skip = 0;
	image.sc_poolable  = dense_info.pNext == nullptr && dense_info.tiling == vk::ImageTiling::eOptimal &&
	                    dense_info.initialLayout == vk::ImageLayout::eUndefined;
	image.subresource_states.clear();

	return true;
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);

	{
		VmaAllocationInfo info {};
		vmaGetAllocationInfo(allocator, image.allocation, &info);
		g_sc_img_bytes -= info.size;
		ScImageStatsAdd(static_cast<int>(image.format), ScImageKind(image.usage),
		                -static_cast<int64_t>(info.size));
	}
	const bool poolable = ScPoolLimit() != 0 && image.sc_poolable && image.sc_lite_skip == 0 &&
	                      !(image.flags & vk::ImageCreateFlagBits::eSparseBinding);
	if (poolable) {
		VmaAllocationInfo info {};
		vmaGetAllocationInfo(allocator, image.allocation, &info);
		vk::ImageCreateInfo key_info {};
		key_info.flags       = image.flags;
		key_info.imageType   = image.image_type;
		key_info.format      = image.format;
		key_info.extent      = image.extent;
		key_info.mipLevels   = image.mip_levels;
		key_info.arrayLayers = image.layers;
		key_info.samples     = static_cast<vk::SampleCountFlagBits>(image.samples);
		key_info.tiling      = vk::ImageTiling::eOptimal;
		key_info.usage       = image.usage;
		const auto key       = ScMakeKey(key_info);
		std::lock_guard lock(g_sc_pool_mutex);
		const auto stamp = ++g_sc_pool_stamp;
		g_sc_pool[key].push_back({image.image, image.allocation, info.size, stamp, key,
		                          std::chrono::steady_clock::now()});
		g_sc_pool_order.emplace_back(stamp, key);
		g_sc_pool_bytes += info.size;
		if (g_sc_pool_order.size() > 262144) {
			// Drop order entries of images already taken back out of the pool.
			std::deque<std::pair<uint64_t, ScPoolKey>> live;
			for (const auto& entry: g_sc_pool_order) {
				const auto bucket = g_sc_pool.find(entry.second);
				if (bucket != g_sc_pool.end() &&
				    std::any_of(bucket->second.begin(), bucket->second.end(),
				                [&](const ScPooled& e) { return e.stamp == entry.first; })) {
					live.push_back(entry);
				}
			}
			g_sc_pool_order.swap(live);
		}
		ScPoolTrim(allocator, ScPoolLimit());
	} else {
		vmaDestroyImage(allocator, image.image, image.allocation);
	}
	image.image        = nullptr;
	image.allocation   = nullptr;
	image.sc_lite_skip = 0;
	image.sc_poolable  = false;
}

} // namespace Libs::Graphics
