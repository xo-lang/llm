// Minimal C bridge over Vulkan 1.1+ compute API for Xo's `use c`.
// Dynamically loads vulkan-1.dll (Windows) or libvulkan.so.1 (Linux) with
// zero Vulkan SDK header or library dependencies.
#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#include "xovulkan.h"

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#if !defined(_WIN64)
#define XV_VKCALL __stdcall
#else
#define XV_VKCALL
#endif
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#define XV_VKCALL
#endif

// ---------------------------------------------------------------------------
// Minimal Khronos Vulkan 1.1/1.2 ABI definitions (compute + transfer subset)
// ---------------------------------------------------------------------------

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t VkResult;

typedef struct VkInstance_T *VkInstance;
typedef struct VkPhysicalDevice_T *VkPhysicalDevice;
typedef struct VkDevice_T *VkDevice;
typedef struct VkQueue_T *VkQueue;
typedef struct VkCommandBuffer_T *VkCommandBuffer;

typedef uint64_t VkBuffer;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkShaderModule;
typedef uint64_t VkPipeline;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipelineCache;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;
typedef uint64_t VkSemaphore;

#define VK_NULL_HANDLE 0
#define VK_TRUE 1u
#define VK_FALSE 0u
#define VK_WHOLE_SIZE (~0ULL)
#define VK_SUCCESS 0
#define VK_ERROR_OUT_OF_POOL_MEMORY (-1000069000)
#define VK_ERROR_FRAGMENTED_POOL (-12)

#define VK_MAKE_VERSION(maj, min, pat) ((((uint32_t)(maj)) << 22) | (((uint32_t)(min)) << 12) | ((uint32_t)(pat)))
#define VK_API_VERSION_1_1 VK_MAKE_VERSION(1, 1, 0)
#define VK_API_VERSION_1_2 VK_MAKE_VERSION(1, 2, 0)

#define VK_STRUCTURE_TYPE_APPLICATION_INFO 0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO 1
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO 2
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO 3
#define VK_STRUCTURE_TYPE_SUBMIT_INFO 4
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO 5
#define VK_STRUCTURE_TYPE_FENCE_CREATE_INFO 8
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO 12
#define VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO 16
#define VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO 18
#define VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO 29
#define VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO 30
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO 32
#define VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO 33
#define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO 34
#define VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET 35
#define VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO 39
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO 40
#define VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO 42
#define VK_STRUCTURE_TYPE_MEMORY_BARRIER 46
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 1000059000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 1000059001
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 1000059006
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT 1000237000
#define VK_MEMORY_HEAP_DEVICE_LOCAL_BIT 0x00000001u
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES 1000082000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES 1000083000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES 1000094000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES 1000168000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES 1000177000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES 1000211000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR 1000506000
#define VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR 1000506001

#define VK_COMPONENT_TYPE_FLOAT16_KHR 0u
#define VK_COMPONENT_TYPE_FLOAT32_KHR 1u
#define VK_SCOPE_SUBGROUP_KHR 3u

#define VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU 1
#define VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU 2

#define VK_QUEUE_GRAPHICS_BIT 0x00000001u
#define VK_QUEUE_COMPUTE_BIT 0x00000002u
#define VK_QUEUE_TRANSFER_BIT 0x00000004u

#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT 0x00000001u
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT 0x00000002u
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x00000004u
#define VK_MEMORY_PROPERTY_HOST_CACHED_BIT 0x00000008u

#define VK_BUFFER_USAGE_TRANSFER_SRC_BIT 0x00000001u
#define VK_BUFFER_USAGE_TRANSFER_DST_BIT 0x00000002u
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT 0x00000020u
#define VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT 0x00000100u
#define VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT 0x00000002u
#define VK_ACCESS_INDIRECT_COMMAND_READ_BIT 0x00000001u

#define VK_SHARING_MODE_EXCLUSIVE 0
#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 7
#define VK_SHADER_STAGE_COMPUTE_BIT 0x00000020u
#define VK_PIPELINE_BIND_POINT_COMPUTE 1
#define VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT 0x00000002u
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY 0
#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 0x00000001u

#define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT 0x00000800u
#define VK_PIPELINE_STAGE_TRANSFER_BIT 0x00001000u
#define VK_ACCESS_SHADER_READ_BIT 0x00000020u
#define VK_ACCESS_SHADER_WRITE_BIT 0x00000040u
#define VK_ACCESS_TRANSFER_READ_BIT 0x00000800u
#define VK_ACCESS_TRANSFER_WRITE_BIT 0x00001000u

typedef struct {
  uint32_t sType;
  const void *pNext;
  const char *pApplicationName;
  uint32_t applicationVersion;
  const char *pEngineName;
  uint32_t engineVersion;
  uint32_t apiVersion;
} VkApplicationInfo;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags flags;
  const VkApplicationInfo *pApplicationInfo;
  uint32_t enabledLayerCount;
  const char *const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char *const *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct {
  uint32_t maxImageDimension1D;
  uint32_t maxImageDimension2D;
  uint32_t maxImageDimension3D;
  uint32_t maxImageDimensionCube;
  uint32_t maxImageArrayLayers;
  uint32_t maxTexelBufferElements;
  uint32_t maxUniformBufferRange;
  uint32_t maxStorageBufferRange;
  uint32_t maxPushConstantsSize;
  uint32_t maxMemoryAllocationCount;
  uint32_t maxSamplerAllocationCount;
  VkDeviceSize bufferImageGranularity;
  VkDeviceSize sparseAddressSpaceSize;
  uint32_t maxBoundDescriptorSets;
  uint32_t maxPerStageDescriptorSamplers;
  uint32_t maxPerStageDescriptorUniformBuffers;
  uint32_t maxPerStageDescriptorStorageBuffers;
  uint32_t maxPerStageDescriptorSampledImages;
  uint32_t maxPerStageDescriptorStorageImages;
  uint32_t maxPerStageDescriptorInputAttachments;
  uint32_t maxPerStageResources;
  uint32_t maxDescriptorSetSamplers;
  uint32_t maxDescriptorSetUniformBuffers;
  uint32_t maxDescriptorSetUniformBuffersDynamic;
  uint32_t maxDescriptorSetStorageBuffers;
  uint32_t maxDescriptorSetStorageBuffersDynamic;
  uint32_t maxDescriptorSetSampledImages;
  uint32_t maxDescriptorSetStorageImages;
  uint32_t maxDescriptorSetInputAttachments;
  uint32_t maxVertexInputAttributes;
  uint32_t maxVertexInputBindings;
  uint32_t maxVertexInputAttributeOffset;
  uint32_t maxVertexInputBindingStride;
  uint32_t maxVertexOutputComponents;
  uint32_t maxTessellationGenerationLevel;
  uint32_t maxTessellationPatchSize;
  uint32_t maxTessellationControlPerVertexInputComponents;
  uint32_t maxTessellationControlPerVertexOutputComponents;
  uint32_t maxTessellationControlPerPatchOutputComponents;
  uint32_t maxTessellationControlTotalOutputComponents;
  uint32_t maxTessellationEvaluationInputComponents;
  uint32_t maxTessellationEvaluationOutputComponents;
  uint32_t maxGeometryShaderInvocations;
  uint32_t maxGeometryInputComponents;
  uint32_t maxGeometryOutputComponents;
  uint32_t maxGeometryOutputVertices;
  uint32_t maxGeometryTotalOutputComponents;
  uint32_t maxFragmentInputComponents;
  uint32_t maxFragmentOutputAttachments;
  uint32_t maxFragmentDualSrcAttachments;
  uint32_t maxFragmentCombinedOutputResources;
  uint32_t maxComputeSharedMemorySize;
  uint32_t maxComputeWorkGroupCount[3];
  uint32_t maxComputeWorkGroupInvocations;
  uint32_t maxComputeWorkGroupSize[3];
  uint32_t subPixelPrecisionBits;
  uint32_t subTexelPrecisionBits;
  uint32_t mipmapPrecisionBits;
  uint32_t maxDrawIndexedIndexValue;
  uint32_t maxDrawIndirectCount;
  float maxSamplerLodBias;
  float maxSamplerAnisotropy;
  uint32_t maxViewports;
  uint32_t maxViewportDimensions[2];
  float viewportBoundsRange[2];
  uint32_t viewportSubPixelBits;
  size_t minMemoryMapAlignment;
  VkDeviceSize minTexelBufferOffsetAlignment;
  VkDeviceSize minUniformBufferOffsetAlignment;
  VkDeviceSize minStorageBufferOffsetAlignment;
  uint8_t _rest[512];
} VkPhysicalDeviceLimits;

typedef struct {
  uint32_t apiVersion;
  uint32_t driverVersion;
  uint32_t vendorID;
  uint32_t deviceID;
  uint32_t deviceType;
  char deviceName[256];
  uint8_t pipelineCacheUUID[16];
  VkPhysicalDeviceLimits limits;
} VkPhysicalDeviceProperties;

typedef struct {
  uint32_t sType;
  void *pNext;
  VkPhysicalDeviceProperties properties;
} VkPhysicalDeviceProperties2;

typedef struct {
  uint32_t sType;
  void *pNext;
  uint32_t subgroupSize;
  VkFlags supportedStages;
  VkFlags supportedOperations;
  VkBool32 quadOperationsInAllStages;
} VkPhysicalDeviceSubgroupProperties;

typedef struct {
  uint32_t sType;
  void *pNext;
  uint32_t maxPerSetDescriptors;
  VkDeviceSize maxMemoryAllocationSize;
} VkPhysicalDeviceMaintenance3Properties;

typedef struct {
  VkBool32 _f[55];
} VkPhysicalDeviceFeatures;

typedef struct {
  uint32_t sType;
  void *pNext;
  VkPhysicalDeviceFeatures features;
} VkPhysicalDeviceFeatures2;

typedef struct {
  uint32_t sType;
  void *pNext;
  VkBool32 storageBuffer16BitAccess;
  VkBool32 uniformAndStorageBuffer16BitAccess;
  VkBool32 storagePushConstant16;
  VkBool32 storageInputOutput16;
} VkPhysicalDevice16BitStorageFeatures;

typedef struct {
  uint32_t sType;
  void *pNext;
  VkBool32 storageBuffer8BitAccess;
  VkBool32 uniformAndStorageBuffer8BitAccess;
  VkBool32 storagePushConstant8;
} VkPhysicalDevice8BitStorageFeatures;

typedef struct {
  uint32_t sType;
  void *pNext;
  VkBool32 shaderFloat16;
  VkBool32 shaderInt8;
} VkPhysicalDeviceShaderFloat16Int8Features;

typedef struct {
  uint32_t sType;
  void *pNext;
  VkBool32 vulkanMemoryModel;
  VkBool32 vulkanMemoryModelDeviceScope;
  VkBool32 vulkanMemoryModelAvailabilityVisibilityChains;
} VkPhysicalDeviceVulkanMemoryModelFeatures;

typedef struct {
  uint32_t sType;
  void *pNext;
  VkBool32 cooperativeMatrix;
  VkBool32 cooperativeMatrixRobustBufferAccess;
} VkPhysicalDeviceCooperativeMatrixFeaturesKHR;

typedef struct {
  uint32_t sType;
  void *pNext;
  VkBool32 shaderIntegerDotProduct;
} VkPhysicalDeviceShaderIntegerDotProductFeatures;

typedef struct {
  uint32_t sType;
  void *pNext;
  VkBool32 subgroupSizeControl;
  VkBool32 computeFullSubgroups;
} VkPhysicalDeviceSubgroupSizeControlFeaturesEXT;

typedef struct {
  uint32_t sType;
  void *pNext;
  uint32_t minSubgroupSize;
  uint32_t maxSubgroupSize;
  uint32_t maxComputeWorkgroupSubgroups;
  VkFlags requiredSubgroupSizeStages;
} VkPhysicalDeviceSubgroupSizeControlPropertiesEXT;

typedef struct {
  uint32_t sType;
  void *pNext;
  uint32_t requiredSubgroupSize;
} VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT;

typedef struct {
  uint32_t sType;
  void *pNext;
  VkBool32 integerDotProduct8BitUnsignedAccelerated;
  VkBool32 integerDotProduct8BitSignedAccelerated;
  VkBool32 integerDotProduct8BitMixedSignednessAccelerated;
  VkBool32 integerDotProduct4x8BitPackedUnsignedAccelerated;
  VkBool32 integerDotProduct4x8BitPackedSignedAccelerated;
  VkBool32 integerDotProduct4x8BitPackedMixedSignednessAccelerated;
  VkBool32 _rest[24];
} VkPhysicalDeviceShaderIntegerDotProductProperties;

typedef struct {
  uint32_t sType;
  void *pNext;
  uint32_t MSize;
  uint32_t NSize;
  uint32_t KSize;
  uint32_t AType;
  uint32_t BType;
  uint32_t CType;
  uint32_t ResultType;
  VkBool32 saturatingAccumulation;
  uint32_t scope;
} VkCooperativeMatrixPropertiesKHR;

typedef struct {
  VkFlags queueFlags;
  uint32_t queueCount;
  uint32_t timestampValidBits;
  uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties;

typedef struct {
  VkFlags propertyFlags;
  uint32_t heapIndex;
} VkMemoryType;

typedef struct {
  VkDeviceSize size;
  VkFlags flags;
} VkMemoryHeap;

typedef struct {
  uint32_t memoryTypeCount;
  VkMemoryType memoryTypes[32];
  uint32_t memoryHeapCount;
  VkMemoryHeap memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;

typedef struct {
  char extensionName[256];
  uint32_t specVersion;
} VkExtensionProperties;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags flags;
  uint32_t queueFamilyIndex;
  uint32_t queueCount;
  const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags flags;
  uint32_t queueCreateInfoCount;
  const VkDeviceQueueCreateInfo *pQueueCreateInfos;
  uint32_t enabledLayerCount;
  const char *const *ppEnabledLayerNames;
  uint32_t enabledExtensionCount;
  const char *const *ppEnabledExtensionNames;
  const VkPhysicalDeviceFeatures *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags flags;
  VkDeviceSize size;
  VkFlags usage;
  uint32_t sharingMode;
  uint32_t queueFamilyIndexCount;
  const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct {
  VkDeviceSize size;
  VkDeviceSize alignment;
  uint32_t memoryTypeBits;
} VkMemoryRequirements;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkDeviceSize allocationSize;
  uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct {
  VkDeviceSize srcOffset;
  VkDeviceSize dstOffset;
  VkDeviceSize size;
} VkBufferCopy;

typedef struct {
  uint32_t binding;
  uint32_t descriptorType;
  uint32_t descriptorCount;
  VkFlags stageFlags;
  const void *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags flags;
  uint32_t bindingCount;
  const VkDescriptorSetLayoutBinding *pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct {
  VkFlags stageFlags;
  uint32_t offset;
  uint32_t size;
} VkPushConstantRange;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags flags;
  uint32_t setLayoutCount;
  const VkDescriptorSetLayout *pSetLayouts;
  uint32_t pushConstantRangeCount;
  const VkPushConstantRange *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags flags;
  size_t codeSize;
  const uint32_t *pCode;
} VkShaderModuleCreateInfo;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags flags;
  VkFlags stage;
  VkShaderModule module;
  const char *pName;
  const void *pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags flags;
  VkPipelineShaderStageCreateInfo stage;
  VkPipelineLayout layout;
  VkPipeline basePipelineHandle;
  int32_t basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct {
  uint32_t type;
  uint32_t descriptorCount;
} VkDescriptorPoolSize;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags flags;
  uint32_t maxSets;
  uint32_t poolSizeCount;
  const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkDescriptorPool descriptorPool;
  uint32_t descriptorSetCount;
  const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct {
  VkBuffer buffer;
  VkDeviceSize offset;
  VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkDescriptorSet dstSet;
  uint32_t dstBinding;
  uint32_t dstArrayElement;
  uint32_t descriptorCount;
  uint32_t descriptorType;
  const void *pImageInfo;
  const VkDescriptorBufferInfo *pBufferInfo;
  const void *pTexelBufferView;
} VkWriteDescriptorSet;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags flags;
  uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkCommandPool commandPool;
  uint32_t level;
  uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags flags;
  const void *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags srcAccessMask;
  VkFlags dstAccessMask;
} VkMemoryBarrier;

typedef struct {
  uint32_t sType;
  const void *pNext;
  uint32_t waitSemaphoreCount;
  const VkSemaphore *pWaitSemaphores;
  const VkFlags *pWaitDstStageMask;
  uint32_t commandBufferCount;
  const VkCommandBuffer *pCommandBuffers;
  uint32_t signalSemaphoreCount;
  const VkSemaphore *pSignalSemaphores;
} VkSubmitInfo;

typedef struct {
  uint32_t sType;
  const void *pNext;
  VkFlags flags;
} VkFenceCreateInfo;

// Function pointer typedefs
typedef void (XV_VKCALL *PFN_vkVoidFunction)(void);
typedef PFN_vkVoidFunction (XV_VKCALL *PFN_vkGetInstanceProcAddr)(VkInstance, const char *);
typedef PFN_vkVoidFunction (XV_VKCALL *PFN_vkGetDeviceProcAddr)(VkDevice, const char *);
typedef VkResult (XV_VKCALL *PFN_vkCreateInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
typedef void (XV_VKCALL *PFN_vkDestroyInstance)(VkInstance, const void *);
typedef VkResult (XV_VKCALL *PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef void (XV_VKCALL *PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties *);
typedef void (XV_VKCALL *PFN_vkGetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2 *);
typedef void (XV_VKCALL *PFN_vkGetPhysicalDeviceFeatures2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2 *);
typedef void (XV_VKCALL *PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
typedef void (XV_VKCALL *PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
typedef VkResult (XV_VKCALL *PFN_vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char *, uint32_t *, VkExtensionProperties *);
typedef VkResult (XV_VKCALL *PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)(VkPhysicalDevice, uint32_t *, VkCooperativeMatrixPropertiesKHR *);
typedef VkResult (XV_VKCALL *PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
typedef void (XV_VKCALL *PFN_vkDestroyDevice)(VkDevice, const void *);
typedef void (XV_VKCALL *PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);
typedef VkResult (XV_VKCALL *PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
typedef void (XV_VKCALL *PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const void *);
typedef void (XV_VKCALL *PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
typedef VkResult (XV_VKCALL *PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
typedef void (XV_VKCALL *PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const void *);
typedef VkResult (XV_VKCALL *PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (XV_VKCALL *PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
typedef void (XV_VKCALL *PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkResult (XV_VKCALL *PFN_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo *, const void *, VkShaderModule *);
typedef void (XV_VKCALL *PFN_vkDestroyShaderModule)(VkDevice, VkShaderModule, const void *);
typedef VkResult (XV_VKCALL *PFN_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const void *, VkDescriptorSetLayout *);
typedef void (XV_VKCALL *PFN_vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void *);
typedef VkResult (XV_VKCALL *PFN_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo *, const void *, VkPipelineLayout *);
typedef void (XV_VKCALL *PFN_vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void *);
typedef VkResult (XV_VKCALL *PFN_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *, const void *, VkPipeline *);
typedef void (XV_VKCALL *PFN_vkDestroyPipeline)(VkDevice, VkPipeline, const void *);
typedef VkResult (XV_VKCALL *PFN_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo *, const void *, VkDescriptorPool *);
typedef void (XV_VKCALL *PFN_vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void *);
typedef VkResult (XV_VKCALL *PFN_vkResetDescriptorPool)(VkDevice, VkDescriptorPool, VkFlags);
typedef VkResult (XV_VKCALL *PFN_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
typedef void (XV_VKCALL *PFN_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
typedef VkResult (XV_VKCALL *PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
typedef void (XV_VKCALL *PFN_vkDestroyCommandPool)(VkDevice, VkCommandPool, const void *);
typedef VkResult (XV_VKCALL *PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
typedef VkResult (XV_VKCALL *PFN_vkResetCommandBuffer)(VkCommandBuffer, VkFlags);
typedef VkResult (XV_VKCALL *PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
typedef VkResult (XV_VKCALL *PFN_vkEndCommandBuffer)(VkCommandBuffer);
typedef void (XV_VKCALL *PFN_vkCmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline);
typedef void (XV_VKCALL *PFN_vkCmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);
typedef void (XV_VKCALL *PFN_vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void *);
typedef void (XV_VKCALL *PFN_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
typedef void (XV_VKCALL *PFN_vkCmdDispatchIndirect)(VkCommandBuffer, VkBuffer, VkDeviceSize);
typedef void (XV_VKCALL *PFN_vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *);
typedef void (XV_VKCALL *PFN_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy *);
typedef void (XV_VKCALL *PFN_vkCmdFillBuffer)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t);
typedef VkResult (XV_VKCALL *PFN_vkCreateFence)(VkDevice, const VkFenceCreateInfo *, const void *, VkFence *);
typedef void (XV_VKCALL *PFN_vkDestroyFence)(VkDevice, VkFence, const void *);
typedef VkResult (XV_VKCALL *PFN_vkWaitForFences)(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
typedef VkResult (XV_VKCALL *PFN_vkResetFences)(VkDevice, uint32_t, const VkFence *);
typedef VkResult (XV_VKCALL *PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);

// ---------------------------------------------------------------------------
// Global engine state
// ---------------------------------------------------------------------------

enum {
  XV_KIND_NONE = 0,
  XV_KIND_BUFFER = 1,
  XV_KIND_PIPELINE = 2,
  XV_KIND_ALIAS = 3,
};

typedef struct {
  int kind;
  // Buffer
  VkBuffer buf;
  VkDeviceMemory mem;
  int slab_idx;      // >= 0 if sub-allocated from G.slabs[slab_idx], -1 if dedicated
  int64_t len;       // logical requested byte length
  int64_t alloc_len; // aligned actual Vulkan buffer length (multiple of 4)
  void *mapped;      // non-NULL only if host-visible fallback
  // Pipeline
  VkPipeline pipe;
  VkPipelineLayout layout;
  VkDescriptorSetLayout dsl;
  int64_t num_bufs;
  int64_t push_bytes;
  // Alias
  int64_t target;
  int64_t offset;
} XvSlot;

#define XV_STAGING_SIZE (32LL * 1024 * 1024)
#define XV_SLAB_SIZE (256LL * 1024 * 1024)
#define XV_SLAB_MAX_BUF (128LL * 1024 * 1024)
#define XV_MAX_SLABS 128
#define XV_POOL_MAX_SETS 4096u
#define XV_POOL_MAX_DESC 32768u
#define XV_MAX_POOLS 64
#define XV_MAX_BINDINGS 16
#define XV_DESC_CACHE_SIZE 4096
#define XV_DESC_CACHE_MASK (XV_DESC_CACHE_SIZE - 1)
#define XV_DESC_CACHE_MAX_USED 3584

typedef struct {
  int used;
  VkDescriptorSetLayout dsl;
  int64_t buf_count;
  int64_t handles[XV_MAX_BINDINGS];
  VkDescriptorBufferInfo dbis[XV_MAX_BINDINGS];
  VkDescriptorSet ds;
} XvDescCacheEntry;

typedef struct {
  VkDeviceMemory mem;
  uint32_t mem_type;
  int64_t size;
  int64_t used;
  int refs;
} XvSlab;

typedef struct XvState {
  int initialized;
  int failed;
  char err[512];
  char device_name[320];

  // Dynamic library & function pointers
  void *lib;
  PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
  PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr;
  PFN_vkCreateInstance vkCreateInstance;
  PFN_vkDestroyInstance vkDestroyInstance;
  PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices;
  PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties;
  PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2;
  PFN_vkGetPhysicalDeviceFeatures2 vkGetPhysicalDeviceFeatures2;
  PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties;
  PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties;
  PFN_vkCreateDevice vkCreateDevice;
  PFN_vkDestroyDevice vkDestroyDevice;
  PFN_vkGetDeviceQueue vkGetDeviceQueue;

  PFN_vkCreateBuffer vkCreateBuffer;
  PFN_vkDestroyBuffer vkDestroyBuffer;
  PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements;
  PFN_vkAllocateMemory vkAllocateMemory;
  PFN_vkFreeMemory vkFreeMemory;
  PFN_vkBindBufferMemory vkBindBufferMemory;
  PFN_vkMapMemory vkMapMemory;
  PFN_vkUnmapMemory vkUnmapMemory;
  PFN_vkCreateShaderModule vkCreateShaderModule;
  PFN_vkDestroyShaderModule vkDestroyShaderModule;
  PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout;
  PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout;
  PFN_vkCreatePipelineLayout vkCreatePipelineLayout;
  PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout;
  PFN_vkCreateComputePipelines vkCreateComputePipelines;
  PFN_vkDestroyPipeline vkDestroyPipeline;
  PFN_vkCreateDescriptorPool vkCreateDescriptorPool;
  PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool;
  PFN_vkResetDescriptorPool vkResetDescriptorPool;
  PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets;
  PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets;
  PFN_vkCreateCommandPool vkCreateCommandPool;
  PFN_vkDestroyCommandPool vkDestroyCommandPool;
  PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers;
  PFN_vkResetCommandBuffer vkResetCommandBuffer;
  PFN_vkBeginCommandBuffer vkBeginCommandBuffer;
  PFN_vkEndCommandBuffer vkEndCommandBuffer;
  PFN_vkCmdBindPipeline vkCmdBindPipeline;
  PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets;
  PFN_vkCmdPushConstants vkCmdPushConstants;
  PFN_vkCmdDispatch vkCmdDispatch;
  PFN_vkCmdDispatchIndirect vkCmdDispatchIndirect;
  PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier;
  PFN_vkCmdCopyBuffer vkCmdCopyBuffer;
  PFN_vkCmdFillBuffer vkCmdFillBuffer;
  PFN_vkCreateFence vkCreateFence;
  PFN_vkDestroyFence vkDestroyFence;
  PFN_vkWaitForFences vkWaitForFences;
  PFN_vkResetFences vkResetFences;
  PFN_vkQueueSubmit vkQueueSubmit;

  // Vulkan objects
  VkInstance instance;
  VkPhysicalDevice phys;
  VkDevice dev;
  uint32_t queue_family;
  VkQueue queue;
  VkPhysicalDeviceMemoryProperties mem_props;
  int is_discrete;
  int64_t vram_total_bytes;
  int64_t vram_avail_bytes;
  int64_t auto_vram_budget;
  int vram_budget_explicit;

  // Device capabilities
  int64_t max_buffer;
  int64_t min_ssbo_align;
  int64_t max_push_bytes;
  int64_t subgroup_size;
  int has_fp16;
  int has_int8;
  int has_coop_matrix;
  int has_int_dot;
  int has_wave32;
  int use_wave32;

  // Command pool, compute batch cmd/fence, transfer cmd/fence
  VkCommandPool cmd_pool;
  VkCommandBuffer batch_cmd;
  VkFence batch_fence;
  VkCommandBuffer xfer_cmd;
  VkFence xfer_fence;

  // Descriptor pools (scratch reset at xv_begin when used)
  VkDescriptorPool desc_pools[XV_MAX_POOLS];
  int num_desc_pools;
  int cur_desc_pool;
  int scratch_used_in_batch;

  // Persistent descriptor-set cache (eliminates per-step vkAllocate/UpdateDescriptorSets)
  VkDescriptorPool cache_desc_pool;
  XvDescCacheEntry *desc_cache;
  int cache_used;
  int cache_dead;
  int cache_needs_reset;
  int64_t desc_cache_hits;
  int64_t desc_cache_misses;

  // Staging buffer (persistently mapped, HOST_VISIBLE | HOST_COHERENT)
  VkBuffer staging_buf;
  VkDeviceMemory staging_mem;
  void *staging_ptr;
  int64_t staging_len;

  // Readback scratch buffer (only used when read > staging_len)
  unsigned char *read_scratch;
  int64_t read_scratch_cap;

  // Cached open file handle for fast streaming GGUF / safetensors reads
  char cached_path[1024];
#if defined(_WIN32)
  HANDLE cached_file;
#else
  FILE *cached_file;
#endif

  // Batch state
  int in_batch;
  int batch_dispatches;
  int batch_dirty_transfer;
  int64_t batch_t0;
  int64_t last_encode_us;
  int64_t last_gpu_us;

  // Handle table (1-based; 0 is invalid)
  XvSlot *slots;
  int64_t slot_cap;
  int64_t live_buffers;
  int64_t cur_gpu_bytes;
  int64_t peak_gpu_bytes;
  int64_t vram_budget;
  int64_t cur_vram_bytes;
  int64_t cur_host_bytes;

  // DEVICE_LOCAL memory slab sub-allocator (huge-page friendly, cuts WDDM residency overhead)
  XvSlab slabs[XV_MAX_SLABS];
} XvState;

static XvState *G_ptr = NULL;
static inline XvState *xv_state(void) {
  if (!G_ptr) G_ptr = (XvState *)calloc(1, sizeof(XvState));
  return G_ptr;
}
#define G (*xv_state())

static void set_err(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(G.err, sizeof(G.err), fmt, ap);
  va_end(ap);
}

static void clear_err(void) {
  G.err[0] = '\0';
}

int64_t xv_now_us(void) {
#if defined(_WIN32)
  static LARGE_INTEGER freq = {0};
  if (freq.QuadPart == 0) {
    QueryPerformanceFrequency(&freq);
  }
  LARGE_INTEGER now;
  QueryPerformanceCounter(&now);
  return (int64_t)((now.QuadPart / freq.QuadPart) * 1000000LL +
                   ((now.QuadPart % freq.QuadPart) * 1000000LL) / freq.QuadPart);
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000LL + (int64_t)(ts.tv_nsec / 1000LL);
#endif
}

static int64_t alloc_slot(void) {
  for (int64_t i = 1; i < G.slot_cap; i++) {
    if (G.slots[i].kind == XV_KIND_NONE) {
      memset(&G.slots[i], 0, sizeof(XvSlot));
      return i;
    }
  }
  int64_t new_cap = G.slot_cap == 0 ? 256 : G.slot_cap * 2;
  XvSlot *ns = (XvSlot *)realloc(G.slots, (size_t)new_cap * sizeof(XvSlot));
  if (!ns) {
    set_err("out of host memory allocating handle table");
    return 0;
  }
  memset(ns + G.slot_cap, 0, (size_t)(new_cap - G.slot_cap) * sizeof(XvSlot));
  int64_t idx = G.slot_cap == 0 ? 1 : G.slot_cap;
  G.slots = ns;
  G.slot_cap = new_cap;
  return idx;
}

static XvSlot *get_slot(int64_t h) {
  if (h <= 0 || h >= G.slot_cap) return NULL;
  if (G.slots[h].kind == XV_KIND_NONE) return NULL;
  return &G.slots[h];
}

// Resolve a buffer or alias handle to (XvSlot* of underlying buffer, byte offset).
static XvSlot *resolve_buf(int64_t h, int64_t *out_offset) {
  if (out_offset) *out_offset = 0;
  XvSlot *s = get_slot(h);
  if (!s) return NULL;
  if (s->kind == XV_KIND_ALIAS) {
    if (out_offset) *out_offset = s->offset;
    s = get_slot(s->target);
    if (!s || s->kind != XV_KIND_BUFFER) return NULL;
    return s;
  }
  if (s->kind != XV_KIND_BUFFER) return NULL;
  return s;
}

static int find_mem_type(uint32_t type_bits, VkFlags required, VkFlags preferred, uint32_t *out_idx) {
  // First pass: required | preferred
  if (preferred) {
    VkFlags want = required | preferred;
    for (uint32_t i = 0; i < G.mem_props.memoryTypeCount; i++) {
      if ((type_bits & (1u << i)) && ((G.mem_props.memoryTypes[i].propertyFlags & want) == want)) {
        *out_idx = i;
        return 1;
      }
    }
  }
  // Pure DEVICE_LOCAL pass: when caller asks for DEVICE_LOCAL without HOST_VISIBLE,
  // prefer non-HOST_VISIBLE memory first so VirtIO-GPU Venus (1 GiB PCI SHM BAR)
  // allocates large model weights in host Metal DEVICE_LOCAL instead of exhausting the SHM BAR.
  if ((required & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
      !(required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
      !(preferred & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
    for (uint32_t i = 0; i < G.mem_props.memoryTypeCount; i++) {
      VkFlags pf = G.mem_props.memoryTypes[i].propertyFlags;
      if ((type_bits & (1u << i)) && ((pf & required) == required) &&
          !(pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
        *out_idx = i;
        return 1;
      }
    }
  }
  // Second pass: required only
  for (uint32_t i = 0; i < G.mem_props.memoryTypeCount; i++) {
    if ((type_bits & (1u << i)) && ((G.mem_props.memoryTypes[i].propertyFlags & required) == required)) {
      *out_idx = i;
      return 1;
    }
  }
  return 0;
}

static int create_vk_buffer(int64_t byte_size, VkFlags usage, VkFlags req_mem, VkFlags pref_mem,
                            VkBuffer *out_buf, VkDeviceMemory *out_mem) {
  VkBufferCreateInfo bci;
  memset(&bci, 0, sizeof(bci));
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = (VkDeviceSize)byte_size;
  bci.usage = usage;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VkResult r = G.vkCreateBuffer(G.dev, &bci, NULL, out_buf);
  if (r != VK_SUCCESS) {
    set_err("vkCreateBuffer(%lld) failed: %d", (long long)byte_size, (int)r);
    return 0;
  }
  VkMemoryRequirements req;
  G.vkGetBufferMemoryRequirements(G.dev, *out_buf, &req);

  uint32_t mem_idx = 0;
  if (!find_mem_type(req.memoryTypeBits, req_mem, pref_mem, &mem_idx)) {
    G.vkDestroyBuffer(G.dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE;
    set_err("no matching Vulkan memory type (bits=0x%x req=0x%x)", req.memoryTypeBits, req_mem);
    return 0;
  }

  VkMemoryAllocateInfo mai;
  memset(&mai, 0, sizeof(mai));
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = mem_idx;

  r = G.vkAllocateMemory(G.dev, &mai, NULL, out_mem);
  if (r != VK_SUCCESS) {
    G.vkDestroyBuffer(G.dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE;
    set_err("vkAllocateMemory(%lld) failed: %d", (long long)req.size, (int)r);
    return 0;
  }

  r = G.vkBindBufferMemory(G.dev, *out_buf, *out_mem, 0);
  if (r != VK_SUCCESS) {
    G.vkFreeMemory(G.dev, *out_mem, NULL);
    G.vkDestroyBuffer(G.dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE;
    *out_mem = VK_NULL_HANDLE;
    set_err("vkBindBufferMemory failed: %d", (int)r);
    return 0;
  }
  return 1;
}

static VkDescriptorPool make_desc_pool(void) {
  VkDescriptorPoolSize ps;
  ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  ps.descriptorCount = XV_POOL_MAX_DESC;

  VkDescriptorPoolCreateInfo dpci;
  memset(&dpci, 0, sizeof(dpci));
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = XV_POOL_MAX_SETS;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &ps;

  VkDescriptorPool pool = VK_NULL_HANDLE;
  VkResult r = G.vkCreateDescriptorPool(G.dev, &dpci, NULL, &pool);
  if (r != VK_SUCCESS) {
    set_err("vkCreateDescriptorPool failed: %d", (int)r);
    return VK_NULL_HANDLE;
  }
  return pool;
}

#define LOAD_IPFN(name) do { \
  G.name = (PFN_##name)G.vkGetInstanceProcAddr(G.instance, #name); \
  if (!G.name) { set_err("missing Vulkan instance symbol: %s", #name); return 0; } \
} while (0)

#define LOAD_DPFN(name) do { \
  G.name = (PFN_##name)G.vkGetDeviceProcAddr(G.dev, #name); \
  if (!G.name) { set_err("missing Vulkan device symbol: %s", #name); return 0; } \
} while (0)

static int xv_init(void) {
  if (G.initialized) return 1;
  if (G.failed) return 0;
  G.failed = 1;

#if defined(_WIN32)
  HMODULE mod = LoadLibraryA("vulkan-1.dll");
  if (!mod) {
    set_err("failed to load vulkan-1.dll (err=%lu)", (unsigned long)GetLastError());
    return 0;
  }
  G.lib = (void *)mod;
  G.vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)(void *)GetProcAddress(mod, "vkGetInstanceProcAddr");
#elif defined(__APPLE__)
  void *mod = dlopen("libvulkan.1.dylib", RTLD_NOW | RTLD_LOCAL);
  if (!mod) mod = dlopen("/opt/homebrew/lib/libvulkan.1.dylib", RTLD_NOW | RTLD_LOCAL);
  if (!mod) mod = dlopen("libMoltenVK.dylib", RTLD_NOW | RTLD_LOCAL);
  if (!mod) {
    set_err("dlopen(libvulkan.1.dylib / libMoltenVK.dylib) failed");
    return 0;
  }
  G.lib = mod;
  G.vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(mod, "vkGetInstanceProcAddr");
#else
  void *mod = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!mod) mod = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
  if (!mod) {
    set_err("failed to load libvulkan.so.1: %s", dlerror());
    return 0;
  }
  G.lib = mod;
  G.vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)dlsym(mod, "vkGetInstanceProcAddr");
#endif
  if (!G.vkGetInstanceProcAddr) {
    set_err("missing vkGetInstanceProcAddr in Vulkan loader");
    return 0;
  }

  G.vkCreateInstance = (PFN_vkCreateInstance)G.vkGetInstanceProcAddr(NULL, "vkCreateInstance");
  if (!G.vkCreateInstance) {
    set_err("missing vkCreateInstance in Vulkan loader");
    return 0;
  }

  VkApplicationInfo app;
  memset(&app, 0, sizeof(app));
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "xo-vulkan";
  app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
  app.pEngineName = "xo-vulkan";
  app.engineVersion = VK_MAKE_VERSION(0, 1, 0);
  app.apiVersion = VK_API_VERSION_1_2;

  VkInstanceCreateInfo ici;
  memset(&ici, 0, sizeof(ici));
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;

  VkResult r = G.vkCreateInstance(&ici, NULL, &G.instance);
  if (r != VK_SUCCESS) {
    // Fallback to Vulkan 1.1 if driver only supports 1.1
    app.apiVersion = VK_API_VERSION_1_1;
    r = G.vkCreateInstance(&ici, NULL, &G.instance);
    if (r != VK_SUCCESS) {
      set_err("vkCreateInstance failed: %d", (int)r);
      return 0;
    }
  }

  LOAD_IPFN(vkDestroyInstance);
  LOAD_IPFN(vkEnumeratePhysicalDevices);
  LOAD_IPFN(vkGetPhysicalDeviceProperties);
  LOAD_IPFN(vkGetPhysicalDeviceProperties2);
  LOAD_IPFN(vkGetPhysicalDeviceFeatures2);
  LOAD_IPFN(vkGetPhysicalDeviceMemoryProperties);
  LOAD_IPFN(vkGetPhysicalDeviceQueueFamilyProperties);
  LOAD_IPFN(vkEnumerateDeviceExtensionProperties);
  LOAD_IPFN(vkCreateDevice);
  LOAD_IPFN(vkGetDeviceProcAddr);

  uint32_t dev_count = 0;
  r = G.vkEnumeratePhysicalDevices(G.instance, &dev_count, NULL);
  if (r != VK_SUCCESS || dev_count == 0) {
    set_err("no Vulkan physical devices found (r=%d, count=%u)", (int)r, dev_count);
    return 0;
  }
  if (dev_count > 32) dev_count = 32;
  VkPhysicalDevice devs[32];
  r = G.vkEnumeratePhysicalDevices(G.instance, &dev_count, devs);
  if (r != VK_SUCCESS) {
    set_err("vkEnumeratePhysicalDevices failed: %d", (int)r);
    return 0;
  }

  // Pick device: XO_VULKAN_DEVICE env index if set, else discrete > integrated > other.
  int forced_idx = -1;
  const char *env_dev = getenv("XO_VULKAN_DEVICE");
  if (env_dev && env_dev[0] != '\0') {
    forced_idx = atoi(env_dev);
  }

  int best_idx = -1;
  int best_score = -1;
  uint32_t best_qf = 0;
  VkPhysicalDeviceProperties best_props;
  memset(&best_props, 0, sizeof(best_props));

  for (uint32_t i = 0; i < dev_count; i++) {
    if (forced_idx >= 0 && (int)i != forced_idx) continue;

    uint32_t qf_count = 0;
    G.vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qf_count, NULL);
    if (qf_count == 0) continue;
    if (qf_count > 32) qf_count = 32;
    VkQueueFamilyProperties qfs[32];
    G.vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qf_count, qfs);

    int found_qf = -1;
    for (uint32_t q = 0; q < qf_count; q++) {
      if (qfs[q].queueCount > 0 && (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
        found_qf = (int)q;
        // Prefer queue family 0 / combined queue first; break on first compute queue.
        break;
      }
    }
    if (found_qf < 0) continue;

    VkPhysicalDeviceProperties props;
    memset(&props, 0, sizeof(props));
    G.vkGetPhysicalDeviceProperties(devs[i], &props);

    int score = 1;
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 3;
    else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 2;

    if (score > best_score) {
      best_score = score;
      best_idx = (int)i;
      best_qf = (uint32_t)found_qf;
      best_props = props;
    }
  }

  if (best_idx < 0) {
    set_err("no Vulkan device with a compute queue found");
    return 0;
  }

  G.phys = devs[best_idx];
  G.queue_family = best_qf;

  // Query extended properties (subgroup size, maintenance3 max allocation size).
  VkPhysicalDeviceSubgroupProperties sg_props;
  memset(&sg_props, 0, sizeof(sg_props));
  sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

  VkPhysicalDeviceMaintenance3Properties m3_props;
  memset(&m3_props, 0, sizeof(m3_props));
  m3_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
  m3_props.pNext = &sg_props;

  VkPhysicalDeviceProperties2 props2;
  memset(&props2, 0, sizeof(props2));
  props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  props2.pNext = &m3_props;
  G.vkGetPhysicalDeviceProperties2(G.phys, &props2);

  uint32_t api_maj = best_props.apiVersion >> 22;
  uint32_t api_min = (best_props.apiVersion >> 12) & 0x3FFu;
  uint32_t api_pat = best_props.apiVersion & 0xFFFu;
  snprintf(G.device_name, sizeof(G.device_name), "%s (Vulkan %u.%u.%u)",
           best_props.deviceName, api_maj, api_min, api_pat);

  G.subgroup_size = sg_props.subgroupSize > 0 ? (int64_t)sg_props.subgroupSize : 32;
  G.max_push_bytes = (int64_t)best_props.limits.maxPushConstantsSize;
  if (G.max_push_bytes < 128) G.max_push_bytes = 128;
  G.min_ssbo_align = (int64_t)best_props.limits.minStorageBufferOffsetAlignment;
  if (G.min_ssbo_align < 4) G.min_ssbo_align = 4;

  int64_t max_ssbo = (int64_t)best_props.limits.maxStorageBufferRange;
  int64_t max_alloc = (int64_t)m3_props.maxMemoryAllocationSize;
  if (max_alloc > 0 && (max_ssbo <= 0 || max_alloc < max_ssbo)) {
    G.max_buffer = max_alloc;
  } else {
    G.max_buffer = max_ssbo > 0 ? max_ssbo : (1LL << 30);
  }

  G.vkGetPhysicalDeviceMemoryProperties(G.phys, &G.mem_props);
  G.is_discrete = (best_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 1 : 0;

  // Compute total DEVICE_LOCAL heap size.
  int64_t dev_local_total = 0;
  for (uint32_t h = 0; h < G.mem_props.memoryHeapCount && h < 16; h++) {
    if (G.mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
      dev_local_total += (int64_t)G.mem_props.memoryHeaps[h].size;
    }
  }
  G.vram_total_bytes = dev_local_total;

  // Enumerate device extensions.
  uint32_t ext_count = 0;
  G.vkEnumerateDeviceExtensionProperties(G.phys, NULL, &ext_count, NULL);
  VkExtensionProperties *exts = NULL;
  if (ext_count > 0) {
    exts = (VkExtensionProperties *)malloc((size_t)ext_count * sizeof(VkExtensionProperties));
    if (exts) {
      G.vkEnumerateDeviceExtensionProperties(G.phys, NULL, &ext_count, exts);
    } else {
      ext_count = 0;
    }
  }
  int ext_16bit = 0, ext_8bit = 0, ext_f16i8 = 0, ext_vmm = 0, ext_coop = 0, ext_intdot = 0, ext_sgsc = 0, ext_mem_budget = 0;
  for (uint32_t i = 0; i < ext_count; i++) {
    if (strcmp(exts[i].extensionName, "VK_KHR_16bit_storage") == 0) ext_16bit = 1;
    else if (strcmp(exts[i].extensionName, "VK_KHR_8bit_storage") == 0) ext_8bit = 1;
    else if (strcmp(exts[i].extensionName, "VK_KHR_shader_float16_int8") == 0) ext_f16i8 = 1;
    else if (strcmp(exts[i].extensionName, "VK_KHR_vulkan_memory_model") == 0) ext_vmm = 1;
    else if (strcmp(exts[i].extensionName, "VK_KHR_cooperative_matrix") == 0) ext_coop = 1;
    else if (strcmp(exts[i].extensionName, "VK_KHR_shader_integer_dot_product") == 0) ext_intdot = 1;
    else if (strcmp(exts[i].extensionName, "VK_EXT_subgroup_size_control") == 0) ext_sgsc = 1;
    else if (strcmp(exts[i].extensionName, "VK_EXT_memory_budget") == 0) ext_mem_budget = 1;
  }
  free(exts);

  // Query VK_EXT_memory_budget when available so Windows WDDM DWM headroom is respected.
  G.vram_avail_bytes = 0;
  if (ext_mem_budget) {
    typedef struct {
      uint32_t sType;
      void *pNext;
      VkDeviceSize heapBudget[16];
      VkDeviceSize heapUsage[16];
    } XvMemBudgetProps;
    typedef struct {
      uint32_t sType;
      void *pNext;
      VkPhysicalDeviceMemoryProperties memoryProperties;
    } XvMemProps2;
    typedef void (XV_VKCALL *PFN_vkGetPhysicalDeviceMemoryProperties2)(VkPhysicalDevice, XvMemProps2 *);
    PFN_vkGetPhysicalDeviceMemoryProperties2 pfn_mp2 =
        (PFN_vkGetPhysicalDeviceMemoryProperties2)
            G.vkGetInstanceProcAddr(G.instance, "vkGetPhysicalDeviceMemoryProperties2");
    if (pfn_mp2) {
      XvMemBudgetProps mb;
      memset(&mb, 0, sizeof(mb));
      mb.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
      XvMemProps2 mp2;
      memset(&mp2, 0, sizeof(mp2));
      mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
      mp2.pNext = &mb;
      pfn_mp2(G.phys, &mp2);
      int64_t avail = 0;
      for (uint32_t h = 0; h < mp2.memoryProperties.memoryHeapCount && h < 16; h++) {
        if (mp2.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
          int64_t bud = (int64_t)mb.heapBudget[h];
          int64_t use = (int64_t)mb.heapUsage[h];
          if (bud > use) avail += (bud - use);
        }
      }
      G.vram_avail_bytes = avail;
    }
  }
  int64_t pct82 = (G.vram_total_bytes * 82LL) / 100LL;
  if (G.vram_avail_bytes > 0) {
    int64_t safe = G.vram_avail_bytes - (1536LL << 20); // leave ~1.5 GiB extra headroom for DWM + KV/activations
    if (safe < (512LL << 20)) safe = G.vram_avail_bytes / 2;
    if (pct82 > 0 && safe > pct82) safe = pct82;
    G.auto_vram_budget = safe;
  } else {
    G.auto_vram_budget = pct82;
  }
  if (!G.vram_budget_explicit && G.is_discrete && G.auto_vram_budget > 0) {
    G.vram_budget = G.auto_vram_budget;
  }

  // Query 16-bit/8-bit/float16/int8/memory-model/cooperative-matrix/int-dot/subgroup-size features.
  VkPhysicalDevice16BitStorageFeatures f16s;
  memset(&f16s, 0, sizeof(f16s));
  f16s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;

  VkPhysicalDevice8BitStorageFeatures f8s;
  memset(&f8s, 0, sizeof(f8s));
  f8s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;

  VkPhysicalDeviceShaderFloat16Int8Features ff16i8;
  memset(&ff16i8, 0, sizeof(ff16i8));
  ff16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;

  VkPhysicalDeviceVulkanMemoryModelFeatures fvmm;
  memset(&fvmm, 0, sizeof(fvmm));
  fvmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;

  VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcoop;
  memset(&fcoop, 0, sizeof(fcoop));
  fcoop.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

  VkPhysicalDeviceShaderIntegerDotProductFeatures fintdot;
  memset(&fintdot, 0, sizeof(fintdot));
  fintdot.sType = 1000280000u; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES

  VkPhysicalDeviceSubgroupSizeControlFeaturesEXT fsgsc;
  memset(&fsgsc, 0, sizeof(fsgsc));
  fsgsc.sType = 1000225002u; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT

  VkPhysicalDeviceFeatures2 feats2;
  memset(&feats2, 0, sizeof(feats2));
  feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

  void **pnext_tail = &feats2.pNext;
  if (ext_16bit || best_props.apiVersion >= VK_API_VERSION_1_1) {
    *pnext_tail = &f16s;
    pnext_tail = &f16s.pNext;
  }
  if (ext_8bit || best_props.apiVersion >= VK_API_VERSION_1_2) {
    *pnext_tail = &f8s;
    pnext_tail = &f8s.pNext;
  }
  if (ext_f16i8 || best_props.apiVersion >= VK_API_VERSION_1_2) {
    *pnext_tail = &ff16i8;
    pnext_tail = &ff16i8.pNext;
  }
  if (ext_vmm || best_props.apiVersion >= VK_API_VERSION_1_2) {
    *pnext_tail = &fvmm;
    pnext_tail = &fvmm.pNext;
  }
  if (ext_coop) {
    *pnext_tail = &fcoop;
    pnext_tail = &fcoop.pNext;
  }
  if (ext_intdot) {
    *pnext_tail = &fintdot;
    pnext_tail = &fintdot.pNext;
  }
  if (ext_sgsc) {
    *pnext_tail = &fsgsc;
    pnext_tail = &fsgsc.pNext;
  }
  G.vkGetPhysicalDeviceFeatures2(G.phys, &feats2);

  G.has_fp16 = (f16s.storageBuffer16BitAccess && ff16i8.shaderFloat16) ? 1 : 0;
  G.has_int8 = (f8s.storageBuffer8BitAccess && ff16i8.shaderInt8) ? 1 : 0;

  int int_dot_ok = 0;
  if (ext_intdot && fintdot.shaderIntegerDotProduct) {
    VkPhysicalDeviceShaderIntegerDotProductProperties dp_props;
    memset(&dp_props, 0, sizeof(dp_props));
    dp_props.sType = 1000280001u; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES
    VkPhysicalDeviceProperties2 dp_p2;
    memset(&dp_p2, 0, sizeof(dp_p2));
    dp_p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    dp_p2.pNext = &dp_props;
    G.vkGetPhysicalDeviceProperties2(G.phys, &dp_p2);
    if (dp_props.integerDotProduct4x8BitPackedSignedAccelerated) {
      int_dot_ok = 1;
    }
  }
  G.has_int_dot = int_dot_ok;

  // On AMD RDNA (default subgroupSize=64, minSubgroupSize=32), Wave32 halves VGPR pressure
  // and doubles wave latency hiding on SIMD32 compute units (unless XO_VULKAN_WAVE64=1).
  int wave32_ok = 0;
  if (ext_sgsc && fsgsc.subgroupSizeControl && G.subgroup_size == 64) {
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sgsc_props;
    memset(&sgsc_props, 0, sizeof(sgsc_props));
    sgsc_props.sType = 1000225000u; // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT
    VkPhysicalDeviceProperties2 sg_p2;
    memset(&sg_p2, 0, sizeof(sg_p2));
    sg_p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    sg_p2.pNext = &sgsc_props;
    G.vkGetPhysicalDeviceProperties2(G.phys, &sg_p2);
    if (sgsc_props.minSubgroupSize <= 32u && sgsc_props.maxSubgroupSize >= 32u &&
        (sgsc_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)) {
      wave32_ok = 1;
    }
  }
  const char *w32_env = getenv("XO_VULKAN_WAVE32");
  const char *f32_env = getenv("XO_VK_FORCE_SUBGROUP32");
  const char *w64_env = getenv("XO_VULKAN_WAVE64");
  int force_w32 = (w32_env && w32_env[0] == '1') || (f32_env && f32_env[0] == '1');
  G.has_wave32 = (wave32_ok && !(w64_env && w64_env[0] == '1')) ? 1 : 0;
  G.use_wave32 = (G.has_wave32 && force_w32) ? 1 : 0;

  // Verify 16x16x16 FP16*FP16->FP32 subgroup cooperative matrix support before enabling.
  int coop_16x16_ok = 0;
  if (ext_coop && fcoop.cooperativeMatrix && fvmm.vulkanMemoryModel && G.has_fp16) {
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR pfn_coop =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            G.vkGetInstanceProcAddr(G.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (pfn_coop) {
      uint32_t cm_count = 0;
      if (pfn_coop(G.phys, &cm_count, NULL) == VK_SUCCESS && cm_count > 0) {
        VkCooperativeMatrixPropertiesKHR *cmps =
            (VkCooperativeMatrixPropertiesKHR *)calloc((size_t)cm_count, sizeof(VkCooperativeMatrixPropertiesKHR));
        if (cmps) {
          for (uint32_t i = 0; i < cm_count; i++) {
            cmps[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
          }
          if (pfn_coop(G.phys, &cm_count, cmps) == VK_SUCCESS) {
            for (uint32_t i = 0; i < cm_count; i++) {
              if (cmps[i].MSize == 16u && cmps[i].NSize == 16u && cmps[i].KSize == 16u &&
                  cmps[i].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                  cmps[i].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                  cmps[i].CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                  cmps[i].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                  cmps[i].scope == VK_SCOPE_SUBGROUP_KHR) {
                coop_16x16_ok = 1;
                break;
              }
            }
          }
          free(cmps);
        }
      }
    }
  }
  G.has_coop_matrix = coop_16x16_ok;

  // Build enabled extensions & feature pNext chain for vkCreateDevice.
  const char *enabled_exts[12];
  uint32_t enabled_ext_count = 0;

  VkPhysicalDevice16BitStorageFeatures en_f16s;
  memset(&en_f16s, 0, sizeof(en_f16s));
  en_f16s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;

  VkPhysicalDevice8BitStorageFeatures en_f8s;
  memset(&en_f8s, 0, sizeof(en_f8s));
  en_f8s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;

  VkPhysicalDeviceShaderFloat16Int8Features en_ff16i8;
  memset(&en_ff16i8, 0, sizeof(en_ff16i8));
  en_ff16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;

  VkPhysicalDeviceVulkanMemoryModelFeatures en_fvmm;
  memset(&en_fvmm, 0, sizeof(en_fvmm));
  en_fvmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;

  VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_fcoop;
  memset(&en_fcoop, 0, sizeof(en_fcoop));
  en_fcoop.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

  VkPhysicalDeviceShaderIntegerDotProductFeatures en_fintdot;
  memset(&en_fintdot, 0, sizeof(en_fintdot));
  en_fintdot.sType = 1000280000u;

  VkPhysicalDeviceSubgroupSizeControlFeaturesEXT en_fsgsc;
  memset(&en_fsgsc, 0, sizeof(en_fsgsc));
  en_fsgsc.sType = 1000225002u;

  void *dev_pnext = NULL;
  if (f16s.storageBuffer16BitAccess) {
    en_f16s.storageBuffer16BitAccess = VK_TRUE;
    en_f16s.uniformAndStorageBuffer16BitAccess = f16s.uniformAndStorageBuffer16BitAccess;
    en_f16s.pNext = dev_pnext;
    dev_pnext = &en_f16s;
    if (ext_16bit && best_props.apiVersion < VK_API_VERSION_1_1) {
      enabled_exts[enabled_ext_count++] = "VK_KHR_16bit_storage";
    }
  }
  if (f8s.storageBuffer8BitAccess) {
    en_f8s.storageBuffer8BitAccess = VK_TRUE;
    en_f8s.uniformAndStorageBuffer8BitAccess = f8s.uniformAndStorageBuffer8BitAccess;
    en_f8s.pNext = dev_pnext;
    dev_pnext = &en_f8s;
    if (ext_8bit && best_props.apiVersion < VK_API_VERSION_1_2) {
      enabled_exts[enabled_ext_count++] = "VK_KHR_8bit_storage";
    }
  }
  if (ff16i8.shaderFloat16 || ff16i8.shaderInt8) {
    en_ff16i8.shaderFloat16 = ff16i8.shaderFloat16;
    en_ff16i8.shaderInt8 = ff16i8.shaderInt8;
    en_ff16i8.pNext = dev_pnext;
    dev_pnext = &en_ff16i8;
    if (ext_f16i8 && best_props.apiVersion < VK_API_VERSION_1_2) {
      enabled_exts[enabled_ext_count++] = "VK_KHR_shader_float16_int8";
    }
  }
  if (fvmm.vulkanMemoryModel) {
    en_fvmm.vulkanMemoryModel = VK_TRUE;
    en_fvmm.vulkanMemoryModelDeviceScope = fvmm.vulkanMemoryModelDeviceScope;
    en_fvmm.pNext = dev_pnext;
    dev_pnext = &en_fvmm;
    if (ext_vmm && best_props.apiVersion < VK_API_VERSION_1_2) {
      enabled_exts[enabled_ext_count++] = "VK_KHR_vulkan_memory_model";
    }
  }
  if (coop_16x16_ok) {
    en_fcoop.cooperativeMatrix = VK_TRUE;
    en_fcoop.pNext = dev_pnext;
    dev_pnext = &en_fcoop;
    enabled_exts[enabled_ext_count++] = "VK_KHR_cooperative_matrix";
  }
  if (int_dot_ok) {
    en_fintdot.shaderIntegerDotProduct = VK_TRUE;
    en_fintdot.pNext = dev_pnext;
    dev_pnext = &en_fintdot;
    enabled_exts[enabled_ext_count++] = "VK_KHR_shader_integer_dot_product";
  }
  if (G.has_wave32) {
    en_fsgsc.subgroupSizeControl = VK_TRUE;
    en_fsgsc.pNext = dev_pnext;
    dev_pnext = &en_fsgsc;
    enabled_exts[enabled_ext_count++] = "VK_EXT_subgroup_size_control";
  }

  // Enable shaderInt16 (VkPhysicalDeviceFeatures field index 41) if supported.
  VkPhysicalDeviceFeatures en_core;
  memset(&en_core, 0, sizeof(en_core));
  en_core._f[41] = feats2.features._f[41];

  float q_prio = 1.0f;
  VkDeviceQueueCreateInfo qci;
  memset(&qci, 0, sizeof(qci));
  qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci.queueFamilyIndex = G.queue_family;
  qci.queueCount = 1;
  qci.pQueuePriorities = &q_prio;

  VkDeviceCreateInfo dci;
  memset(&dci, 0, sizeof(dci));
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.pNext = dev_pnext;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = enabled_ext_count;
  dci.ppEnabledExtensionNames = enabled_exts;
  dci.pEnabledFeatures = &en_core;

  r = G.vkCreateDevice(G.phys, &dci, NULL, &G.dev);
  if (r != VK_SUCCESS) {
    set_err("vkCreateDevice failed: %d", (int)r);
    return 0;
  }

  LOAD_DPFN(vkDestroyDevice);
  LOAD_DPFN(vkGetDeviceQueue);
  LOAD_DPFN(vkCreateBuffer);
  LOAD_DPFN(vkDestroyBuffer);
  LOAD_DPFN(vkGetBufferMemoryRequirements);
  LOAD_DPFN(vkAllocateMemory);
  LOAD_DPFN(vkFreeMemory);
  LOAD_DPFN(vkBindBufferMemory);
  LOAD_DPFN(vkMapMemory);
  LOAD_DPFN(vkUnmapMemory);
  LOAD_DPFN(vkCreateShaderModule);
  LOAD_DPFN(vkDestroyShaderModule);
  LOAD_DPFN(vkCreateDescriptorSetLayout);
  LOAD_DPFN(vkDestroyDescriptorSetLayout);
  LOAD_DPFN(vkCreatePipelineLayout);
  LOAD_DPFN(vkDestroyPipelineLayout);
  LOAD_DPFN(vkCreateComputePipelines);
  LOAD_DPFN(vkDestroyPipeline);
  LOAD_DPFN(vkCreateDescriptorPool);
  LOAD_DPFN(vkDestroyDescriptorPool);
  LOAD_DPFN(vkResetDescriptorPool);
  LOAD_DPFN(vkAllocateDescriptorSets);
  LOAD_DPFN(vkUpdateDescriptorSets);
  LOAD_DPFN(vkCreateCommandPool);
  LOAD_DPFN(vkDestroyCommandPool);
  LOAD_DPFN(vkAllocateCommandBuffers);
  LOAD_DPFN(vkResetCommandBuffer);
  LOAD_DPFN(vkBeginCommandBuffer);
  LOAD_DPFN(vkEndCommandBuffer);
  LOAD_DPFN(vkCmdBindPipeline);
  LOAD_DPFN(vkCmdBindDescriptorSets);
  LOAD_DPFN(vkCmdPushConstants);
  LOAD_DPFN(vkCmdDispatch);
  LOAD_DPFN(vkCmdDispatchIndirect);
  LOAD_DPFN(vkCmdPipelineBarrier);
  LOAD_DPFN(vkCmdCopyBuffer);
  LOAD_DPFN(vkCmdFillBuffer);
  LOAD_DPFN(vkCreateFence);
  LOAD_DPFN(vkDestroyFence);
  LOAD_DPFN(vkWaitForFences);
  LOAD_DPFN(vkResetFences);
  LOAD_DPFN(vkQueueSubmit);

  G.vkGetDeviceQueue(G.dev, G.queue_family, 0, &G.queue);

  // Command pool + 2 command buffers (batch + transfer) + 2 fences
  VkCommandPoolCreateInfo cpci;
  memset(&cpci, 0, sizeof(cpci));
  cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpci.queueFamilyIndex = G.queue_family;
  r = G.vkCreateCommandPool(G.dev, &cpci, NULL, &G.cmd_pool);
  if (r != VK_SUCCESS) {
    set_err("vkCreateCommandPool failed: %d", (int)r);
    return 0;
  }

  VkCommandBufferAllocateInfo cbai;
  memset(&cbai, 0, sizeof(cbai));
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = G.cmd_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 2;
  VkCommandBuffer cbs[2] = {NULL, NULL};
  r = G.vkAllocateCommandBuffers(G.dev, &cbai, cbs);
  if (r != VK_SUCCESS) {
    set_err("vkAllocateCommandBuffers failed: %d", (int)r);
    return 0;
  }
  G.batch_cmd = cbs[0];
  G.xfer_cmd = cbs[1];

  VkFenceCreateInfo fci;
  memset(&fci, 0, sizeof(fci));
  fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  if (G.vkCreateFence(G.dev, &fci, NULL, &G.batch_fence) != VK_SUCCESS ||
      G.vkCreateFence(G.dev, &fci, NULL, &G.xfer_fence) != VK_SUCCESS) {
    set_err("vkCreateFence failed");
    return 0;
  }

  // Initial descriptor pool
  G.desc_pools[0] = make_desc_pool();
  if (!G.desc_pools[0]) return 0;
  G.num_desc_pools = 1;
  G.cur_desc_pool = 0;

  // Persistent staging buffer (32 MiB, HOST_VISIBLE | HOST_COHERENT, prefer HOST_CACHED)
  G.staging_len = XV_STAGING_SIZE;
  if (!create_vk_buffer(G.staging_len,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                        &G.staging_buf, &G.staging_mem)) {
    return 0;
  }
  r = G.vkMapMemory(G.dev, G.staging_mem, 0, (VkDeviceSize)G.staging_len, 0, &G.staging_ptr);
  if (r != VK_SUCCESS) {
    set_err("vkMapMemory(staging) failed: %d", (int)r);
    return 0;
  }

  G.failed = 0;
  G.initialized = 1;
  clear_err();
  return 1;
}

// Submit transfer command buffer and wait synchronously.
static int run_xfer_begin(void) {
  G.vkResetCommandBuffer(G.xfer_cmd, 0);
  VkCommandBufferBeginInfo bi;
  memset(&bi, 0, sizeof(bi));
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VkResult r = G.vkBeginCommandBuffer(G.xfer_cmd, &bi);
  if (r != VK_SUCCESS) {
    set_err("vkBeginCommandBuffer(xfer) failed: %d", (int)r);
    return 0;
  }
  return 1;
}

static int run_xfer_end(void) {
  VkResult r = G.vkEndCommandBuffer(G.xfer_cmd);
  if (r != VK_SUCCESS) {
    set_err("vkEndCommandBuffer(xfer) failed: %d", (int)r);
    return 0;
  }
  VkSubmitInfo si;
  memset(&si, 0, sizeof(si));
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &G.xfer_cmd;

  G.vkResetFences(G.dev, 1, &G.xfer_fence);
  r = G.vkQueueSubmit(G.queue, 1, &si, G.xfer_fence);
  if (r != VK_SUCCESS) {
    set_err("vkQueueSubmit(xfer) failed: %d", (int)r);
    return 0;
  }
  r = G.vkWaitForFences(G.dev, 1, &G.xfer_fence, VK_TRUE, ~0ULL);
  if (r != VK_SUCCESS) {
    set_err("vkWaitForFences(xfer) failed: %d", (int)r);
    return 0;
  }
  return 1;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

const char *xv_device(void) {
  if (!xv_init()) return "";
  return G.device_name;
}

const char *xv_last_error(void) {
  return G.err;
}

int64_t xv_max_buffer(void) {
  if (!xv_init()) return 0;
  return G.max_buffer;
}

int64_t xv_subgroup_size(void) {
  if (!xv_init()) return 0;
  return G.subgroup_size;
}

int64_t xv_has_fp16(void) {
  if (!xv_init()) return 0;
  return G.has_fp16;
}

int64_t xv_has_int8(void) {
  if (!xv_init()) return 0;
  return G.has_int8;
}

int64_t xv_has_coop_matrix(void) {
  if (!xv_init()) return 0;
  return G.has_coop_matrix;
}

int64_t xv_has_int_dot(void) {
  if (!xv_init()) return 0;
  return G.has_int_dot;
}

int64_t xv_live(void) {
  return G.live_buffers;
}

int64_t xv_peak_footprint(void) {
#if defined(_WIN32)
  // Resolve K32GetProcessMemoryInfo dynamically to avoid requiring -lpsapi.
  typedef struct {
    DWORD cb;
    DWORD PageFaultCount;
    SIZE_T PeakWorkingSetSize;
    SIZE_T WorkingSetSize;
    SIZE_T QuotaPeakPagedPoolUsage;
    SIZE_T QuotaPagedPoolUsage;
    SIZE_T QuotaPeakNonPagedPoolUsage;
    SIZE_T QuotaNonPagedPoolUsage;
    SIZE_T PagefileUsage;
    SIZE_T PeakPagefileUsage;
  } XV_PMC;
  typedef BOOL (WINAPI *PFN_GPMI)(HANDLE, XV_PMC *, DWORD);
  HMODULE k32 = GetModuleHandleA("kernel32.dll");
  if (k32) {
    PFN_GPMI fn = (PFN_GPMI)(void *)GetProcAddress(k32, "K32GetProcessMemoryInfo");
    if (fn) {
      XV_PMC pmc;
      memset(&pmc, 0, sizeof(pmc));
      pmc.cb = sizeof(pmc);
      if (fn(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        int64_t ws = (int64_t)pmc.PeakWorkingSetSize;
        return ws > G.peak_gpu_bytes ? ws : G.peak_gpu_bytes;
      }
    }
  }
  return G.peak_gpu_bytes;
#else
  struct rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) == 0) {
#if defined(__APPLE__)
    int64_t rss = (int64_t)ru.ru_maxrss;
#else
    int64_t rss = (int64_t)ru.ru_maxrss * 1024LL;
#endif
    return rss > G.peak_gpu_bytes ? rss : G.peak_gpu_bytes;
  }
  return G.peak_gpu_bytes;
#endif
}

static int64_t load_pipeline_impl(const unsigned char *spv, int64_t n, int64_t num_bufs, int64_t push_bytes, int req_w32) {
  if (!xv_init()) return 0;
  if (!spv || n <= 0 || (n & 3) != 0) {
    set_err("invalid SPIR-V bytecode length: %lld", (long long)n);
    return 0;
  }
  if (num_bufs < 0 || num_bufs > XV_MAX_BINDINGS) {
    set_err("num_bufs %lld out of range [0..%d]", (long long)num_bufs, XV_MAX_BINDINGS);
    return 0;
  }
  if (push_bytes < 0) push_bytes = 0;
  push_bytes = (push_bytes + 3) & ~3LL;
  if (push_bytes > G.max_push_bytes) {
    set_err("push_bytes %lld exceeds device maxPushConstantsSize %lld",
            (long long)push_bytes, (long long)G.max_push_bytes);
    return 0;
  }

  // Copy SPIR-V into aligned uint32_t buffer for safety.
  uint32_t *code = (uint32_t *)malloc((size_t)n);
  if (!code) {
    set_err("out of memory copying SPIR-V");
    return 0;
  }
  memcpy(code, spv, (size_t)n);

  VkShaderModuleCreateInfo smci;
  memset(&smci, 0, sizeof(smci));
  smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smci.codeSize = (size_t)n;
  smci.pCode = code;

  VkShaderModule sm = VK_NULL_HANDLE;
  VkResult r = G.vkCreateShaderModule(G.dev, &smci, NULL, &sm);
  free(code);
  if (r != VK_SUCCESS) {
    set_err("vkCreateShaderModule failed: %d", (int)r);
    return 0;
  }

  VkDescriptorSetLayoutBinding bindings[XV_MAX_BINDINGS];
  memset(bindings, 0, sizeof(bindings));
  for (int64_t i = 0; i < num_bufs; i++) {
    bindings[i].binding = (uint32_t)i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }

  VkDescriptorSetLayoutCreateInfo dslci;
  memset(&dslci, 0, sizeof(dslci));
  dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dslci.bindingCount = (uint32_t)num_bufs;
  dslci.pBindings = num_bufs > 0 ? bindings : NULL;

  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  r = G.vkCreateDescriptorSetLayout(G.dev, &dslci, NULL, &dsl);
  if (r != VK_SUCCESS) {
    G.vkDestroyShaderModule(G.dev, sm, NULL);
    set_err("vkCreateDescriptorSetLayout failed: %d", (int)r);
    return 0;
  }

  VkPushConstantRange pcr;
  pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pcr.offset = 0;
  pcr.size = (uint32_t)push_bytes;

  VkPipelineLayoutCreateInfo plci;
  memset(&plci, 0, sizeof(plci));
  plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &dsl;
  if (push_bytes > 0) {
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
  }

  VkPipelineLayout layout = VK_NULL_HANDLE;
  r = G.vkCreatePipelineLayout(G.dev, &plci, NULL, &layout);
  if (r != VK_SUCCESS) {
    G.vkDestroyDescriptorSetLayout(G.dev, dsl, NULL);
    G.vkDestroyShaderModule(G.dev, sm, NULL);
    set_err("vkCreatePipelineLayout failed: %d", (int)r);
    return 0;
  }

  VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT req_sg;
  memset(&req_sg, 0, sizeof(req_sg));
  req_sg.sType = 1000225001u; // VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT
  req_sg.requiredSubgroupSize = 32u;

  VkComputePipelineCreateInfo cpci;
  memset(&cpci, 0, sizeof(cpci));
  cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = sm;
  cpci.stage.pName = "main";
  int want_w32 = (G.has_wave32 && (req_w32 || G.use_wave32)) ? 1 : 0;
  if (want_w32) {
    cpci.stage.pNext = &req_sg;
  }
  cpci.layout = layout;
  cpci.basePipelineIndex = -1;

  VkPipeline pipe = VK_NULL_HANDLE;
  r = G.vkCreateComputePipelines(G.dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
  if (r != VK_SUCCESS && want_w32) {
    // Fallback to default subgroup size (e.g. cooperative matrix pipelines requiring native subgroup size).
    cpci.stage.pNext = NULL;
    r = G.vkCreateComputePipelines(G.dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
  }
  G.vkDestroyShaderModule(G.dev, sm, NULL);
  if (r != VK_SUCCESS) {
    G.vkDestroyPipelineLayout(G.dev, layout, NULL);
    G.vkDestroyDescriptorSetLayout(G.dev, dsl, NULL);
    set_err("vkCreateComputePipelines failed: %d", (int)r);
    return 0;
  }

  int64_t h = alloc_slot();
  if (h == 0) {
    G.vkDestroyPipeline(G.dev, pipe, NULL);
    G.vkDestroyPipelineLayout(G.dev, layout, NULL);
    G.vkDestroyDescriptorSetLayout(G.dev, dsl, NULL);
    return 0;
  }
  XvSlot *s = &G.slots[h];
  s->kind = XV_KIND_PIPELINE;
  s->pipe = pipe;
  s->layout = layout;
  s->dsl = dsl;
  s->num_bufs = num_bufs;
  s->push_bytes = push_bytes;
  clear_err();
  return h;
}

int64_t xv_load_pipeline(const unsigned char *spv, int64_t n, int64_t num_bufs, int64_t push_bytes) {
  return load_pipeline_impl(spv, n, num_bufs, push_bytes, 0);
}

int64_t xv_load_pipeline_w32(const unsigned char *spv, int64_t n, int64_t num_bufs, int64_t push_bytes) {
  return load_pipeline_impl(spv, n, num_bufs, push_bytes, 1);
}

static int create_vk_buffer_slab(int64_t byte_size, VkFlags usage,
                                 VkBuffer *out_buf, VkDeviceMemory *out_mem, int *out_slab) {
  *out_slab = -1;
  VkBufferCreateInfo bci;
  memset(&bci, 0, sizeof(bci));
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = (VkDeviceSize)byte_size;
  bci.usage = usage;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VkResult r = G.vkCreateBuffer(G.dev, &bci, NULL, out_buf);
  if (r != VK_SUCCESS) {
    set_err("vkCreateBuffer(%lld) failed: %d", (long long)byte_size, (int)r);
    return 0;
  }
  VkMemoryRequirements req;
  G.vkGetBufferMemoryRequirements(G.dev, *out_buf, &req);

  uint32_t mem_idx = 0;
  if (!find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &mem_idx)) {
    G.vkDestroyBuffer(G.dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE;
    return 0;
  }

  int64_t align = (int64_t)req.alignment;
  if (align < 256) align = 256;
  int64_t need = (int64_t)req.size;

  // Sub-allocate buffers <= XV_SLAB_MAX_BUF from contiguous 256 MiB DEVICE_LOCAL slabs.
  if (need <= XV_SLAB_MAX_BUF) {
    int free_idx = -1;
    for (int i = 0; i < XV_MAX_SLABS; i++) {
      XvSlab *sl = &G.slabs[i];
      if (!sl->mem) {
        if (free_idx < 0) free_idx = i;
        continue;
      }
      if (sl->mem_type != mem_idx) continue;
      int64_t off = (sl->used + align - 1) & ~(align - 1);
      if (off + need <= sl->size) {
        r = G.vkBindBufferMemory(G.dev, *out_buf, sl->mem, (VkDeviceSize)off);
        if (r != VK_SUCCESS) {
          G.vkDestroyBuffer(G.dev, *out_buf, NULL);
          *out_buf = VK_NULL_HANDLE;
          set_err("vkBindBufferMemory(slab) failed: %d", (int)r);
          return 0;
        }
        sl->used = off + need;
        sl->refs++;
        *out_mem = sl->mem;
        *out_slab = i;
        return 1;
      }
    }
    if (free_idx >= 0) {
      int64_t slab_sz = XV_SLAB_SIZE;
      if (G.max_buffer > 0 && slab_sz > G.max_buffer) slab_sz = G.max_buffer;
      if (G.vram_budget > 0) {
        int64_t rem = G.vram_budget - G.cur_vram_bytes;
        if (rem < slab_sz) slab_sz = rem;
      }
      if (slab_sz >= need) {
        VkMemoryAllocateInfo mai;
        memset(&mai, 0, sizeof(mai));
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = (VkDeviceSize)slab_sz;
        mai.memoryTypeIndex = mem_idx;
        VkDeviceMemory sm = VK_NULL_HANDLE;
        if (G.vkAllocateMemory(G.dev, &mai, NULL, &sm) == VK_SUCCESS) {
          r = G.vkBindBufferMemory(G.dev, *out_buf, sm, 0);
          if (r == VK_SUCCESS) {
            XvSlab *sl = &G.slabs[free_idx];
            sl->mem = sm;
            sl->mem_type = mem_idx;
            sl->size = slab_sz;
            sl->used = need;
            sl->refs = 1;
            *out_mem = sm;
            *out_slab = free_idx;
            return 1;
          }
          G.vkFreeMemory(G.dev, sm, NULL);
        }
      }
    }
  }

  // Dedicated allocation for large buffers (> 128 MiB) or when slabs are full.
  VkMemoryAllocateInfo mai;
  memset(&mai, 0, sizeof(mai));
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = mem_idx;

  r = G.vkAllocateMemory(G.dev, &mai, NULL, out_mem);
  if (r != VK_SUCCESS) {
    G.vkDestroyBuffer(G.dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE;
    set_err("vkAllocateMemory(%lld) failed: %d", (long long)req.size, (int)r);
    return 0;
  }
  r = G.vkBindBufferMemory(G.dev, *out_buf, *out_mem, 0);
  if (r != VK_SUCCESS) {
    G.vkFreeMemory(G.dev, *out_mem, NULL);
    G.vkDestroyBuffer(G.dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE;
    *out_mem = VK_NULL_HANDLE;
    set_err("vkBindBufferMemory failed: %d", (int)r);
    return 0;
  }
  return 1;
}

static int64_t alloc_gpu_buf(int64_t n, int zero_it, int dedicated, int force_host) {
  if (!xv_init()) return 0;
  if (n < 0) {
    set_err("negative buffer size %lld", (long long)n);
    return 0;
  }
  int64_t alloc_len = n < 4 ? 4 : ((n + 3) & ~3LL);
  if (alloc_len > G.max_buffer) {
    set_err("buffer size %lld exceeds max_buffer %lld", (long long)alloc_len, (long long)G.max_buffer);
    return 0;
  }

  VkFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                  VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  void *mapped = NULL;
  int slab_idx = -1;

  // Prefer DEVICE_LOCAL up to vram_budget (if configured), then gracefully spill to
  // pinned HOST_VISIBLE | HOST_COHERENT system RAM (for 16 GB VRAM + 32 GB RAM PCs!).
  int got_dev_local = 0;
  int allow_vram = !force_host && (G.vram_budget <= 0 || (G.cur_vram_bytes + alloc_len <= G.vram_budget));
  if (allow_vram) {
    if (dedicated) {
      got_dev_local = create_vk_buffer(alloc_len, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &buf, &mem);
    } else {
      got_dev_local = create_vk_buffer_slab(alloc_len, usage, &buf, &mem, &slab_idx);
    }
  }
  if (!got_dev_local) {
    // Fallback to pinned HOST_VISIBLE | HOST_COHERENT (prefer HOST_CACHED when coherent).
    if (!create_vk_buffer(alloc_len, usage,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                          0, &buf, &mem)) {
      if (!create_vk_buffer(alloc_len, usage,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            0, &buf, &mem)) {
        return 0;
      }
    }
    if (G.vkMapMemory(G.dev, mem, 0, (VkDeviceSize)alloc_len, 0, &mapped) != VK_SUCCESS) {
      G.vkDestroyBuffer(G.dev, buf, NULL);
      G.vkFreeMemory(G.dev, mem, NULL);
      set_err("vkMapMemory(host) failed");
      return 0;
    }
  }

  int64_t h = alloc_slot();
  if (h == 0) {
    if (mapped) G.vkUnmapMemory(G.dev, mem);
    G.vkDestroyBuffer(G.dev, buf, NULL);
    if (slab_idx >= 0) {
      G.slabs[slab_idx].refs--;
      if (G.slabs[slab_idx].refs <= 0) {
        G.vkFreeMemory(G.dev, G.slabs[slab_idx].mem, NULL);
        memset(&G.slabs[slab_idx], 0, sizeof(XvSlab));
      }
    } else {
      G.vkFreeMemory(G.dev, mem, NULL);
    }
    return 0;
  }
  XvSlot *s = &G.slots[h];
  s->kind = XV_KIND_BUFFER;
  s->buf = buf;
  s->mem = mem;
  s->slab_idx = slab_idx;
  s->len = n;
  s->alloc_len = alloc_len;
  s->mapped = mapped;

  G.live_buffers++;
  G.cur_gpu_bytes += alloc_len;
  if (mapped) G.cur_host_bytes += alloc_len;
  else G.cur_vram_bytes += alloc_len;
  if (G.cur_gpu_bytes > G.peak_gpu_bytes) G.peak_gpu_bytes = G.cur_gpu_bytes;

  if (zero_it) {
    if (mapped) {
      memset(mapped, 0, (size_t)alloc_len);
    } else {
      if (!run_xfer_begin()) {
        xv_free(h);
        return 0;
      }
      G.vkCmdFillBuffer(G.xfer_cmd, buf, 0, (VkDeviceSize)alloc_len, 0);
      if (!run_xfer_end()) {
        xv_free(h);
        return 0;
      }
    }
  }
  clear_err();
  return h;
}

void xv_set_vram_budget(int64_t bytes) {
  G.vram_budget_explicit = 1;
  G.vram_budget = bytes > 0 ? bytes : 0;
}

int64_t xv_vram_budget(void) {
  if (!xv_init()) return 0;
  return G.vram_budget;
}

int64_t xv_vram_total(void) {
  if (!xv_init()) return 0;
  return G.vram_total_bytes;
}

int64_t xv_auto_vram_budget(void) {
  if (!xv_init()) return 0;
  return G.auto_vram_budget;
}

int64_t xv_vram_used(void) { return G.cur_vram_bytes; }
int64_t xv_host_used(void) { return G.cur_host_bytes; }

int64_t xv_alloc(int64_t n) {
  return alloc_gpu_buf(n, 1, 0, 0);
}

int64_t xv_alloc_dedicated(int64_t n) {
  return alloc_gpu_buf(n, 1, 1, 0);
}

int64_t xv_alloc_host(int64_t n) {
  return alloc_gpu_buf(n, 1, 1, 1);
}

int64_t xv_buffer(const unsigned char *data, int64_t n) {
  int64_t h = alloc_gpu_buf(n, 0, 0, 0);
  if (h == 0) return 0;
  if (data && n > 0) {
    xv_write_at(h, 0, data, n);
    if (G.err[0] != '\0') {
      xv_free(h);
      return 0;
    }
  }
  return h;
}

int64_t xv_buffer_dedicated(const unsigned char *data, int64_t n) {
  int64_t h = alloc_gpu_buf(n, 0, 1, 0);
  if (h == 0) return 0;
  if (data && n > 0) {
    xv_write_at(h, 0, data, n);
    if (G.err[0] != '\0') {
      xv_free(h);
      return 0;
    }
  }
  return h;
}

static int ensure_cached_file(const char *path) {
  if (!path || path[0] == '\0') {
    set_err("empty file path");
    return 0;
  }
#if defined(_WIN32)
  if (G.cached_file && G.cached_file != INVALID_HANDLE_VALUE &&
      strcmp(G.cached_path, path) == 0) {
    return 1;
  }
  if (G.cached_file && G.cached_file != INVALID_HANDLE_VALUE) {
    CloseHandle(G.cached_file);
    G.cached_file = INVALID_HANDLE_VALUE;
  }
  HANDLE fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  if (fh == INVALID_HANDLE_VALUE) {
    set_err("CreateFileA(%s) failed: %lu", path, (unsigned long)GetLastError());
    return 0;
  }
  G.cached_file = fh;
  snprintf(G.cached_path, sizeof(G.cached_path), "%s", path);
  return 1;
#else
  if (G.cached_file && strcmp(G.cached_path, path) == 0) {
    return 1;
  }
  if (G.cached_file) {
    fclose(G.cached_file);
    G.cached_file = NULL;
  }
  FILE *fp = fopen(path, "rb");
  if (!fp) {
    set_err("fopen(%s) failed", path);
    return 0;
  }
  G.cached_file = fp;
  snprintf(G.cached_path, sizeof(G.cached_path), "%s", path);
  return 1;
#endif
}

static int64_t read_cached_exact(int64_t offset, unsigned char *dst, int64_t n) {
#if defined(_WIN32)
  LARGE_INTEGER li;
  li.QuadPart = offset;
  if (!SetFilePointerEx(G.cached_file, li, NULL, FILE_BEGIN)) {
    set_err("SetFilePointerEx(%lld) failed: %lu", (long long)offset, (unsigned long)GetLastError());
    return -1;
  }
  int64_t total = 0;
  while (total < n) {
    int64_t rem = n - total;
    DWORD want = rem > (1LL << 28) ? (DWORD)(1u << 28) : (DWORD)rem;
    DWORD got = 0;
    if (!ReadFile(G.cached_file, dst + total, want, &got, NULL)) {
      set_err("ReadFile failed: %lu", (unsigned long)GetLastError());
      return -1;
    }
    if (got == 0) break;
    total += (int64_t)got;
  }
  return total;
#else
  if (fseeko(G.cached_file, (off_t)offset, SEEK_SET) != 0) {
    set_err("fseeko(%lld) failed", (long long)offset);
    return -1;
  }
  size_t got = fread(dst, 1, (size_t)n, G.cached_file);
  return (int64_t)got;
#endif
}

#define XV_READ_SCRATCH_KEEP (64LL * 1024LL * 1024LL)

static void maybe_shrink_read_scratch(int64_t next_n) {
  if (G.read_scratch && G.read_scratch_cap > XV_READ_SCRATCH_KEEP && next_n <= XV_READ_SCRATCH_KEEP) {
    free(G.read_scratch);
    G.read_scratch = NULL;
    G.read_scratch_cap = 0;
  }
}

xv_bytes xv_file_read(const char *path, int64_t file_offset, int64_t n) {
  xv_bytes empty = {NULL, 0};
  if (n <= 0 || file_offset < 0) return empty;
  if (!ensure_cached_file(path)) return empty;
  maybe_shrink_read_scratch(n);
  if (n > G.read_scratch_cap) {
    unsigned char *nb = (unsigned char *)realloc(G.read_scratch, (size_t)n);
    if (!nb) {
      set_err("out of host memory reading %lld bytes from %s", (long long)n, path);
      return empty;
    }
    G.read_scratch = nb;
    G.read_scratch_cap = n;
  }
  int64_t got = read_cached_exact(file_offset, G.read_scratch, n);
  if (got < 0) return empty;
  clear_err();
  xv_bytes r = {G.read_scratch, got};
  return r;
}

static int64_t xv_buffer_from_file_impl(const char *path, int64_t file_offset, int64_t n, int force_host) {
  if (!xv_init()) return 0;
  if (n <= 0 || file_offset < 0) {
    set_err("xv_buffer_from_file: invalid range offset=%lld n=%lld",
            (long long)file_offset, (long long)n);
    return 0;
  }
  if (!ensure_cached_file(path)) return 0;

  int64_t h = alloc_gpu_buf(n, 0, force_host ? 1 : 0, force_host);
  if (h == 0) return 0;
  XvSlot *s = get_slot(h);
  if (!s) return 0;

  if (s->mapped) {
    int64_t got = read_cached_exact(file_offset, (unsigned char *)s->mapped, n);
    if (got != n) {
      set_err("short read from %s at %lld: got %lld of %lld",
              path, (long long)file_offset, (long long)got, (long long)n);
      xv_free(h);
      return 0;
    }
    clear_err();
    return h;
  }

  int64_t done = 0;
  while (done < n) {
    int64_t chunk = n - done;
    if (chunk > G.staging_len) chunk = G.staging_len;
    int64_t got = read_cached_exact(file_offset + done, (unsigned char *)G.staging_ptr, chunk);
    if (got != chunk) {
      set_err("short read from %s at %lld: got %lld of %lld",
              path, (long long)(file_offset + done), (long long)got, (long long)chunk);
      xv_free(h);
      return 0;
    }
    if (!run_xfer_begin()) {
      xv_free(h);
      return 0;
    }
    VkBufferCopy region;
    region.srcOffset = 0;
    region.dstOffset = (VkDeviceSize)done;
    region.size = (VkDeviceSize)chunk;
    G.vkCmdCopyBuffer(G.xfer_cmd, G.staging_buf, s->buf, 1, &region);
    if (!run_xfer_end()) {
      xv_free(h);
      return 0;
    }
    done += chunk;
  }
  clear_err();
  return h;
}

int64_t xv_buffer_from_file(const char *path, int64_t file_offset, int64_t n) {
  return xv_buffer_from_file_impl(path, file_offset, n, 0);
}

int64_t xv_buffer_from_file_host(const char *path, int64_t file_offset, int64_t n) {
  return xv_buffer_from_file_impl(path, file_offset, n, 1);
}

static inline uint16_t xv_f32_to_f16_u16(float v) {
  uint32_t bits;
  memcpy(&bits, &v, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  uint32_t exp = (bits >> 23) & 0xFFu;
  uint32_t mant = bits & 0x7FFFFFu;
  if (exp == 255u) {
    return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  int32_t e = (int32_t)exp - 127 + 15;
  if (e <= 0) return (uint16_t)sign;
  if (e >= 31) return (uint16_t)(sign | 0x7C00u);
  return (uint16_t)(sign | ((uint32_t)e << 10) | ((mant + 0x1000u) >> 13));
}

static void xv_quantize_bf16_rows_to_q4_0(const uint16_t *bf16, unsigned char *dst,
                                          int64_t rows, int64_t cols) {
  int64_t nb = cols / 32;
  for (int64_t r = 0; r < rows; r++) {
    const uint16_t *row_in = bf16 + r * cols;
    unsigned char *row_out = dst + r * nb * 18;
    for (int64_t b = 0; b < nb; b++) {
      const uint16_t *blk = row_in + b * 32;
      unsigned char *bo = row_out + b * 18;
      float vals[32];
      float amax = 0.0f;
      for (int j = 0; j < 32; j++) {
        uint32_t u = ((uint32_t)blk[j]) << 16;
        float f;
        memcpy(&f, &u, sizeof(f));
        vals[j] = f;
        float af = f < 0.0f ? -f : f;
        if (af > amax) amax = af;
      }
      float d = amax / 7.0f;
      float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
      uint16_t h16 = xv_f32_to_f16_u16(d);
      bo[0] = (unsigned char)(h16 & 0xFFu);
      bo[1] = (unsigned char)((h16 >> 8) & 0xFFu);
      for (int j = 0; j < 16; j++) {
        float x0 = vals[j] * inv_d + 8.5f;
        int q0 = (int)x0;
        if ((float)q0 > x0) q0--;
        if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
        float x1 = vals[j + 16] * inv_d + 8.5f;
        int q1 = (int)x1;
        if ((float)q1 > x1) q1--;
        if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
        bo[2 + j] = (unsigned char)(q0 | (q1 << 4));
      }
    }
  }
}

int64_t xv_buffer_q4_0_from_bf16(const unsigned char *bf16_data, int64_t bf16_len, int64_t rows, int64_t cols) {
  if (!xv_init() || !bf16_data || rows <= 0 || cols <= 0 || (cols % 32) != 0 || bf16_len < rows * cols * 2) {
    set_err("xv_buffer_q4_0_from_bf16: invalid args (%lldx%lld, len=%lld)", (long long)rows, (long long)cols, (long long)bf16_len);
    return 0;
  }
  int64_t nb = cols / 32;
  int64_t out_len = rows * nb * 18;
  unsigned char *out = (unsigned char *)malloc((size_t)out_len);
  if (!out) {
    set_err("xv_buffer_q4_0_from_bf16: malloc(%lld) failed", (long long)out_len);
    return 0;
  }
  xv_quantize_bf16_rows_to_q4_0((const uint16_t *)bf16_data, out, rows, cols);
  int64_t h = xv_buffer(out, out_len);
  free(out);
  return h;
}

int64_t xv_buffer_q4_0_from_bf16_file(const char *path, int64_t file_offset, int64_t rows, int64_t cols) {
  if (!xv_init() || !path || file_offset < 0 || rows <= 0 || cols <= 0 || (cols % 32) != 0) {
    set_err("xv_buffer_q4_0_from_bf16_file: invalid args (%lldx%lld)", (long long)rows, (long long)cols);
    return 0;
  }
  int64_t nb = cols / 32;
  int64_t out_len = rows * nb * 18;
  unsigned char *out = (unsigned char *)malloc((size_t)out_len);
  if (!out) {
    set_err("xv_buffer_q4_0_from_bf16_file: malloc(%lld) failed", (long long)out_len);
    return 0;
  }
  int64_t chunk_rows = 256;
  if (chunk_rows > rows) chunk_rows = rows;
  int64_t chunk_bytes = chunk_rows * cols * 2;
  uint16_t *rbuf = (uint16_t *)malloc((size_t)chunk_bytes);
  if (!rbuf) {
    free(out);
    set_err("xv_buffer_q4_0_from_bf16_file: malloc(rbuf) failed");
    return 0;
  }
  int ok = 1;
#if defined(_WIN32)
  HANDLE fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
  if (fh == INVALID_HANDLE_VALUE) {
    set_err("xv_buffer_q4_0_from_bf16_file: cannot open %s", path);
    ok = 0;
  } else {
    LARGE_INTEGER li;
    li.QuadPart = file_offset;
    if (!SetFilePointerEx(fh, li, NULL, FILE_BEGIN)) {
      set_err("xv_buffer_q4_0_from_bf16_file: seek failed");
      ok = 0;
    }
    int64_t rdone = 0;
    while (ok && rdone < rows) {
      int64_t rc = rows - rdone;
      if (rc > chunk_rows) rc = chunk_rows;
      int64_t want = rc * cols * 2;
      int64_t got = 0;
      while (got < want) {
        DWORD nread = 0;
        DWORD req = (want - got) > (1LL << 30) ? (DWORD)(1u << 30) : (DWORD)(want - got);
        if (!ReadFile(fh, ((unsigned char *)rbuf) + got, req, &nread, NULL) || nread == 0) {
          set_err("xv_buffer_q4_0_from_bf16_file: read failed at row %lld", (long long)rdone);
          ok = 0;
          break;
        }
        got += (int64_t)nread;
      }
      if (ok) {
        xv_quantize_bf16_rows_to_q4_0(rbuf, out + rdone * nb * 18, rc, cols);
        rdone += rc;
      }
    }
    CloseHandle(fh);
  }
#else
  FILE *fp = fopen(path, "rb");
  if (!fp) {
    set_err("xv_buffer_q4_0_from_bf16_file: cannot open %s", path);
    ok = 0;
  } else {
    if (fseeko(fp, (off_t)file_offset, SEEK_SET) != 0) {
      set_err("xv_buffer_q4_0_from_bf16_file: seek failed");
      ok = 0;
    }
    int64_t rdone = 0;
    while (ok && rdone < rows) {
      int64_t rc = rows - rdone;
      if (rc > chunk_rows) rc = chunk_rows;
      size_t want = (size_t)(rc * cols * 2);
      if (fread(rbuf, 1, want, fp) != want) {
        set_err("xv_buffer_q4_0_from_bf16_file: read failed at row %lld", (long long)rdone);
        ok = 0;
        break;
      }
      xv_quantize_bf16_rows_to_q4_0(rbuf, out + rdone * nb * 18, rc, cols);
      rdone += rc;
    }
    fclose(fp);
  }
#endif
  free(rbuf);
  if (!ok) {
    free(out);
    return 0;
  }
  int64_t h = xv_buffer(out, out_len);
  free(out);
  return h;
}

// ===== Portable 64-bit random-offset batch file reader + 262K-slot Engram RAM cache =====
#define XV_EG_CACHE_BITS 18
#define XV_EG_CACHE_SLOTS (1u << XV_EG_CACHE_BITS)
#define XV_EG_CACHE_MASK (XV_EG_CACHE_SLOTS - 1u)
#define XV_EG_ROW_MAX 264u
typedef struct {
  uint64_t tag;
  unsigned char data[XV_EG_ROW_MAX];
} XvEgCacheSlot;
static XvEgCacheSlot *xv_eg_cache = NULL;

#define XV_FR_MAX_FILES 8
static char xv_fr_paths[XV_FR_MAX_FILES][1024];
#if defined(_WIN32)
static HANDLE xv_fr_handles[XV_FR_MAX_FILES];
#else
static int xv_fr_fds[XV_FR_MAX_FILES];
#endif
static int xv_fr_nfiles = 0;

typedef struct {
  int64_t dst_buf;
  int64_t dst_off;
  int file_idx;
  int64_t file_off;
  int64_t n;
} XvFrJob;
static XvFrJob *xv_fr_jobs = NULL;
static int64_t xv_fr_njobs = 0;
static int64_t xv_fr_cap = 0;

static inline uint32_t xv_eg_slot(uint64_t tag) {
  uint64_t h = tag * 0x9e3779b97f4a7c15ULL;
  return (uint32_t)((h >> (64 - XV_EG_CACHE_BITS)) & XV_EG_CACHE_MASK);
}

static int xv_fr_open(const char *path) {
  for (int i = 0; i < xv_fr_nfiles; i++) {
    if (strcmp(xv_fr_paths[i], path) == 0) return i;
  }
  if (xv_fr_nfiles >= XV_FR_MAX_FILES) {
    xv_fread_close_all();
  }
  int idx = xv_fr_nfiles;
#if defined(_WIN32)
  HANDLE fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL);
  if (fh == INVALID_HANDLE_VALUE) {
    set_err("xv_fread: CreateFileA(%s) failed: %lu", path, (unsigned long)GetLastError());
    return -1;
  }
  xv_fr_handles[idx] = fh;
#else
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    set_err("xv_fread: open(%s) failed", path);
    return -1;
  }
  xv_fr_fds[idx] = fd;
#endif
  snprintf(xv_fr_paths[idx], sizeof(xv_fr_paths[idx]), "%s", path);
  xv_fr_nfiles++;
  return idx;
}

static int xv_fr_pread_exact(int file_idx, unsigned char *dst, int64_t off, int64_t n) {
#if defined(_WIN32)
  HANDLE fh = xv_fr_handles[file_idx];
  int64_t done = 0;
  while (done < n) {
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    uint64_t pos = (uint64_t)(off + done);
    ov.Offset = (DWORD)(pos & 0xFFFFFFFFULL);
    ov.OffsetHigh = (DWORD)(pos >> 32);
    DWORD want = (n - done) > 0x40000000LL ? 0x40000000u : (DWORD)(n - done);
    DWORD got = 0;
    if (!ReadFile(fh, dst + done, want, &got, &ov) || got == 0) return -1;
    done += (int64_t)got;
  }
  return 0;
#else
  int fd = xv_fr_fds[file_idx];
  int64_t done = 0;
  while (done < n) {
    ssize_t got = pread(fd, dst + done, (size_t)(n - done), (off_t)(off + done));
    if (got <= 0) return -1;
    done += (int64_t)got;
  }
  return 0;
#endif
}

void xv_fread_add(int64_t dst_buf, int64_t dst_off, const char *path, int64_t file_off, int64_t n) {
  if (!xv_init() || !path || n <= 0 || file_off < 0) return;
  int fidx = xv_fr_open(path);
  if (fidx < 0) return;
  int is_eg = (n == 72 || n == 136 || n == 264);
  if (is_eg) {
    if (!xv_eg_cache) {
      xv_eg_cache = (XvEgCacheSlot *)calloc(XV_EG_CACHE_SLOTS, sizeof(XvEgCacheSlot));
    }
    if (xv_eg_cache) {
      uint64_t tag = (((uint64_t)(uint32_t)fidx + 1ULL) << 44) | ((uint64_t)file_off & ((1ULL << 44) - 1ULL));
      uint32_t sl = xv_eg_slot(tag);
      if (xv_eg_cache[sl].tag == tag) {
        xv_write_at(dst_buf, dst_off, xv_eg_cache[sl].data, n);
        return;
      }
    }
  }
  if (xv_fr_njobs >= xv_fr_cap) {
    int64_t ncap = xv_fr_cap ? xv_fr_cap * 2 : 1024;
    XvFrJob *nj = (XvFrJob *)realloc(xv_fr_jobs, (size_t)ncap * sizeof(XvFrJob));
    if (!nj) return;
    xv_fr_jobs = nj;
    xv_fr_cap = ncap;
  }
  xv_fr_jobs[xv_fr_njobs].dst_buf = dst_buf;
  xv_fr_jobs[xv_fr_njobs].dst_off = dst_off;
  xv_fr_jobs[xv_fr_njobs].file_idx = fidx;
  xv_fr_jobs[xv_fr_njobs].file_off = file_off;
  xv_fr_jobs[xv_fr_njobs].n = n;
  xv_fr_njobs++;
}

int64_t xv_fread_run(void) {
  int64_t nj = xv_fr_njobs;
  xv_fr_njobs = 0;
  if (nj <= 0) return 0;
  for (int64_t i = 0; i < nj; i++) {
    XvFrJob *j = &xv_fr_jobs[i];
    int64_t base_off = 0;
    XvSlot *s = resolve_buf(j->dst_buf, &base_off);
    if (!s) return -1;
    unsigned char tmp[XV_EG_ROW_MAX];
    unsigned char *dst_ptr = NULL;
    if (s->mapped) {
      int64_t d_off = base_off + j->dst_off;
      if (d_off < 0 || d_off + j->n > s->alloc_len) {
        set_err("xv_fread_run: mapped write [%lld..%lld) out of bounds (%lld)",
                (long long)d_off, (long long)(d_off + j->n), (long long)s->alloc_len);
        return -1;
      }
      dst_ptr = (unsigned char *)s->mapped + d_off;
      if (xv_fr_pread_exact(j->file_idx, dst_ptr, j->file_off, j->n) != 0) return -1;
    } else if (j->n <= (int64_t)XV_EG_ROW_MAX) {
      if (xv_fr_pread_exact(j->file_idx, tmp, j->file_off, j->n) != 0) return -1;
      xv_write_at(j->dst_buf, j->dst_off, tmp, j->n);
      dst_ptr = tmp;
    } else {
      unsigned char *hb = (unsigned char *)malloc((size_t)j->n);
      if (!hb) return -1;
      int rc = xv_fr_pread_exact(j->file_idx, hb, j->file_off, j->n);
      if (rc == 0) xv_write_at(j->dst_buf, j->dst_off, hb, j->n);
      free(hb);
      if (rc != 0) return -1;
    }
    if (dst_ptr && xv_eg_cache && (j->n == 72 || j->n == 136 || j->n == 264)) {
      uint64_t tag = (((uint64_t)(uint32_t)j->file_idx + 1ULL) << 44) | ((uint64_t)j->file_off & ((1ULL << 44) - 1ULL));
      uint32_t sl = xv_eg_slot(tag);
      xv_eg_cache[sl].tag = tag;
      memcpy(xv_eg_cache[sl].data, dst_ptr, (size_t)j->n);
    }
  }
  return 0;
}

void xv_fread_close_all(void) {
  for (int i = 0; i < xv_fr_nfiles; i++) {
#if defined(_WIN32)
    if (xv_fr_handles[i] && xv_fr_handles[i] != INVALID_HANDLE_VALUE) CloseHandle(xv_fr_handles[i]);
    xv_fr_handles[i] = INVALID_HANDLE_VALUE;
#else
    if (xv_fr_fds[i] >= 0) close(xv_fr_fds[i]);
    xv_fr_fds[i] = -1;
#endif
    xv_fr_paths[i][0] = '\0';
  }
  xv_fr_nfiles = 0;
  xv_fr_njobs = 0;
  if (xv_eg_cache) memset(xv_eg_cache, 0, XV_EG_CACHE_SLOTS * sizeof(XvEgCacheSlot));
}

static void desc_cache_invalidate_buf(int64_t handle) {
  if (!G.desc_cache || G.cache_used <= 0) return;
  for (int i = 0; i < XV_DESC_CACHE_SIZE; i++) {
    XvDescCacheEntry *e = &G.desc_cache[i];
    if (!e->used) continue;
    for (int64_t b = 0; b < e->buf_count; b++) {
      if (e->handles[b] == handle) {
        e->used = 0;
        G.cache_used--;
        G.cache_dead++;
        break;
      }
    }
  }
  if (G.cache_dead >= 512) G.cache_needs_reset = 1;
}

static void desc_cache_invalidate_dsl(VkDescriptorSetLayout dsl) {
  if (!G.desc_cache || G.cache_used <= 0 || !dsl) return;
  for (int i = 0; i < XV_DESC_CACHE_SIZE; i++) {
    XvDescCacheEntry *e = &G.desc_cache[i];
    if (e->used && e->dsl == dsl) {
      e->used = 0;
      G.cache_used--;
      G.cache_dead++;
    }
  }
  if (G.cache_dead >= 512) G.cache_needs_reset = 1;
}

void xv_free(int64_t handle) {
  XvSlot *s = get_slot(handle);
  if (!s) return;
  if (s->kind == XV_KIND_BUFFER) {
    desc_cache_invalidate_buf(handle);
    if (s->mapped) G.vkUnmapMemory(G.dev, s->mem);
    if (s->buf) G.vkDestroyBuffer(G.dev, s->buf, NULL);
    if (s->slab_idx >= 0 && s->slab_idx < XV_MAX_SLABS) {
      XvSlab *sl = &G.slabs[s->slab_idx];
      sl->refs--;
      if (sl->refs <= 0 && sl->mem) {
        G.vkFreeMemory(G.dev, sl->mem, NULL);
        memset(sl, 0, sizeof(XvSlab));
      }
    } else if (s->mem) {
      G.vkFreeMemory(G.dev, s->mem, NULL);
    }
    G.live_buffers--;
    G.cur_gpu_bytes -= s->alloc_len;
    if (s->mapped) G.cur_host_bytes -= s->alloc_len;
    else G.cur_vram_bytes -= s->alloc_len;
  } else if (s->kind == XV_KIND_PIPELINE) {
    desc_cache_invalidate_dsl(s->dsl);
    if (s->pipe) G.vkDestroyPipeline(G.dev, s->pipe, NULL);
    if (s->layout) G.vkDestroyPipelineLayout(G.dev, s->layout, NULL);
    if (s->dsl) G.vkDestroyDescriptorSetLayout(G.dev, s->dsl, NULL);
  }
  memset(s, 0, sizeof(XvSlot));
}

int64_t xv_len(int64_t handle) {
  int64_t off = 0;
  XvSlot *s = resolve_buf(handle, &off);
  if (!s) return 0;
  return s->len > off ? s->len - off : 0;
}

void xv_write_at(int64_t buffer, int64_t offset, const unsigned char *data, int64_t n) {
  if (!xv_init() || !data || n <= 0) return;
  int64_t base_off = 0;
  XvSlot *s = resolve_buf(buffer, &base_off);
  if (!s) {
    set_err("xv_write_at: invalid buffer handle %lld", (long long)buffer);
    return;
  }
  int64_t dst_off = base_off + offset;
  if (dst_off < 0 || dst_off + n > s->alloc_len) {
    set_err("xv_write_at: range [%lld..%lld) out of bounds (%lld)",
            (long long)dst_off, (long long)(dst_off + n), (long long)s->alloc_len);
    return;
  }
  if (s->mapped) {
    memcpy((unsigned char *)s->mapped + dst_off, data, (size_t)n);
    clear_err();
    return;
  }

  int64_t done = 0;
  while (done < n) {
    int64_t chunk = n - done;
    if (chunk > G.staging_len) chunk = G.staging_len;
    memcpy(G.staging_ptr, data + done, (size_t)chunk);
    if (!run_xfer_begin()) return;
    VkBufferCopy region;
    region.srcOffset = 0;
    region.dstOffset = (VkDeviceSize)(dst_off + done);
    region.size = (VkDeviceSize)chunk;
    G.vkCmdCopyBuffer(G.xfer_cmd, G.staging_buf, s->buf, 1, &region);
    if (!run_xfer_end()) return;
    done += chunk;
  }
  clear_err();
}

xv_bytes xv_read_at(int64_t buffer, int64_t offset, int64_t n) {
  xv_bytes empty = {NULL, 0};
  if (!xv_init() || n <= 0) return empty;
  int64_t base_off = 0;
  XvSlot *s = resolve_buf(buffer, &base_off);
  if (!s) {
    set_err("xv_read_at: invalid buffer handle %lld", (long long)buffer);
    return empty;
  }
  int64_t src_off = base_off + offset;
  if (src_off < 0 || src_off + n > s->alloc_len) {
    set_err("xv_read_at: range [%lld..%lld) out of bounds (%lld)",
            (long long)src_off, (long long)(src_off + n), (long long)s->alloc_len);
    return empty;
  }
  if (s->mapped) {
    clear_err();
    xv_bytes r = {(const unsigned char *)s->mapped + src_off, n};
    return r;
  }

  // Fast path: fits directly in persistently mapped staging buffer.
  maybe_shrink_read_scratch(n);
  if (n <= G.staging_len) {
    if (!run_xfer_begin()) return empty;
    VkBufferCopy region;
    region.srcOffset = (VkDeviceSize)src_off;
    region.dstOffset = 0;
    region.size = (VkDeviceSize)n;
    G.vkCmdCopyBuffer(G.xfer_cmd, s->buf, G.staging_buf, 1, &region);
    if (!run_xfer_end()) return empty;
    clear_err();
    xv_bytes r = {G.staging_ptr, n};
    return r;
  }

  // Large readback: chunk through staging into host scratch buffer.
  if (n > G.read_scratch_cap) {
    unsigned char *nb = (unsigned char *)realloc(G.read_scratch, (size_t)n);
    if (!nb) {
      set_err("out of host memory reading %lld bytes", (long long)n);
      return empty;
    }
    G.read_scratch = nb;
    G.read_scratch_cap = n;
  }
  int64_t done = 0;
  while (done < n) {
    int64_t chunk = n - done;
    if (chunk > G.staging_len) chunk = G.staging_len;
    if (!run_xfer_begin()) return empty;
    VkBufferCopy region;
    region.srcOffset = (VkDeviceSize)(src_off + done);
    region.dstOffset = 0;
    region.size = (VkDeviceSize)chunk;
    G.vkCmdCopyBuffer(G.xfer_cmd, s->buf, G.staging_buf, 1, &region);
    if (!run_xfer_end()) return empty;
    memcpy(G.read_scratch + done, G.staging_ptr, (size_t)chunk);
    done += chunk;
  }
  clear_err();
  xv_bytes r = {G.read_scratch, n};
  return r;
}

xv_bytes xv_read(int64_t buffer) {
  int64_t len = xv_len(buffer);
  if (len <= 0) {
    xv_bytes empty = {NULL, 0};
    return empty;
  }
  return xv_read_at(buffer, 0, len);
}

static void emit_pre_transfer_barrier(void) {
  if (!G.in_batch) return;
  if (G.batch_dispatches > 0 || G.batch_dirty_transfer) {
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    VkFlags src_stage = 0;
    if (G.batch_dispatches > 0) {
      src_stage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      mb.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
    }
    if (G.batch_dirty_transfer) {
      src_stage |= VK_PIPELINE_STAGE_TRANSFER_BIT;
      mb.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    G.vkCmdPipelineBarrier(G.batch_cmd,
                           src_stage,
                           VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 1, &mb, 0, NULL, 0, NULL);
  }
}

void xv_copy_at(int64_t dst, int64_t doff, int64_t src, int64_t soff, int64_t n) {
  if (!xv_init() || n <= 0) return;
  int64_t db = 0, sb = 0;
  XvSlot *ds = resolve_buf(dst, &db);
  XvSlot *ss = resolve_buf(src, &sb);
  if (!ds || !ss) {
    set_err("xv_copy_at: invalid buffer handle");
    return;
  }
  int64_t src_off = sb + soff;
  int64_t dst_off = db + doff;
  if (src_off < 0 || dst_off < 0 || src_off + n > ss->alloc_len || dst_off + n > ds->alloc_len) {
    set_err("xv_copy_at: range out of bounds (src [%lld..%lld)/%lld, dst [%lld..%lld)/%lld)",
            (long long)src_off, (long long)(src_off + n), (long long)ss->alloc_len,
            (long long)dst_off, (long long)(dst_off + n), (long long)ds->alloc_len);
    return;
  }
  VkBufferCopy region;
  region.srcOffset = (VkDeviceSize)src_off;
  region.dstOffset = (VkDeviceSize)dst_off;
  region.size = (VkDeviceSize)n;
  if (G.in_batch) {
    emit_pre_transfer_barrier();
    G.vkCmdCopyBuffer(G.batch_cmd, ss->buf, ds->buf, 1, &region);
    G.batch_dirty_transfer = 1;
    clear_err();
    return;
  }
  if (!run_xfer_begin()) return;
  G.vkCmdCopyBuffer(G.xfer_cmd, ss->buf, ds->buf, 1, &region);
  if (!run_xfer_end()) return;
  clear_err();
}

void xv_copy(int64_t dst, int64_t src, int64_t n) {
  xv_copy_at(dst, 0, src, 0, n);
}

void xv_zero(int64_t buffer) {
  if (!xv_init()) return;
  int64_t off = 0;
  XvSlot *s = resolve_buf(buffer, &off);
  if (!s) return;
  int64_t size = s->alloc_len - off;
  if (size <= 0) return;
  if (s->mapped && !G.in_batch) {
    memset((unsigned char *)s->mapped + off, 0, (size_t)size);
    return;
  }
  if (G.in_batch) {
    emit_pre_transfer_barrier();
    G.vkCmdFillBuffer(G.batch_cmd, s->buf, (VkDeviceSize)off, (VkDeviceSize)size, 0);
    G.batch_dirty_transfer = 1;
    return;
  }
  if (!run_xfer_begin()) return;
  G.vkCmdFillBuffer(G.xfer_cmd, s->buf, (VkDeviceSize)off, (VkDeviceSize)size, 0);
  run_xfer_end();
}

int64_t xv_alias(void) {
  if (!xv_init()) return 0;
  int64_t h = alloc_slot();
  if (h == 0) return 0;
  G.slots[h].kind = XV_KIND_ALIAS;
  G.slots[h].target = 0;
  G.slots[h].offset = 0;
  return h;
}

void xv_point(int64_t alias, int64_t buffer) {
  xv_point_at(alias, buffer, 0);
}

void xv_point_at(int64_t alias, int64_t buffer, int64_t offset) {
  XvSlot *a = get_slot(alias);
  if (!a || a->kind != XV_KIND_ALIAS || offset < 0) return;
  a->target = xv_target(buffer);
  a->offset = offset;
}

int64_t xv_target(int64_t handle) {
  XvSlot *s = get_slot(handle);
  if (!s) return 0;
  if (s->kind == XV_KIND_ALIAS) return s->target;
  if (s->kind == XV_KIND_BUFFER) return handle;
  return 0;
}

int64_t xv_begin(void) {
  if (!xv_init()) return -1;
  if (G.in_batch) {
    set_err("xv_begin called while a batch is already open");
    return -1;
  }
  G.batch_t0 = xv_now_us();

  if (G.cache_needs_reset && G.cache_desc_pool) {
    G.vkResetDescriptorPool(G.dev, G.cache_desc_pool, 0);
    if (G.desc_cache) memset(G.desc_cache, 0, sizeof(XvDescCacheEntry) * XV_DESC_CACHE_SIZE);
    G.cache_used = 0;
    G.cache_dead = 0;
    G.cache_needs_reset = 0;
  }

  if (G.scratch_used_in_batch) {
    for (int i = 0; i < G.num_desc_pools; i++) {
      G.vkResetDescriptorPool(G.dev, G.desc_pools[i], 0);
    }
    G.cur_desc_pool = 0;
    G.scratch_used_in_batch = 0;
  }

  G.vkResetCommandBuffer(G.batch_cmd, 0);
  VkCommandBufferBeginInfo bi;
  memset(&bi, 0, sizeof(bi));
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VkResult r = G.vkBeginCommandBuffer(G.batch_cmd, &bi);
  if (r != VK_SUCCESS) {
    set_err("vkBeginCommandBuffer failed: %d", (int)r);
    return -1;
  }
  G.in_batch = 1;
  G.batch_dispatches = 0;
  G.batch_dirty_transfer = 0;
  clear_err();
  return 0;
}

void xv_abort(void) {
  if (!G.in_batch) return;
  G.in_batch = 0;
  G.batch_dispatches = 0;
  G.batch_dirty_transfer = 0;
  if (G.batch_cmd) {
    G.vkResetCommandBuffer(G.batch_cmd, 0);
  }
}

static VkDescriptorSet alloc_desc_set(VkDescriptorSetLayout dsl) {
  G.scratch_used_in_batch = 1;
  VkDescriptorSet ds = VK_NULL_HANDLE;
  for (;;) {
    VkDescriptorSetAllocateInfo ai;
    memset(&ai, 0, sizeof(ai));
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = G.desc_pools[G.cur_desc_pool];
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;

    VkResult r = G.vkAllocateDescriptorSets(G.dev, &ai, &ds);
    if (r == VK_SUCCESS) return ds;
    if (r != VK_ERROR_OUT_OF_POOL_MEMORY && r != VK_ERROR_FRAGMENTED_POOL) {
      set_err("vkAllocateDescriptorSets failed: %d", (int)r);
      return VK_NULL_HANDLE;
    }
    if (G.cur_desc_pool + 1 < G.num_desc_pools) {
      G.cur_desc_pool++;
      continue;
    }
    if (G.num_desc_pools >= XV_MAX_POOLS) {
      set_err("exceeded maximum descriptor pools (%d)", XV_MAX_POOLS);
      return VK_NULL_HANDLE;
    }
    VkDescriptorPool np = make_desc_pool();
    if (!np) return VK_NULL_HANDLE;
    G.desc_pools[G.num_desc_pools] = np;
    G.cur_desc_pool = G.num_desc_pools;
    G.num_desc_pools++;
  }
}

static VkDescriptorSet get_or_alloc_desc_set(XvSlot *p, const int64_t *bufs, int64_t buf_count) {
  VkDescriptorBufferInfo dbis[XV_MAX_BINDINGS];
  int64_t tgt_handles[XV_MAX_BINDINGS];
  for (int64_t i = 0; i < buf_count; i++) {
    int64_t off = 0;
    XvSlot *bs = resolve_buf(bufs[i], &off);
    if (!bs) {
      set_err("xv_dispatch: invalid buffer handle %lld at binding %lld",
              (long long)bufs[i], (long long)i);
      return VK_NULL_HANDLE;
    }
    if (off > 0 && G.min_ssbo_align > 1 && (off % G.min_ssbo_align) != 0) {
      set_err("xv_dispatch: alias offset %lld not aligned to minStorageBufferOffsetAlignment %lld",
              (long long)off, (long long)G.min_ssbo_align);
      return VK_NULL_HANDLE;
    }
    tgt_handles[i] = xv_target(bufs[i]);
    dbis[i].buffer = bs->buf;
    dbis[i].offset = (VkDeviceSize)off;
    dbis[i].range = (VkDeviceSize)(bs->alloc_len - off);
  }

  // Lazy-init persistent cache table and pool.
  if (!G.desc_cache) {
    G.desc_cache = (XvDescCacheEntry *)calloc(XV_DESC_CACHE_SIZE, sizeof(XvDescCacheEntry));
  }
  if (!G.cache_desc_pool && G.desc_cache) {
    G.cache_desc_pool = make_desc_pool();
  }

  // Hash (dsl, buf_count, dbis[0..buf_count-1]).
  uint64_t h = (uint64_t)(uintptr_t)p->dsl * 0x9e3779b97f4a7c15ULL ^ ((uint64_t)buf_count * 0xbf58476d1ce4e5b9ULL);
  for (int64_t i = 0; i < buf_count; i++) {
    h ^= (uint64_t)(uintptr_t)dbis[i].buffer;
    h *= 0x9e3779b97f4a7c15ULL;
    h ^= (uint64_t)dbis[i].offset ^ ((uint64_t)dbis[i].range << 13);
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
  }
  uint32_t start = (uint32_t)(h & (uint64_t)XV_DESC_CACHE_MASK);
  int empty_idx = -1;

  if (G.desc_cache && G.cache_desc_pool) {
    for (int probe = 0; probe < 16; probe++) {
      uint32_t idx = (start + (uint32_t)probe) & (uint32_t)XV_DESC_CACHE_MASK;
      XvDescCacheEntry *e = &G.desc_cache[idx];
      if (!e->used) {
        if (empty_idx < 0) empty_idx = (int)idx;
        continue;
      }
      if (e->dsl == p->dsl && e->buf_count == buf_count &&
          (buf_count == 0 || memcmp(e->dbis, dbis, (size_t)buf_count * sizeof(VkDescriptorBufferInfo)) == 0)) {
        G.desc_cache_hits++;
        return e->ds;
      }
    }
  }

  G.desc_cache_misses++;
  VkDescriptorSet ds = VK_NULL_HANDLE;
  int cached = 0;
  if (empty_idx >= 0 && G.desc_cache && G.cache_desc_pool && !G.cache_needs_reset &&
      G.cache_used < XV_DESC_CACHE_MAX_USED) {
    VkDescriptorSetAllocateInfo ai;
    memset(&ai, 0, sizeof(ai));
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = G.cache_desc_pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p->dsl;
    VkResult r = G.vkAllocateDescriptorSets(G.dev, &ai, &ds);
    if (r == VK_SUCCESS) {
      cached = 1;
    } else if (r == VK_ERROR_OUT_OF_POOL_MEMORY || r == VK_ERROR_FRAGMENTED_POOL) {
      G.cache_needs_reset = 1;
      ds = VK_NULL_HANDLE;
    } else {
      set_err("vkAllocateDescriptorSets(cache) failed: %d", (int)r);
      return VK_NULL_HANDLE;
    }
  }

  if (!ds) {
    ds = alloc_desc_set(p->dsl);
    if (!ds) return VK_NULL_HANDLE;
  }

  if (buf_count > 0) {
    VkWriteDescriptorSet writes[XV_MAX_BINDINGS];
    for (int64_t i = 0; i < buf_count; i++) {
      memset(&writes[i], 0, sizeof(VkWriteDescriptorSet));
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = ds;
      writes[i].dstBinding = (uint32_t)i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &dbis[i];
    }
    G.vkUpdateDescriptorSets(G.dev, (uint32_t)buf_count, writes, 0, NULL);
  }

  if (cached) {
    XvDescCacheEntry *e = &G.desc_cache[empty_idx];
    e->used = 1;
    e->dsl = p->dsl;
    e->buf_count = buf_count;
    for (int64_t i = 0; i < buf_count; i++) {
      e->handles[i] = tgt_handles[i];
      e->dbis[i] = dbis[i];
    }
    e->ds = ds;
    G.cache_used++;
  }
  return ds;
}

static int64_t xv_dispatch_impl(int64_t pipeline, const int64_t *bufs, int64_t buf_count,
                                int64_t gx, int64_t gy, int64_t gz,
                                const uint32_t *params, int64_t count, int with_barrier) {
  if (!G.in_batch) {
    set_err("xv_dispatch called outside xv_begin..xv_commit");
    return -1;
  }
  XvSlot *p = get_slot(pipeline);
  if (!p || p->kind != XV_KIND_PIPELINE) {
    set_err("xv_dispatch: invalid pipeline handle %lld", (long long)pipeline);
    return -1;
  }
  if (buf_count != p->num_bufs) {
    set_err("xv_dispatch: buffer count %lld != pipeline num_bufs %lld",
            (long long)buf_count, (long long)p->num_bufs);
    return -1;
  }
  if (gx <= 0 || gy <= 0 || gz <= 0) {
    return 0;
  }

  // Memory barrier after in-batch transfer ops and between consecutive compute dispatches.
  if (G.batch_dirty_transfer || (with_barrier && G.batch_dispatches > 0)) {
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    VkFlags src_stage = 0;
    if (with_barrier && G.batch_dispatches > 0) {
      src_stage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      mb.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
    }
    if (G.batch_dirty_transfer) {
      src_stage |= VK_PIPELINE_STAGE_TRANSFER_BIT;
      mb.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    G.vkCmdPipelineBarrier(G.batch_cmd,
                           src_stage,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 1, &mb, 0, NULL, 0, NULL);
    G.batch_dirty_transfer = 0;
  }

  VkDescriptorSet ds = get_or_alloc_desc_set(p, bufs, buf_count);
  if (!ds) return -1;

  G.vkCmdBindPipeline(G.batch_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
  G.vkCmdBindDescriptorSets(G.batch_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout,
                            0, 1, &ds, 0, NULL);

  if (count > 0 && params && p->push_bytes > 0) {
    int64_t bytes = count * 4;
    if (bytes > p->push_bytes) {
      set_err("xv_dispatch: push constant bytes %lld > pipeline push_bytes %lld",
              (long long)bytes, (long long)p->push_bytes);
      return -1;
    }
    G.vkCmdPushConstants(G.batch_cmd, p->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                         0, (uint32_t)bytes, params);
  }

  G.vkCmdDispatch(G.batch_cmd, (uint32_t)gx, (uint32_t)gy, (uint32_t)gz);
  G.batch_dispatches++;
  return 0;
}

int64_t xv_dispatch(int64_t pipeline, const int64_t *bufs, int64_t buf_count,
                    int64_t gx, int64_t gy, int64_t gz,
                    const uint32_t *params, int64_t count) {
  return xv_dispatch_impl(pipeline, bufs, buf_count, gx, gy, gz, params, count, 1);
}

int64_t xv_dispatch_nb(int64_t pipeline, const int64_t *bufs, int64_t buf_count,
                       int64_t gx, int64_t gy, int64_t gz,
                       const uint32_t *params, int64_t count) {
  return xv_dispatch_impl(pipeline, bufs, buf_count, gx, gy, gz, params, count, 0);
}

int64_t xv_dispatch_indirect(int64_t pipeline, const int64_t *bufs, int64_t buf_count,
                             int64_t indirect_buf, int64_t indirect_offset,
                             const uint32_t *params, int64_t count) {
  if (!G.in_batch) {
    set_err("xv_dispatch_indirect called outside xv_begin..xv_commit");
    return -1;
  }
  XvSlot *p = get_slot(pipeline);
  if (!p || p->kind != XV_KIND_PIPELINE) {
    set_err("xv_dispatch_indirect: invalid pipeline handle %lld", (long long)pipeline);
    return -1;
  }
  if (buf_count != p->num_bufs) {
    set_err("xv_dispatch_indirect: buffer count %lld != pipeline num_bufs %lld",
            (long long)buf_count, (long long)p->num_bufs);
    return -1;
  }
  int64_t ioff = 0;
  XvSlot *ibs = resolve_buf(indirect_buf, &ioff);
  if (!ibs) {
    set_err("xv_dispatch_indirect: invalid indirect buffer %lld", (long long)indirect_buf);
    return -1;
  }

  // Barrier: prior compute/transfer writes -> shader read/write AND indirect command read!
  if (G.batch_dispatches > 0 || G.batch_dirty_transfer) {
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    VkFlags src_stage = 0;
    if (G.batch_dispatches > 0) {
      src_stage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      mb.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
    }
    if (G.batch_dirty_transfer) {
      src_stage |= VK_PIPELINE_STAGE_TRANSFER_BIT;
      mb.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    G.vkCmdPipelineBarrier(G.batch_cmd, src_stage,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                           0, 1, &mb, 0, NULL, 0, NULL);
    G.batch_dirty_transfer = 0;
  }

  VkDescriptorSet ds = alloc_desc_set(p->dsl);
  if (ds == VK_NULL_HANDLE) return -1;

  if (buf_count > 0) {
    VkDescriptorBufferInfo dbis[XV_MAX_BINDINGS];
    VkWriteDescriptorSet writes[XV_MAX_BINDINGS];
    for (int64_t i = 0; i < buf_count; i++) {
      int64_t off = 0;
      XvSlot *bs = resolve_buf(bufs[i], &off);
      if (!bs) {
        set_err("xv_dispatch_indirect: invalid buffer handle %lld at binding %lld",
                (long long)bufs[i], (long long)i);
        return -1;
      }
      dbis[i].buffer = bs->buf;
      dbis[i].offset = (VkDeviceSize)off;
      dbis[i].range = (VkDeviceSize)(bs->alloc_len - off);
      memset(&writes[i], 0, sizeof(VkWriteDescriptorSet));
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = ds;
      writes[i].dstBinding = (uint32_t)i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &dbis[i];
    }
    G.vkUpdateDescriptorSets(G.dev, (uint32_t)buf_count, writes, 0, NULL);
  }

  G.vkCmdBindPipeline(G.batch_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
  G.vkCmdBindDescriptorSets(G.batch_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout,
                            0, 1, &ds, 0, NULL);
  if (count > 0 && params && p->push_bytes > 0) {
    int64_t bytes = count * 4;
    if (bytes > p->push_bytes) {
      set_err("xv_dispatch_indirect: push constant bytes %lld > pipeline push_bytes %lld",
              (long long)bytes, (long long)p->push_bytes);
      return -1;
    }
    G.vkCmdPushConstants(G.batch_cmd, p->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                         0, (uint32_t)bytes, params);
  }

  G.vkCmdDispatchIndirect(G.batch_cmd, ibs->buf, (VkDeviceSize)(ioff + indirect_offset));
  G.batch_dispatches++;
  return 0;
}

int64_t xv_commit(void) {
  if (!G.in_batch) {
    set_err("xv_commit called without xv_begin");
    return -1;
  }
  G.in_batch = 0;
  G.batch_dispatches = 0;
  G.batch_dirty_transfer = 0;

  VkResult r = G.vkEndCommandBuffer(G.batch_cmd);
  if (r != VK_SUCCESS) {
    set_err("vkEndCommandBuffer failed: %d", (int)r);
    return -1;
  }
  int64_t t_enc = xv_now_us();
  G.last_encode_us = t_enc - G.batch_t0;

  VkSubmitInfo si;
  memset(&si, 0, sizeof(si));
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &G.batch_cmd;

  G.vkResetFences(G.dev, 1, &G.batch_fence);
  r = G.vkQueueSubmit(G.queue, 1, &si, G.batch_fence);
  if (r != VK_SUCCESS) {
    set_err("vkQueueSubmit failed: %d", (int)r);
    return -1;
  }
  r = G.vkWaitForFences(G.dev, 1, &G.batch_fence, VK_TRUE, ~0ULL);
  if (r != VK_SUCCESS) {
    set_err("vkWaitForFences failed: %d", (int)r);
    return -1;
  }
  int64_t t_end = xv_now_us();
  G.last_gpu_us = t_end - t_enc;
  return t_end - G.batch_t0;
}

int64_t xv_run(int64_t pipeline, const int64_t *bufs, int64_t buf_count,
               int64_t gx, int64_t gy, int64_t gz,
               const uint32_t *params, int64_t count) {
  if (xv_begin() < 0) return -1;
  if (xv_dispatch(pipeline, bufs, buf_count, gx, gy, gz, params, count) < 0) {
    xv_abort();
    return -1;
  }
  return xv_commit();
}

int64_t xv_last_encode_us(void) {
  return G.last_encode_us;
}

int64_t xv_last_gpu_us(void) {
  return G.last_gpu_us;
}

int64_t xv_desc_cache_hits(void) {
  return G.desc_cache_hits;
}

int64_t xv_desc_cache_misses(void) {
  return G.desc_cache_misses;
}
