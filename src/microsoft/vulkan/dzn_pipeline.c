/*
 * Copyright © Microsoft Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include "dzn_private.h"

#include "spirv/nir_spirv.h"

#include "dxil_nir.h"
#include "nir_to_dxil.h"
#include "dxil_spirv_nir.h"
#include "spirv_to_dxil.h"

#include "dxil_validator.h"

#include "vk_alloc.h"
#include "vk_util.h"
#include "vk_format.h"
#include "vk_pipeline.h"
#include "vk_pipeline_cache.h"

#include "util/u_debug.h"
#include "util/os_time.h"
#include "util/disk_cache.h"

#define d3d12_pipeline_state_stream_new_desc(__stream, __maxstreamsz, __id, __type, __desc) \
   __type *__desc; \
   do { \
      struct { \
         D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type; \
         __type desc; \
      } *__wrapper; \
      (__stream)->SizeInBytes = ALIGN_POT((__stream)->SizeInBytes, alignof(void *)); \
      __wrapper = (void *)((uint8_t *)(__stream)->pPipelineStateSubobjectStream + (__stream)->SizeInBytes); \
      (__stream)->SizeInBytes += sizeof(*__wrapper); \
      assert((__stream)->SizeInBytes <= __maxstreamsz); \
      __wrapper->type = __id; \
      __desc = &__wrapper->desc; \
      memset(__desc, 0, sizeof(*__desc)); \
   } while (0)

#define d3d12_pipeline_state_stream_new_desc_abbrev(__stream, __maxstreamsz, __id, __type, __desc) \
   d3d12_pipeline_state_stream_new_desc(__stream, __maxstreamsz, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ ## __id, __type, __desc)

#define d3d12_gfx_pipeline_state_stream_new_desc(__stream, __id, __type, __desc) \
   d3d12_pipeline_state_stream_new_desc_abbrev(__stream, MAX_GFX_PIPELINE_STATE_STREAM_SIZE, __id, __type, __desc)

#define d3d12_compute_pipeline_state_stream_new_desc(__stream, __id, __type, __desc) \
   d3d12_pipeline_state_stream_new_desc_abbrev(__stream, MAX_COMPUTE_PIPELINE_STATE_STREAM_SIZE, __id, __type, __desc)

/* The pipeline state stream's identity across processes, for dzn_pipeline_create_pso: each subobject's type and
 * contents, the bytes behind its pointers (shader bytecode, input elements and their semantic names, view instance
 * locations) and, for the root signature, the hash of its serialized form. False for a subobject type this does not
 * know, or one that appears twice (that pipeline is not cached).
 *
 * D3D12 reads the stream in any order, and Dozen's order is not stable: a shader's slot is added when Dozen gets the
 * shader, so a shader found in the vk_pipeline_cache comes before one compiled with it, and a whole pipeline found
 * there puts its input layout before its shaders. The same pipeline state thus arrives in different orders depending
 * on what the application's VkPipelineCache already held, so each subobject is hashed alone and the digests go in by
 * type.
 */
#define DZN_PSO_SUBOBJ(T) struct { D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type; T desc; }

static bool
dzn_pso_stream_hash(const uint8_t *root_sig_hash,
                    const D3D12_PIPELINE_STATE_STREAM_DESC *stream,
                    blake3_hasher *key)
{
   const uint8_t *base = stream->pPipelineStateSubobjectStream;
   uint8_t digests[64][BLAKE3_KEY_LEN];
   uint64_t present = 0;
   size_t off = 0;

   while (off < stream->SizeInBytes) {
      off = ALIGN_POT(off, alignof(void *));
      if (off >= stream->SizeInBytes)
         break;

      const void *at = base + off;
      D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type = *(const D3D12_PIPELINE_STATE_SUBOBJECT_TYPE *)at;
      if ((unsigned)type >= ARRAY_SIZE(digests) || (present & BITFIELD64_BIT(type)))
         return false;
      blake3_hasher sub;
      blake3_hasher *ctx = &sub;
      size_t size;
      _mesa_blake3_init(&sub);

#define DZN_PSO_RAW(T) do { \
         const DZN_PSO_SUBOBJ(T) *w = at; \
         _mesa_blake3_update(ctx, &w->desc, sizeof(w->desc)); \
         size = sizeof(*w); \
      } while (0)

      switch (type) {
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE: {
         const DZN_PSO_SUBOBJ(ID3D12RootSignature *) *w = at;
         _mesa_blake3_update(ctx, root_sig_hash, BLAKE3_KEY_LEN);
         size = sizeof(*w);
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS: {
         const DZN_PSO_SUBOBJ(D3D12_SHADER_BYTECODE) *w = at;
         uint64_t len = w->desc.pShaderBytecode ? w->desc.BytecodeLength : 0;
         _mesa_blake3_update(ctx, &len, sizeof(len));
         if (len)
            _mesa_blake3_update(ctx, w->desc.pShaderBytecode, len);
         size = sizeof(*w);
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT: {
         const DZN_PSO_SUBOBJ(D3D12_INPUT_LAYOUT_DESC) *w = at;
         _mesa_blake3_update(ctx, &w->desc.NumElements, sizeof(w->desc.NumElements));
         for (uint32_t i = 0; i < w->desc.NumElements; i++) {
            const D3D12_INPUT_ELEMENT_DESC *e = &w->desc.pInputElementDescs[i];
            const char *name = e->SemanticName ? e->SemanticName : "";
            _mesa_blake3_update(ctx, name, strlen(name) + 1);
            _mesa_blake3_update(ctx, &e->SemanticIndex, sizeof(e->SemanticIndex));
            _mesa_blake3_update(ctx, &e->Format, sizeof(e->Format));
            _mesa_blake3_update(ctx, &e->InputSlot, sizeof(e->InputSlot));
            _mesa_blake3_update(ctx, &e->AlignedByteOffset, sizeof(e->AlignedByteOffset));
            _mesa_blake3_update(ctx, &e->InputSlotClass, sizeof(e->InputSlotClass));
            _mesa_blake3_update(ctx, &e->InstanceDataStepRate, sizeof(e->InstanceDataStepRate));
         }
         size = sizeof(*w);
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING: {
         const DZN_PSO_SUBOBJ(D3D12_VIEW_INSTANCING_DESC) *w = at;
         _mesa_blake3_update(ctx, &w->desc.ViewInstanceCount, sizeof(w->desc.ViewInstanceCount));
         _mesa_blake3_update(ctx, &w->desc.Flags, sizeof(w->desc.Flags));
         if (w->desc.pViewInstanceLocations && w->desc.ViewInstanceCount)
            _mesa_blake3_update(ctx, w->desc.pViewInstanceLocations,
                                w->desc.ViewInstanceCount * sizeof(*w->desc.pViewInstanceLocations));
         size = sizeof(*w);
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND: DZN_PSO_RAW(D3D12_BLEND_DESC); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK: DZN_PSO_RAW(UINT); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK: DZN_PSO_RAW(UINT); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER: DZN_PSO_RAW(D3D12_RASTERIZER_DESC); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1: DZN_PSO_RAW(D3D12_RASTERIZER_DESC1); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2: DZN_PSO_RAW(D3D12_RASTERIZER_DESC2); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL: DZN_PSO_RAW(D3D12_DEPTH_STENCIL_DESC); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1: DZN_PSO_RAW(D3D12_DEPTH_STENCIL_DESC1); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2: DZN_PSO_RAW(D3D12_DEPTH_STENCIL_DESC2); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT: DZN_PSO_RAW(DXGI_FORMAT); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE: DZN_PSO_RAW(D3D12_INDEX_BUFFER_STRIP_CUT_VALUE); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY: DZN_PSO_RAW(D3D12_PRIMITIVE_TOPOLOGY_TYPE); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS: DZN_PSO_RAW(D3D12_RT_FORMAT_ARRAY); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC: DZN_PSO_RAW(DXGI_SAMPLE_DESC); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS: DZN_PSO_RAW(D3D12_PIPELINE_STATE_FLAGS); break;
      default:
         return false;
      }
#undef DZN_PSO_RAW
      _mesa_blake3_final(&sub, digests[type]);
      present |= BITFIELD64_BIT(type);
      off += size;
   }
   u_foreach_bit64(type, present) {
      uint32_t t = type;
      _mesa_blake3_update(key, &t, sizeof(t));
      _mesa_blake3_update(key, digests[type], BLAKE3_KEY_LEN);
   }
   return true;
}

static bool
dzn_pso_cache_log(void)
{
   static int log = -1;
   if (log < 0)
      log = debug_get_bool_option("DZN_PSO_CACHE_LOG", false);
   return log;
}

/* ID3D12Device::CreatePipelineState through a cache of the D3D12 driver's compiled pipelines (GetCachedBlob,
 * handed back as CACHED_PSO) in the physical device's disk cache, so a pipeline's driver compile is paid once per
 * driver and not once per process. D3D12 checks a cached blob against the description, the adapter and the driver
 * version and refuses one that does not match: that entry is dropped and the pipeline compiled (and stored) again.
 */
static HRESULT
dzn_pipeline_create_pso(struct dzn_device *device,
                        const uint8_t *root_sig_hash,
                        const D3D12_PIPELINE_STATE_STREAM_DESC *stream,
                        ID3D12PipelineState **out)
{
   struct disk_cache *cache =
      container_of(device->vk.physical, struct dzn_physical_device, vk)->pso_cache;
   cache_key key;
   bool keyed = false;
   int64_t t0 = dzn_pso_cache_log() ? os_time_get_nano() : 0;

   if (cache) {
      static const char tag[] = "dzn-pso-2";
      blake3_hasher ctx;
      uint8_t hash[BLAKE3_KEY_LEN];

      _mesa_blake3_init(&ctx);
      _mesa_blake3_update(&ctx, tag, sizeof(tag));
      if (dzn_pso_stream_hash(root_sig_hash, stream, &ctx)) {
         _mesa_blake3_final(&ctx, hash);
         disk_cache_compute_key(cache, hash, sizeof(hash), key);
         keyed = true;
      }
   }

   if (keyed) {
      size_t size = 0;
      void *blob = disk_cache_get(cache, key, &size);
      if (blob) {
         uintptr_t buf[(MAX_GFX_PIPELINE_STATE_STREAM_SIZE + 64) / sizeof(uintptr_t)];
         D3D12_PIPELINE_STATE_STREAM_DESC with = {
            .SizeInBytes = stream->SizeInBytes,
            .pPipelineStateSubobjectStream = buf,
         };

         assert(stream->SizeInBytes <= MAX_GFX_PIPELINE_STATE_STREAM_SIZE);
         memcpy(buf, stream->pPipelineStateSubobjectStream, stream->SizeInBytes);
         d3d12_pipeline_state_stream_new_desc_abbrev(&with, sizeof(buf), CACHED_PSO,
                                                     D3D12_CACHED_PIPELINE_STATE, cached);
         cached->pCachedBlob = blob;
         cached->CachedBlobSizeInBytes = size;

         HRESULT hr = ID3D12Device4_CreatePipelineState(device->dev, &with, &IID_ID3D12PipelineState,
                                                        (void **)out);
         free(blob);
         if (SUCCEEDED(hr)) {
            if (t0)
               fprintf(stderr, "dzn: pipeline state from the cache (%zu bytes) in %.1f ms\n", size,
                       (os_time_get_nano() - t0) / 1e6);
            return hr;
         }
         if (t0)
            fprintf(stderr, "dzn: cached pipeline state refused (0x%08x): compiling it\n", (unsigned)hr);
         disk_cache_remove(cache, key);
      }
   }

   HRESULT hr = ID3D12Device4_CreatePipelineState(device->dev, stream, &IID_ID3D12PipelineState, (void **)out);
   if (SUCCEEDED(hr) && keyed) {
      ID3DBlob *blob = NULL;
      if (SUCCEEDED(ID3D12PipelineState_GetCachedBlob(*out, &blob)) && blob) {
         disk_cache_put(cache, key, ID3D10Blob_GetBufferPointer(blob), ID3D10Blob_GetBufferSize(blob), NULL);
         ID3D10Blob_Release(blob);
         /* written now, not left on the cache's queue: a Vulkan client that ends without running exit handlers
          * (x86sim's mtlvk, ended with its phone) lost about half of a first run's pipelines. A few kilobytes
          * after a compile of tens of milliseconds.
          */
         disk_cache_wait_for_idle(cache);
      }
   }
   if (t0)
      fprintf(stderr, "dzn: pipeline state compiled%s in %.1f ms\n", keyed ? " and stored" : " (not cacheable)",
              (os_time_get_nano() - t0) / 1e6);
   return hr;
}

static bool
gfx_pipeline_variant_key_equal(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(struct dzn_graphics_pipeline_variant_key));
}

static uint32_t
gfx_pipeline_variant_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct dzn_graphics_pipeline_variant_key));
}

static bool
gfx_pipeline_cmd_signature_key_equal(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(struct dzn_indirect_draw_cmd_sig_key));
}

static uint32_t
gfx_pipeline_cmd_signature_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct dzn_indirect_draw_cmd_sig_key));
}

struct dzn_cached_blob {
   struct vk_pipeline_cache_object base;
   uint8_t hash[BLAKE3_KEY_LEN];
   const void *data;
   size_t size;
};

static bool
dzn_cached_blob_serialize(struct vk_pipeline_cache_object *object,
                          struct blob *blob)
{
   struct dzn_cached_blob *cached_blob =
      container_of(object, struct dzn_cached_blob, base);

   blob_write_bytes(blob, cached_blob->data, cached_blob->size);
   return true;
}

static void
dzn_cached_blob_destroy(struct vk_device *device,
                        struct vk_pipeline_cache_object *object)
{
   struct dzn_cached_blob *shader =
      container_of(object, struct dzn_cached_blob, base);

   vk_free(&device->alloc, shader);
}

static struct vk_pipeline_cache_object *
dzn_cached_blob_create(struct vk_device *device,
                       const void *hash,
                       const void *data,
                       size_t data_size);

static struct vk_pipeline_cache_object *
dzn_cached_blob_deserialize(struct vk_pipeline_cache *cache,
                            const void *key_data, size_t key_size,
                            struct blob_reader *blob)
{
   size_t data_size = blob->end - blob->current;
   assert(key_size == BLAKE3_KEY_LEN);

   return dzn_cached_blob_create(cache->base.device, key_data,
                                 blob_read_bytes(blob, data_size), data_size);
}

const struct vk_pipeline_cache_object_ops dzn_cached_blob_ops = {
   .serialize = dzn_cached_blob_serialize,
   .deserialize = dzn_cached_blob_deserialize,
   .destroy = dzn_cached_blob_destroy,
};


static struct vk_pipeline_cache_object *
dzn_cached_blob_create(struct vk_device *device,
                       const void *hash,
                       const void *data,
                       size_t data_size)
{
   VK_MULTIALLOC(ma);
   VK_MULTIALLOC_DECL(&ma, struct dzn_cached_blob, blob, 1);
   VK_MULTIALLOC_DECL(&ma, uint8_t, copy, data_size);

   if (!vk_multialloc_alloc(&ma, &device->alloc,
                            VK_SYSTEM_ALLOCATION_SCOPE_DEVICE))
      return NULL;

   memcpy(blob->hash, hash, sizeof(blob->hash));

   vk_pipeline_cache_object_init(device, &blob->base,
                                 &dzn_cached_blob_ops,
                                 blob->hash, sizeof(blob->hash));

   if (data)
      memcpy(copy, data, data_size);
   blob->data = copy;
   blob->size = data_size;

   return &blob->base;
}

static VkResult
dzn_graphics_pipeline_prepare_for_variants(struct dzn_device *device,
                                           struct dzn_graphics_pipeline *pipeline)
{
   if (pipeline->variants)
      return VK_SUCCESS;

   pipeline->variants =
      _mesa_hash_table_create(NULL,
                              gfx_pipeline_variant_key_hash,
                              gfx_pipeline_variant_key_equal);
   if (!pipeline->variants)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   mtx_init(&pipeline->variants_lock, mtx_plain);
   return VK_SUCCESS;
}

static dxil_spirv_shader_stage
to_dxil_shader_stage(VkShaderStageFlagBits in)
{
   switch (in) {
   case VK_SHADER_STAGE_VERTEX_BIT: return DXIL_SPIRV_SHADER_VERTEX;
   case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT: return DXIL_SPIRV_SHADER_TESS_CTRL;
   case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT: return DXIL_SPIRV_SHADER_TESS_EVAL;
   case VK_SHADER_STAGE_GEOMETRY_BIT: return DXIL_SPIRV_SHADER_GEOMETRY;
   case VK_SHADER_STAGE_FRAGMENT_BIT: return DXIL_SPIRV_SHADER_FRAGMENT;
   case VK_SHADER_STAGE_COMPUTE_BIT: return DXIL_SPIRV_SHADER_COMPUTE;
   default: UNREACHABLE("Unsupported stage");
   }
}

struct dzn_nir_options {
   bool depth_clip_negative_one_to_one;
   enum dxil_spirv_yz_flip_mode yz_flip_mode;
   uint16_t y_flip_mask, z_flip_mask;
   bool force_sample_rate_shading;
   bool lower_view_index;
   bool lower_view_index_to_rt_layer;
   bool keep_point_size;
   enum pipe_format *vi_conversions;
   const nir_shader_compiler_options *nir_opts;
};

/* x86sim: colour outputs converted to UNORM rounded to the nearest value, as Vulkan says conversions "should"
 * (Conversion from Floating-Point to Normalized Fixed-Point) and as Apple's GPUs and lavapipe do. Direct3D 12 allows
 * 0.6 ULP of error there, and NVIDIA's hardware uses it: through WSL on an RTX 5070 Ti, 0.5 is written to an 8-bit
 * channel as 127 (lavapipe and Apple: 128) and fractions of up to ~0.57 round down. Where a colour attachment of an
 * up-to-16-bit UNORM format is written without blending or a logic op, the fragment shader rounds each channel itself
 * (saturate, times the channel's maximum, round to even, divided by it), so the hardware's conversion only sees values
 * within a few ULPs of an integer. Blending is left alone: it happens after the shader, before the conversion.
 * max[rt][c] is 2^bits - 1 for a channel rounded, 0 for one left alone. DZN_UNORM_ROUNDING=false turns it off. */
struct dzn_unorm_round {
   float max[MAX_RTS][4];
   /* The attachments whose images exchange red and blue (dzn_format_exchanges_red_blue()), rounded or not */
   uint32_t exchanged;
   /* The blend constants are the second output (dzn_blend_constants_by_shader()) */
   uint32_t blend_constants;
};

static bool
is_blend_constant(VkBlendFactor factor)
{
   return factor >= VK_BLEND_FACTOR_CONSTANT_COLOR && factor <= VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
}

static bool
is_second_source(VkBlendFactor factor)
{
   return factor >= VK_BLEND_FACTOR_SRC1_COLOR && factor <= VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
}

/* Intel's driver under WSL (32.0.101.8991) reads the 16 bytes of OMSetBlendFactor() three bytes too late, in a plain
 * D3D12 program too: 0.2, 0.4, 0.6, 0.8 blend as -1e8, 0, 1e8, 0. Where the pipeline can blend with a second output of
 * its fragment shader, which D3D12 allows with a single render target, that output is the constants.
 */
static bool
dzn_blend_constants_by_shader(const struct dzn_physical_device *pdev,
                              const VkGraphicsPipelineCreateInfo *info,
                              const VkFormat *color_fmts, uint32_t color_count)
{
#ifdef _WIN32
   return false;
#endif
   const VkPipelineColorBlendStateCreateInfo *blend = info->pColorBlendState;
   if (pdev->desc.vendor_id != 0x8086 || blend->logicOpEnable ||
       !blend->attachmentCount || !blend->pAttachments[0].blendEnable)
      return false;

   bool has_fs = false;
   for (uint32_t i = 0; i < info->stageCount; i++)
      has_fs |= info->pStages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT;
   if (!has_fs)
      return false;

   for (uint32_t rt = 0; rt < color_count; rt++) {
      if ((color_fmts[rt] != VK_FORMAT_UNDEFINED) != (rt == 0))
         return false;
   }

   const VkPipelineColorBlendAttachmentState *a = &blend->pAttachments[0];
   const VkBlendFactor factors[] = {
      a->srcColorBlendFactor, a->dstColorBlendFactor, a->srcAlphaBlendFactor, a->dstAlphaBlendFactor,
   };
   bool constant = false;
   for (uint32_t i = 0; i < ARRAY_SIZE(factors); i++) {
      if (is_second_source(factors[i]))
         return false;
      constant |= is_blend_constant(factors[i]);
   }
   return constant;
}

static VkBlendFactor
blend_constant_to_second_source(VkBlendFactor factor)
{
   switch (factor) {
   case VK_BLEND_FACTOR_CONSTANT_COLOR: return VK_BLEND_FACTOR_SRC1_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
   case VK_BLEND_FACTOR_CONSTANT_ALPHA: return VK_BLEND_FACTOR_SRC1_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
   default: return factor;
   }
}

/* Makes the blend constants the second output for render target 0 */
static void
dzn_nir_output_blend_constants(nir_shader *fs)
{
   /* What the shader writes for no render target, or as a second output that nothing blends with, would take its place */
   nir_foreach_shader_out_variable_safe(var, fs) {
      if (var->data.location > FRAG_RESULT_DATA0 ||
          (var->data.location == FRAG_RESULT_DATA0 && var->data.index > 0))
         var->data.mode = nir_var_shader_temp;
   }
   NIR_PASS(_, fs, nir_fixup_deref_modes);
   NIR_PASS(_, fs, nir_lower_global_vars_to_local);

   const struct dxil_spirv_runtime_conf conf = {
      .runtime_data_cbv = {
         .register_space = DZN_REGISTER_SPACE_SYSVALS,
         .base_shader_register = 0,
      },
   };
   const nir_binding binding = {
      .desc_set = conf.runtime_data_cbv.register_space,
      .binding = conf.runtime_data_cbv.base_shader_register,
      .success = true,
   };
   if (!nir_get_binding_variable(fs, binding))
      dxil_spirv_nir_add_runtime_data(fs, &conf);

   nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(fs)));
   nir_def *index = nir_vulkan_resource_index(&b, 2, 32, nir_imm_int(&b, 0),
                                              .desc_set = binding.desc_set, .binding = binding.binding,
                                              .desc_type = nir_descriptor_type_uniform_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(&b, 2, 32, index, .desc_type = nir_descriptor_type_uniform_buffer);
   const unsigned offset = offsetof(struct dxil_spirv_vertex_runtime_data, blend_constants);
   nir_def *constants = nir_load_ubo(&b, 4, 32, nir_channel(&b, desc, 0), nir_imm_int(&b, offset),
                                     .align_mul = 16, .align_offset = offset % 16, .range_base = offset, .range = 16);

   nir_variable *out = nir_variable_create(fs, nir_var_shader_out, glsl_vec4_type(), "blend_constants");
   out->data.location = FRAG_RESULT_DATA0;
   out->data.index = 1;
   nir_store_var(&b, out, constants, 0xf);
   dxil_reassign_driver_locations(fs, nir_var_shader_out, 0, NULL);
   nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
}

static bool
dzn_unorm_round_init(struct dzn_unorm_round *r,
                     const VkGraphicsPipelineCreateInfo *info,
                     const VkFormat *color_fmts, uint32_t color_count)
{
   memset(r, 0, sizeof(*r));
   for (uint32_t rt = 0; rt < MIN2(color_count, MAX_RTS); rt++) {
      if (dzn_format_exchanges_red_blue(color_fmts[rt]))
         r->exchanged |= BITFIELD_BIT(rt);
   }
   if (!debug_get_bool_option("DZN_UNORM_ROUNDING", true))
      return false;

   const VkPipelineRasterizationStateCreateInfo *rast = info->pRasterizationState;
   const VkPipelineColorBlendStateCreateInfo *blend =
      rast && !rast->rasterizerDiscardEnable ? info->pColorBlendState : NULL;
   const VkPipelineMultisampleStateCreateInfo *ms =
      rast && !rast->rasterizerDiscardEnable ? info->pMultisampleState : NULL;
   if (!blend || blend->logicOpEnable)
      return false;

   bool any = false;
   for (uint32_t rt = 0; rt < MIN2(color_count, MAX_RTS); rt++) {
      if (color_fmts[rt] == VK_FORMAT_UNDEFINED ||
          rt >= blend->attachmentCount || blend->pAttachments[rt].blendEnable)
         continue;

      enum pipe_format pfmt = vk_format_to_pipe_format(color_fmts[rt]);
      const struct util_format_description *desc = util_format_description(pfmt);
      if (!desc || desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
          desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB)
         continue;

      for (unsigned c = 0; c < 4; c++) {
         unsigned swz = desc->swizzle[c];
         if (swz >= 4)
            continue;
         const struct util_format_channel_description *ch = &desc->channel[swz];
         if (ch->type != UTIL_FORMAT_TYPE_UNSIGNED || !ch->normalized || ch->size == 0 || ch->size > 16)
            continue;
         /* alpha to coverage reads attachment 0's alpha before the conversion */
         if (rt == 0 && c == 3 && ms && ms->alphaToCoverageEnable)
            continue;
         r->max[rt][c] = (float)((1u << ch->size) - 1);
         any = true;
      }
   }
   return any;
}

static bool
dzn_nir_round_unorm_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct dzn_unorm_round *r = data;

   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (deref->deref_type != nir_deref_type_var ||
       !nir_deref_mode_is(deref, nir_var_shader_out))
      return false;

   nir_variable *var = deref->var;
   if (var->data.location < FRAG_RESULT_DATA0)
      return false;

   unsigned rt = var->data.location - FRAG_RESULT_DATA0;
   nir_def *val = intr->src[1].ssa;
   if (rt >= MAX_RTS || val->bit_size != 32 ||
       glsl_get_base_type(glsl_without_array(var->type)) != GLSL_TYPE_FLOAT)
      return false;

   const bool exchanged = r->exchanged & BITFIELD_BIT(rt);
   static const float unrounded[4];
   const float *max = var->data.index == 0 ? r->max[rt] : unrounded;
   bool any = exchanged;
   for (unsigned c = 0; c < val->num_components; c++) {
      unsigned comp = var->data.location_frac + c;
      if (comp < 4 && max[comp] != 0)
         any = true;
   }
   if (!any)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   b->fp_math_ctrl = nir_fp_exact;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < val->num_components; c++) {
      unsigned comp = var->data.location_frac + c;
      nir_def *x = nir_channel(b, val, c);
      if (comp < 4 && max[comp] != 0) {
         x = nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, x), max[comp]));
         x = nir_fmul_imm(b, x, 1.0 / max[comp]);
      }
      comps[c] = x;
   }
   if (exchanged) {
      /* The whole output: a channel the shader does not write is undefined, wherever the image holds it */
      nir_def *four[4];
      for (unsigned c = 0; c < 4; c++) {
         const unsigned from = c == 0 ? 2 : c == 2 ? 0 : c, at = from - var->data.location_frac;
         four[c] = from >= var->data.location_frac && at < val->num_components ? comps[at] : nir_undef(b, 1, 32);
      }
      var->type = glsl_vec4_type();
      var->data.location_frac = 0;
      deref->type = var->type;
      intr->num_components = 4;
      nir_intrinsic_set_write_mask(intr, 0xf);
      nir_src_rewrite(&intr->src[1], nir_vec(b, four, 4));
      return true;
   }
   nir_src_rewrite(&intr->src[1], nir_vec(b, comps, val->num_components));
   return true;
}

static VkResult
dzn_pipeline_get_nir_shader(struct dzn_device *device,
                            const struct dzn_pipeline_layout *layout,
                            struct vk_pipeline_cache *cache,
                            const uint8_t *hash,
                            VkPipelineCreateFlags2KHR pipeline_flags,
                            const VkPipelineShaderStageCreateInfo *stage_info,
                            mesa_shader_stage stage,
                            const struct dzn_nir_options *options,
                            struct dxil_spirv_metadata *metadata,
                            nir_shader **nir)
{
   if (cache) {
      *nir = vk_pipeline_cache_lookup_nir(cache, hash, BLAKE3_KEY_LEN,
                                          options->nir_opts, NULL, NULL);
      if (*nir) {
         /* This bit is explicitly added into the info before caching, since this sysval wouldn't
          * actually be present for this bit to be set by info gathering. */
         if ((*nir)->info.stage == MESA_SHADER_VERTEX &&
             BITSET_TEST((*nir)->info.system_values_read, SYSTEM_VALUE_FIRST_VERTEX))
            metadata->needs_draw_sysvals = true;
         return VK_SUCCESS;
      }
   }

   struct dzn_physical_device *pdev =
      container_of(device->vk.physical, struct dzn_physical_device, vk);
   const struct spirv_to_nir_options *spirv_opts = dxil_spirv_nir_get_spirv_options();

   VkResult result =
      vk_pipeline_shader_stage_to_nir(&device->vk, pipeline_flags, stage_info,
                                      spirv_opts, options->nir_opts, NULL, nir);
   if (result != VK_SUCCESS)
      return result;

   struct dxil_spirv_runtime_conf conf = {
      .runtime_data_cbv = {
         .register_space = DZN_REGISTER_SPACE_SYSVALS,
         .base_shader_register = 0,
      },
      .push_constant_cbv = {
         .register_space = DZN_REGISTER_SPACE_PUSH_CONSTANT,
         .base_shader_register = 0,
      },
      .first_vertex_and_base_instance_mode = pdev->options21.ExtendedCommandInfoSupported ?
            DXIL_SPIRV_SYSVAL_TYPE_NATIVE : DXIL_SPIRV_SYSVAL_TYPE_RUNTIME_DATA,
      .workgroup_id_mode = DXIL_SPIRV_SYSVAL_TYPE_RUNTIME_DATA,
      .yz_flip = {
         .mode = options->yz_flip_mode,
         .y_mask = options->y_flip_mask,
         .z_mask = options->z_flip_mask,
      },
      .depth_clip_negative_one_to_one = options->depth_clip_negative_one_to_one,
      .declared_read_only_images_as_srvs = !device->bindless,
      .inferred_read_only_images_as_srvs = !device->bindless,
      .force_sample_rate_shading = options->force_sample_rate_shading,
      .f2f16_rounds_to_even =
         ((*nir)->info.float_controls_execution_mode & FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP16) &&
         dzn_device_f2f16_rounds_to_even(device),
      .lower_view_index = options->lower_view_index,
      .lower_view_index_to_rt_layer = options->lower_view_index_to_rt_layer,
      .keep_point_size = options->keep_point_size,
      .shader_model_max = dzn_get_shader_model(pdev),
   };

   dxil_spirv_nir_passes(*nir, &conf, metadata);

   if (stage == MESA_SHADER_VERTEX) {
      bool needs_conv = false;
      for (uint32_t i = 0; i < MAX_VERTEX_GENERIC_ATTRIBS; i++) {
         if (options->vi_conversions[i] != PIPE_FORMAT_NONE)
            needs_conv = true;
      }

      if (needs_conv)
         NIR_PASS(_, *nir, dxil_nir_lower_vs_vertex_conversion, options->vi_conversions);
   }

   if (cache) {
      /* Cache this additional metadata */
      if (metadata->needs_draw_sysvals)
         BITSET_SET((*nir)->info.system_values_read, SYSTEM_VALUE_FIRST_VERTEX);
      vk_pipeline_cache_add_nir(cache, hash, BLAKE3_KEY_LEN, *nir);
   }

   return VK_SUCCESS;
}

static bool
adjust_resource_index_binding(struct nir_builder *builder,
                              nir_intrinsic_instr *intrin,
                              void *cb_data)
{
   if (intrin->intrinsic != nir_intrinsic_vulkan_resource_index)
      return false;

   const struct dzn_pipeline_layout *layout = cb_data;
   unsigned set = nir_intrinsic_desc_set(intrin);
   unsigned binding = nir_intrinsic_binding(intrin);

   if (set >= layout->set_count ||
       binding >= layout->binding_translation[set].binding_count)
      return false;

   binding = layout->binding_translation[set].base_reg[binding];
   nir_intrinsic_set_binding(intrin, binding);

   return true;
}

static void
adjust_to_bindless_cb(struct dxil_spirv_binding_remapping *inout, void *context)
{
   const struct dzn_pipeline_layout *layout = context;
   assert(inout->descriptor_set < layout->set_count);
   uint32_t new_binding = layout->binding_translation[inout->descriptor_set].base_reg[inout->binding];
   switch (layout->binding_translation[inout->descriptor_set].binding_class[inout->binding]) {
   case DZN_PIPELINE_BINDING_DYNAMIC_BUFFER:
      inout->descriptor_set = layout->set_count;
      FALLTHROUGH;
   case DZN_PIPELINE_BINDING_STATIC_SAMPLER:
      if (inout->is_sampler) {
         inout->descriptor_set = ~0;
         break;
      }
      FALLTHROUGH;
   case DZN_PIPELINE_BINDING_NORMAL:
      inout->binding = new_binding;
      break;
   default:
      UNREACHABLE("Invalid binding type");
   }
}

static bool
adjust_var_bindings(nir_shader *shader,
                    struct dzn_device *device,
                    const struct dzn_pipeline_layout *layout,
                    uint8_t *bindings_hash)
{
   uint32_t modes = nir_var_image | nir_var_uniform | nir_var_mem_ubo | nir_var_mem_ssbo;
   blake3_hasher bindings_hash_ctx;

   if (bindings_hash)
      _mesa_blake3_init(&bindings_hash_ctx);

   nir_foreach_variable_with_modes(var, shader, modes) {
      if (var->data.mode == nir_var_uniform) {
         const struct glsl_type *type = glsl_without_array(var->type);

         if (!glsl_type_is_sampler(type) && !glsl_type_is_texture(type))
            continue;
      }

      unsigned s = var->data.descriptor_set, b = var->data.binding;

      if (s >= layout->set_count)
         continue;

      assert(b < layout->binding_translation[s].binding_count);
      if (!device->bindless)
         var->data.binding = layout->binding_translation[s].base_reg[b];

      if (bindings_hash) {
         _mesa_blake3_update(&bindings_hash_ctx, &s, sizeof(s));
         _mesa_blake3_update(&bindings_hash_ctx, &b, sizeof(b));
         _mesa_blake3_update(&bindings_hash_ctx, &var->data.binding, sizeof(var->data.binding));
      }
   }

   if (bindings_hash)
      _mesa_blake3_final(&bindings_hash_ctx, bindings_hash);

   if (device->bindless) {
      struct dxil_spirv_nir_lower_bindless_options options = {
         .dynamic_buffer_binding = layout->dynamic_buffer_count ? layout->set_count : ~0,
         .num_descriptor_sets = layout->set_count,
         .callback_context = (void *)layout,
         .remap_binding = adjust_to_bindless_cb,
         .null_descriptors = true,
      };
      bool ret = dxil_spirv_nir_lower_bindless(shader, &options);
      /* We skipped remapping variable bindings in the hashing loop, but if there's static
       * samplers still declared, we need to remap those now. */
      nir_foreach_variable_with_modes(var, shader, nir_var_uniform) {
         assert(glsl_type_is_sampler(glsl_without_array(var->type)));
         var->data.binding = layout->binding_translation[var->data.descriptor_set].base_reg[var->data.binding];
      }
      return ret;
   } else {
      return nir_shader_intrinsics_pass(shader, adjust_resource_index_binding,
                                          nir_metadata_all, (void *)layout);
   }
}

enum dxil_shader_model
   dzn_get_shader_model(const struct dzn_physical_device *pdev)
{
   static_assert(D3D_SHADER_MODEL_6_0 == 0x60 && SHADER_MODEL_6_0 == 0x60000, "Validating math below");
   static_assert(D3D_SHADER_MODEL_6_8 == 0x68 && SHADER_MODEL_6_8 == 0x60008, "Validating math below");
   return ((pdev->shader_model & 0xf0) << 12) | (pdev->shader_model & 0xf);
}

static VkResult
dzn_pipeline_compile_shader(struct dzn_device *device,
                            nir_shader *nir,
                            uint32_t input_clip_size,
                            D3D12_SHADER_BYTECODE *slot)
{
   struct dzn_instance *instance =
      container_of(device->vk.physical->instance, struct dzn_instance, vk);
   struct dzn_physical_device *pdev =
      container_of(device->vk.physical, struct dzn_physical_device, vk);
   struct nir_to_dxil_options opts = {
      .environment = DXIL_ENVIRONMENT_VULKAN,
      .vulkan_bindless = device->bindless,
      .lower_fp32_compare_select = pdev->desc.vendor_id == 0x10de,
      .lower_int16 = !pdev->options4.Native16BitShaderOpsSupported &&
      /* Don't lower 16-bit types if they can only come from min-precision */
         (device->vk.enabled_extensions.KHR_shader_float16_int8 ||
          device->vk.enabled_features.shaderFloat16 ||
          device->vk.enabled_features.shaderInt16),
      .shader_model_max = dzn_get_shader_model(pdev),
      .input_clip_size = input_clip_size,
      .advanced_texture_ops = pdev->options14.AdvancedTextureOpsSupported,
      /* Intel's optimized 8-lane code for a compute shader with barriers now and then reads groupshared memory as it
       * was before the barrier (Core Ultra 7 155U, driver of 2026-12): results differ from run to run. Vulkan's default
       * size is 8 there, and the driver left to choose takes 8 too. 16 lanes give the right ones, as fast.
       */
      .barrier_wave_size = pdev->desc.vendor_id == 0x8086 && pdev->options1.WaveLaneCountMin == 8 &&
                           pdev->options1.WaveLaneCountMax >= 16 ? 16 : 0,
#ifdef _WIN32
      .validator_version_max = dxil_get_validator_version(instance->dxil_validator),
#endif
   };
   struct blob dxil_blob;
   VkResult result = VK_SUCCESS;

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (instance->debug_flags & DZN_DEBUG_NIR)
      nir_print_shader(nir, stderr);

   if (nir_to_dxil(nir, &opts, NULL, &dxil_blob)) {
      blob_finish_get_buffer(&dxil_blob, (void **)&slot->pShaderBytecode,
                             (size_t *)&slot->BytecodeLength);
   } else {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   if (dxil_blob.allocated)
      blob_finish(&dxil_blob);

   if (result != VK_SUCCESS)
      return result;

#ifdef _WIN32
   char *err;
   bool res = dxil_validate_module(instance->dxil_validator,
                                   (void *)slot->pShaderBytecode,
                                   slot->BytecodeLength, &err);

   if (instance->debug_flags & DZN_DEBUG_DXIL) {
      char *disasm = dxil_disasm_module(instance->dxil_validator,
                                        (void *)slot->pShaderBytecode,
                                        slot->BytecodeLength);
      if (disasm) {
         fprintf(stderr,
                 "== BEGIN SHADER ============================================\n"
                 "%s\n"
                 "== END SHADER ==============================================\n",
                  disasm);
         ralloc_free(disasm);
      }
   }

   if (!res && !(instance->debug_flags & DZN_DEBUG_EXPERIMENTAL)) {
      if (err) {
         mesa_loge(
               "== VALIDATION ERROR =============================================\n"
               "%s\n"
               "== END ==========================================================\n",
               err);
         ralloc_free(err);
      }
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
#endif

   return VK_SUCCESS;
}

static D3D12_SHADER_BYTECODE *
dzn_pipeline_get_gfx_shader_slot(D3D12_PIPELINE_STATE_STREAM_DESC *stream,
                                 mesa_shader_stage in)
{
   switch (in) {
   case MESA_SHADER_VERTEX: {
      d3d12_gfx_pipeline_state_stream_new_desc(stream, VS, D3D12_SHADER_BYTECODE, desc);
      return desc;
   }
   case MESA_SHADER_TESS_CTRL: {
      d3d12_gfx_pipeline_state_stream_new_desc(stream, HS, D3D12_SHADER_BYTECODE, desc);
      return desc;
   }
   case MESA_SHADER_TESS_EVAL: {
      d3d12_gfx_pipeline_state_stream_new_desc(stream, DS, D3D12_SHADER_BYTECODE, desc);
      return desc;
   }
   case MESA_SHADER_GEOMETRY: {
      d3d12_gfx_pipeline_state_stream_new_desc(stream, GS, D3D12_SHADER_BYTECODE, desc);
      return desc;
   }
   case MESA_SHADER_FRAGMENT: {
      d3d12_gfx_pipeline_state_stream_new_desc(stream, PS, D3D12_SHADER_BYTECODE, desc);
      return desc;
   }
   default: UNREACHABLE("Unsupported stage");
   }
}

struct dzn_cached_dxil_shader_header {
   mesa_shader_stage stage;
   size_t size;
   uint8_t data[0];
};

static VkResult
dzn_pipeline_cache_lookup_dxil_shader(struct vk_pipeline_cache *cache,
                                      const uint8_t *dxil_hash,
                                      mesa_shader_stage *stage,
                                      D3D12_SHADER_BYTECODE *bc)
{
   *stage = MESA_SHADER_NONE;

   if (!cache)
      return VK_SUCCESS;

   struct vk_pipeline_cache_object *cache_obj = NULL;

   cache_obj =
      vk_pipeline_cache_lookup_object(cache, dxil_hash, BLAKE3_KEY_LEN,
                                      &dzn_cached_blob_ops,
                                      NULL);
   if (!cache_obj)
      return VK_SUCCESS;

   struct dzn_cached_blob *cached_blob =
      container_of(cache_obj, struct dzn_cached_blob, base);
   VkResult ret = VK_SUCCESS;

   assert(sizeof(struct dzn_cached_dxil_shader_header) <= cached_blob->size);

   const struct dzn_cached_dxil_shader_header *info =
      (struct dzn_cached_dxil_shader_header *)(cached_blob->data);

   assert(sizeof(struct dzn_cached_dxil_shader_header) + info->size <= cached_blob->size);
   assert(info->stage > MESA_SHADER_NONE && info->stage < MESA_VULKAN_SHADER_STAGES);
   assert(info->size > 0);

   void *code = malloc(info->size);
   if (!code) {
      ret = vk_error(cache->base.device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto out;
   }

   memcpy(code, info->data, info->size);

   bc->pShaderBytecode = code;
   bc->BytecodeLength = info->size;
   *stage = info->stage;

out:
   vk_pipeline_cache_object_unref(cache->base.device, cache_obj);
   return ret;
}

static void
dzn_pipeline_cache_add_dxil_shader(struct vk_pipeline_cache *cache,
                                   const uint8_t *dxil_hash,
                                   mesa_shader_stage stage,
                                   const D3D12_SHADER_BYTECODE *bc)
{
   size_t size = sizeof(struct dzn_cached_dxil_shader_header) +
                 bc->BytecodeLength;

   struct vk_pipeline_cache_object *cache_obj =
      dzn_cached_blob_create(cache->base.device, dxil_hash, NULL, size);
   if (!cache_obj)
      return;

   struct dzn_cached_blob *cached_blob =
      container_of(cache_obj, struct dzn_cached_blob, base);
   struct dzn_cached_dxil_shader_header *info =
      (struct dzn_cached_dxil_shader_header *)(cached_blob->data);
   info->stage = stage;
   info->size = bc->BytecodeLength;
   memcpy(info->data, bc->pShaderBytecode, bc->BytecodeLength);

   cache_obj = vk_pipeline_cache_add_object(cache, cache_obj);
   vk_pipeline_cache_object_unref(cache->base.device, cache_obj);
}

struct dzn_cached_gfx_pipeline_header {
   uint32_t stages : 30;
   uint32_t needs_draw_sysvals : 1;
   uint32_t rast_disabled_from_missing_position : 1;
   uint32_t input_count;
};

static VkResult
dzn_pipeline_cache_lookup_gfx_pipeline(struct dzn_graphics_pipeline *pipeline,
                                       struct vk_pipeline_cache *cache,
                                       const uint8_t *pipeline_hash,
                                       bool *cache_hit)
{
   *cache_hit = false;

   if (!cache)
      return VK_SUCCESS;

   struct vk_pipeline_cache_object *cache_obj = NULL;

   cache_obj =
      vk_pipeline_cache_lookup_object(cache, pipeline_hash, BLAKE3_KEY_LEN,
                                      &dzn_cached_blob_ops,
                                      NULL);
   if (!cache_obj)
      return VK_SUCCESS;

   struct dzn_cached_blob *cached_blob =
      container_of(cache_obj, struct dzn_cached_blob, base);
   D3D12_PIPELINE_STATE_STREAM_DESC *stream_desc =
      &pipeline->templates.stream_desc;

   const struct dzn_cached_gfx_pipeline_header *info =
      (const struct dzn_cached_gfx_pipeline_header *)(cached_blob->data);
   size_t offset = ALIGN_POT(sizeof(*info), alignof(D3D12_INPUT_ELEMENT_DESC));

   assert(cached_blob->size >= sizeof(*info));

   const D3D12_INPUT_ELEMENT_DESC *inputs = NULL;
   if (info->input_count > 0) {
      inputs =
         (const D3D12_INPUT_ELEMENT_DESC *)((const uint8_t *)cached_blob->data + offset);

      assert(cached_blob->size >= offset + sizeof(*inputs) * info->input_count);
      offset += sizeof(*inputs) * info->input_count;
   }

   assert(cached_blob->size == offset + util_bitcount(info->stages) * BLAKE3_KEY_LEN);

   D3D12_SHADER_BYTECODE bcs[MESA_VULKAN_SHADER_STAGES] = { 0 };
   VkResult ret = VK_SUCCESS;

   u_foreach_bit(s, info->stages) {
      const uint8_t *dxil_hash = (const uint8_t *)cached_blob->data + offset;
      mesa_shader_stage stage;

      assert(s < MESA_VULKAN_SHADER_STAGES);
      ret = dzn_pipeline_cache_lookup_dxil_shader(cache, dxil_hash, &stage, &bcs[s]);
      if (ret != VK_SUCCESS || stage == MESA_SHADER_NONE)
         goto out;

      assert(stage == s);
      offset += BLAKE3_KEY_LEN;
   }

   if (info->input_count > 0) {
      memcpy(pipeline->templates.inputs, inputs,
             sizeof(*inputs) * info->input_count);
      d3d12_gfx_pipeline_state_stream_new_desc(stream_desc, INPUT_LAYOUT, D3D12_INPUT_LAYOUT_DESC, desc);
      desc->pInputElementDescs = pipeline->templates.inputs;
      desc->NumElements = info->input_count;
   }

   u_foreach_bit(s, info->stages) {
      D3D12_SHADER_BYTECODE *slot =
         dzn_pipeline_get_gfx_shader_slot(stream_desc, s);
      *slot = bcs[s];
      pipeline->templates.shaders[s].bc = slot;
   }

   pipeline->rast_disabled_from_missing_position = info->rast_disabled_from_missing_position;
   pipeline->needs_draw_sysvals = info->needs_draw_sysvals;

   *cache_hit = true;

out:
   if (!*cache_hit) {
      for (uint32_t i = 0; i < ARRAY_SIZE(bcs); i++)
         free((void *)bcs[i].pShaderBytecode);
   }
   vk_pipeline_cache_object_unref(cache->base.device, cache_obj);
   return ret;
}

static void
dzn_pipeline_cache_add_gfx_pipeline(struct dzn_graphics_pipeline *pipeline,
                                    struct vk_pipeline_cache *cache,
                                    uint32_t vertex_input_count,
                                    const uint8_t *pipeline_hash,
                                    const uint8_t *const *dxil_hashes)
{
   size_t offset =
      ALIGN_POT(sizeof(struct dzn_cached_gfx_pipeline_header), alignof(D3D12_INPUT_ELEMENT_DESC)) +
      (sizeof(D3D12_INPUT_ELEMENT_DESC) * vertex_input_count);
   uint32_t stages = 0;

   for (uint32_t i = 0; i < MESA_VULKAN_SHADER_STAGES; i++) {
      if (pipeline->templates.shaders[i].bc) {
         stages |= BITFIELD_BIT(i);
         offset += BLAKE3_KEY_LEN;
      }
   }

   struct vk_pipeline_cache_object *cache_obj =
      dzn_cached_blob_create(cache->base.device, pipeline_hash, NULL, offset);
   if (!cache_obj)
      return;

   struct dzn_cached_blob *cached_blob =
      container_of(cache_obj, struct dzn_cached_blob, base);

   offset = 0;
   struct dzn_cached_gfx_pipeline_header *info =
      (struct dzn_cached_gfx_pipeline_header *)(cached_blob->data);

   info->input_count = vertex_input_count;
   info->stages = stages;
   info->needs_draw_sysvals = pipeline->needs_draw_sysvals;
   info->rast_disabled_from_missing_position = pipeline->rast_disabled_from_missing_position;

   offset = ALIGN_POT(offset + sizeof(*info), alignof(D3D12_INPUT_ELEMENT_DESC));

   D3D12_INPUT_ELEMENT_DESC *inputs =
      (D3D12_INPUT_ELEMENT_DESC *)((uint8_t *)cached_blob->data + offset);
   memcpy(inputs, pipeline->templates.inputs,
          sizeof(*inputs) * vertex_input_count);
   offset += sizeof(*inputs) * vertex_input_count;

   u_foreach_bit(s, stages) {
      uint8_t *dxil_hash = (uint8_t *)cached_blob->data + offset;

      memcpy(dxil_hash, dxil_hashes[s], BLAKE3_KEY_LEN);
      offset += BLAKE3_KEY_LEN;
   }

   cache_obj = vk_pipeline_cache_add_object(cache, cache_obj);
   vk_pipeline_cache_object_unref(cache->base.device, cache_obj);
}

static void
dzn_graphics_pipeline_hash_attribs(D3D12_INPUT_ELEMENT_DESC *attribs,
                                   enum pipe_format *vi_conversions,
                                   uint8_t *result)
{
   blake3_hasher ctx;

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, attribs, sizeof(*attribs) * MAX_VERTEX_GENERIC_ATTRIBS);
   _mesa_blake3_update(&ctx, vi_conversions, sizeof(*vi_conversions) * MAX_VERTEX_GENERIC_ATTRIBS);
   _mesa_blake3_final(&ctx, result);
}

/* A compile of a graphics pipeline's shaders that other threads may be asked for meanwhile: pipelines that differ
 * only in what the shaders do not depend on (a write mask, a render pass) are often created side by side, and a
 * large shader takes seconds. The first thread compiles, the others wait and find the result in their caches.
 */
struct dzn_shared_compile {
   struct list_head link;      /* in the device's running compiles, or in the waiters of the one it waits for */
   struct list_head waiters;
   const uint8_t *hash;
   struct vk_pipeline_cache *cache;
   bool running, ended;
};

/* Whether the calling thread is to compile the pipeline of `compile`'s hash. False once another thread that was
 * compiling it has ended, with the result in `compile`'s cache unless that failed.
 */
static bool
dzn_shared_compile_begin(struct dzn_device *device, struct dzn_shared_compile *compile)
{
   mtx_lock(&device->compiles.lock);
   list_for_each_entry(struct dzn_shared_compile, other, &device->compiles.running, link) {
      if (memcmp(other->hash, compile->hash, BLAKE3_KEY_LEN))
         continue;

      compile->ended = false;
      list_addtail(&compile->link, &other->waiters);
      while (!compile->ended)
         cnd_wait(&device->compiles.ended, &device->compiles.lock);
      mtx_unlock(&device->compiles.lock);
      return false;
   }

   list_inithead(&compile->waiters);
   list_addtail(&compile->link, &device->compiles.running);
   compile->running = true;
   mtx_unlock(&device->compiles.lock);
   return true;
}

/* Ends a compile this thread began: what it added to its cache goes to those of the threads that waited. */
static void
dzn_shared_compile_end(struct dzn_device *device, struct dzn_shared_compile *compile,
                       struct dzn_graphics_pipeline *pipeline, VkResult result,
                       uint32_t vert_input_count, const uint8_t *const *dxil_hashes)
{
   if (!compile->running)
      return;

   mtx_lock(&device->compiles.lock);
   list_del(&compile->link);
   mtx_unlock(&device->compiles.lock);

   /* No thread can join the waiters any more, and those there sleep until `ended`. */
   list_for_each_entry(struct dzn_shared_compile, waiter, &compile->waiters, link) {
      if (result != VK_SUCCESS || waiter->cache == compile->cache)
         continue;
      for (uint32_t stage = 0; stage < MESA_VULKAN_SHADER_STAGES; stage++) {
         if (pipeline->templates.shaders[stage].bc)
            dzn_pipeline_cache_add_dxil_shader(waiter->cache, dxil_hashes[stage], stage,
                                               pipeline->templates.shaders[stage].bc);
      }
      dzn_pipeline_cache_add_gfx_pipeline(pipeline, waiter->cache, vert_input_count, compile->hash, dxil_hashes);
   }

   mtx_lock(&device->compiles.lock);
   list_for_each_entry(struct dzn_shared_compile, waiter, &compile->waiters, link)
      waiter->ended = true;
   cnd_broadcast(&device->compiles.ended);
   mtx_unlock(&device->compiles.lock);
}

static VkResult
dzn_graphics_pipeline_compile_shaders(struct dzn_device *device,
                                      struct dzn_graphics_pipeline *pipeline,
                                      struct vk_pipeline_cache *cache,
                                      const struct dzn_pipeline_layout *layout,
                                      D3D12_PIPELINE_STATE_STREAM_DESC *out,
                                      D3D12_INPUT_ELEMENT_DESC *attribs,
                                      enum pipe_format *vi_conversions,
                                      const VkGraphicsPipelineCreateInfo *info,
                                      const struct dzn_unorm_round *unorm_round)
{
   struct dzn_physical_device *pdev =
      container_of(device->vk.physical, struct dzn_physical_device, vk);
   const VkPipelineViewportStateCreateInfo *vp_info =
      dzn_graphics_pipeline_static_discard(pipeline, info->pRasterizationState) ?
      NULL : info->pViewportState;
   struct {
      const VkPipelineShaderStageCreateInfo *info;
      uint8_t spirv_hash[BLAKE3_KEY_LEN];
      uint8_t dxil_hash[BLAKE3_KEY_LEN];
      uint8_t nir_hash[BLAKE3_KEY_LEN];
      uint8_t link_hashes[2][BLAKE3_KEY_LEN];
   } stages[MESA_VULKAN_SHADER_STAGES] = { 0 };
   const uint8_t *dxil_hashes[MESA_VULKAN_SHADER_STAGES] = { 0 };
   uint8_t attribs_hash[BLAKE3_KEY_LEN];
   uint8_t pipeline_hash[BLAKE3_KEY_LEN];
   struct dzn_shared_compile shared = { .hash = pipeline_hash, .cache = cache };
   uint32_t vert_input_count = 0;
   mesa_shader_stage last_raster_stage = MESA_SHADER_NONE;
   uint32_t active_stage_mask = 0;
   VkResult ret = VK_SUCCESS;

   /* First step: collect stage info in a table indexed by mesa_shader_stage
    * so we can iterate over stages in pipeline order or reverse pipeline
    * order.
    */
   for (uint32_t i = 0; i < info->stageCount; i++) {
      mesa_shader_stage stage =
         vk_to_mesa_shader_stage(info->pStages[i].stage);

      assert((unsigned)stage <= MESA_SHADER_FRAGMENT);

      if ((stage == MESA_SHADER_VERTEX ||
           stage == MESA_SHADER_TESS_EVAL ||
           stage == MESA_SHADER_GEOMETRY) &&
          last_raster_stage < stage)
         last_raster_stage = stage;

      if (stage == MESA_SHADER_FRAGMENT &&
          info->pRasterizationState &&
          (dzn_graphics_pipeline_static_discard(pipeline, info->pRasterizationState) ||
           dzn_graphics_pipeline_static_cull_all(pipeline, info->pRasterizationState))) {
         /* Disable rasterization (AKA leave fragment shader NULL) when
          * front+back culling or discard is set.
          */
         continue;
      }

      stages[(unsigned)stage].info = &info->pStages[i];
      active_stage_mask |= BITFIELD_BIT(stage);
   }

   /* Points of one pixel are D3D12's own */
   if (pipeline->use_gs_for_point_size) {
      nir_shader_compiler_options nir_opts;
      dxil_get_nir_compiler_options(&nir_opts, dzn_get_shader_model(pdev), 16 | 32 | 64, 16 | 32 | 64);
      nir_shader *vs = NULL;
      ret = vk_pipeline_shader_stage_to_nir(&device->vk, pipeline->base.flags, stages[MESA_SHADER_VERTEX].info,
                                            dxil_spirv_nir_get_spirv_options(), &nir_opts, NULL, &vs);
      if (ret != VK_SUCCESS)
         return ret;
      pipeline->use_gs_for_point_size = !dzn_nir_points_are_pixels(vs);
      ralloc_free(vs);
   }

   pipeline->use_gs_for_polygon_mode_point =
      info->pRasterizationState &&
      info->pRasterizationState->polygonMode == VK_POLYGON_MODE_POINT &&
      !(active_stage_mask & (1 << MESA_SHADER_GEOMETRY)) &&
      !pipeline->use_gs_for_point_size;
   const mesa_shader_stage depth_clip_stage = last_raster_stage;
   if (pipeline->use_gs_for_polygon_mode_point || pipeline->use_gs_for_point_size)
      last_raster_stage = MESA_SHADER_GEOMETRY;

   const VkPipelineViewportDepthClipControlCreateInfoEXT *depth_clip = vp_info ?
      vk_find_struct_const(vp_info->pNext, PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT) : NULL;
   const bool depth_clip_negative_one_to_one = depth_clip && depth_clip->negativeOneToOne;

   enum dxil_spirv_yz_flip_mode yz_flip_mode = DXIL_SPIRV_YZ_FLIP_NONE;
   uint16_t y_flip_mask = 0, z_flip_mask = 0;
   bool lower_view_index =
      !pipeline->multiview.native_view_instancing &&
      pipeline->multiview.view_mask > 1;

   if (pipeline->vp.dynamic) {
      yz_flip_mode = DXIL_SPIRV_YZ_FLIP_CONDITIONAL;
   } else if (vp_info) {
      for (uint32_t i = 0; vp_info->pViewports && i < vp_info->viewportCount; i++) {
         if (vp_info->pViewports[i].height > 0)
            y_flip_mask |= BITFIELD_BIT(i);

         if (vp_info->pViewports[i].minDepth > vp_info->pViewports[i].maxDepth)
            z_flip_mask |= BITFIELD_BIT(i);
      }

      if (y_flip_mask && z_flip_mask)
         yz_flip_mode = DXIL_SPIRV_YZ_FLIP_UNCONDITIONAL;
      else if (z_flip_mask)
         yz_flip_mode = DXIL_SPIRV_Z_FLIP_UNCONDITIONAL;
      else if (y_flip_mask)
         yz_flip_mode = DXIL_SPIRV_Y_FLIP_UNCONDITIONAL;
   }

   bool force_sample_rate_shading =
      !dzn_graphics_pipeline_static_discard(pipeline, info->pRasterizationState) &&
      info->pMultisampleState &&
      info->pMultisampleState->sampleShadingEnable;

   if (cache) {
      dzn_graphics_pipeline_hash_attribs(attribs, vi_conversions, attribs_hash);

      blake3_hasher pipeline_hash_ctx;

      _mesa_blake3_init(&pipeline_hash_ctx);
      _mesa_blake3_update(&pipeline_hash_ctx, &device->bindless, sizeof(device->bindless));
      _mesa_blake3_update(&pipeline_hash_ctx, attribs_hash, sizeof(attribs_hash));
      _mesa_blake3_update(&pipeline_hash_ctx, &depth_clip_negative_one_to_one, sizeof(depth_clip_negative_one_to_one));
      _mesa_blake3_update(&pipeline_hash_ctx, &yz_flip_mode, sizeof(yz_flip_mode));
      _mesa_blake3_update(&pipeline_hash_ctx, &y_flip_mask, sizeof(y_flip_mask));
      _mesa_blake3_update(&pipeline_hash_ctx, &z_flip_mask, sizeof(z_flip_mask));
      _mesa_blake3_update(&pipeline_hash_ctx, &force_sample_rate_shading, sizeof(force_sample_rate_shading));
      _mesa_blake3_update(&pipeline_hash_ctx, &lower_view_index, sizeof(lower_view_index));
      _mesa_blake3_update(&pipeline_hash_ctx, &pipeline->use_gs_for_polygon_mode_point, sizeof(pipeline->use_gs_for_polygon_mode_point));
      _mesa_blake3_update(&pipeline_hash_ctx, &pipeline->use_gs_for_point_size, sizeof(pipeline->use_gs_for_point_size));
      _mesa_blake3_update(&pipeline_hash_ctx, unorm_round, sizeof(*unorm_round));

      u_foreach_bit(stage, active_stage_mask) {
         const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *subgroup_size_info =
            (const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *)
            vk_find_struct_const(stages[stage].info->pNext, PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO);
         uint8_t subgroup_size = subgroup_size_info ? subgroup_size_info->requiredSubgroupSize : 0;

         vk_pipeline_hash_shader_stage(pipeline->base.flags, stages[stage].info, NULL, stages[stage].spirv_hash);
         _mesa_blake3_update(&pipeline_hash_ctx, &subgroup_size, sizeof(subgroup_size));
         _mesa_blake3_update(&pipeline_hash_ctx, stages[stage].spirv_hash, sizeof(stages[stage].spirv_hash));
         _mesa_blake3_update(&pipeline_hash_ctx, layout->stages[stage].hash, sizeof(layout->stages[stage].hash));
      }
      _mesa_blake3_final(&pipeline_hash_ctx, pipeline_hash);

      bool cache_hit;
      do {
         ret = dzn_pipeline_cache_lookup_gfx_pipeline(pipeline, cache, pipeline_hash,
                                                      &cache_hit);
         if (ret != VK_SUCCESS)
            return ret;

         if (cache_hit)
            return VK_SUCCESS;
      } while (!dzn_shared_compile_begin(device, &shared));
   }

   /* Second step: get NIR shaders for all stages. */
   nir_shader_compiler_options nir_opts;
   unsigned supported_bit_sizes = (pdev->options4.Native16BitShaderOpsSupported ? 16 : 0) | 32 | 64;
   dxil_get_nir_compiler_options(&nir_opts, dzn_get_shader_model(pdev), supported_bit_sizes, supported_bit_sizes);
   nir_opts.lower_base_vertex = true;
   u_foreach_bit(stage, active_stage_mask) {
      blake3_hasher nir_hash_ctx;

      if (cache) {
         _mesa_blake3_init(&nir_hash_ctx);
         _mesa_blake3_update(&nir_hash_ctx, &device->bindless, sizeof(device->bindless));
         if (stage != MESA_SHADER_FRAGMENT) {
            _mesa_blake3_update(&nir_hash_ctx, &lower_view_index, sizeof(lower_view_index));
            _mesa_blake3_update(&nir_hash_ctx, &force_sample_rate_shading, sizeof(force_sample_rate_shading));
         }
         if (stage == MESA_SHADER_VERTEX) {
            _mesa_blake3_update(&nir_hash_ctx, attribs_hash, sizeof(attribs_hash));
            _mesa_blake3_update(&nir_hash_ctx, &pipeline->use_gs_for_point_size, sizeof(pipeline->use_gs_for_point_size));
         }
         if (stage == depth_clip_stage)
            _mesa_blake3_update(&nir_hash_ctx, &depth_clip_negative_one_to_one, sizeof(depth_clip_negative_one_to_one));
         if (stage == last_raster_stage) {
            _mesa_blake3_update(&nir_hash_ctx, &yz_flip_mode, sizeof(yz_flip_mode));
            _mesa_blake3_update(&nir_hash_ctx, &y_flip_mask, sizeof(y_flip_mask));
            _mesa_blake3_update(&nir_hash_ctx, &z_flip_mask, sizeof(z_flip_mask));
            _mesa_blake3_update(&nir_hash_ctx, &lower_view_index, sizeof(lower_view_index));
         }
         _mesa_blake3_update(&nir_hash_ctx, stages[stage].spirv_hash, sizeof(stages[stage].spirv_hash));
         _mesa_blake3_final(&nir_hash_ctx, stages[stage].nir_hash);
      }

      struct dzn_nir_options options = {
         .depth_clip_negative_one_to_one = stage == depth_clip_stage && depth_clip_negative_one_to_one,
         .yz_flip_mode = stage == last_raster_stage ? yz_flip_mode : DXIL_SPIRV_YZ_FLIP_NONE,
         .y_flip_mask = y_flip_mask,
         .z_flip_mask = z_flip_mask,
         .force_sample_rate_shading = stage == MESA_SHADER_FRAGMENT ? force_sample_rate_shading : false,
         .lower_view_index = lower_view_index,
         .lower_view_index_to_rt_layer = stage == last_raster_stage ? lower_view_index : false,
         .keep_point_size = stage == MESA_SHADER_VERTEX && pipeline->use_gs_for_point_size,
         .vi_conversions = vi_conversions,
         .nir_opts = &nir_opts,
      };

      struct dxil_spirv_metadata metadata = { 0 };
      ret = dzn_pipeline_get_nir_shader(device, layout,
                                        cache, stages[stage].nir_hash,
                                        pipeline->base.flags,
                                        stages[stage].info, stage,
                                        &options, &metadata,
                                        &pipeline->templates.shaders[stage].nir);
      if (ret != VK_SUCCESS)
         goto out;

      if (stage == MESA_SHADER_VERTEX)
         pipeline->needs_draw_sysvals = metadata.needs_draw_sysvals;
   }

   const bool fs_reads_primitive_id =
      (active_stage_mask & BITFIELD_BIT(MESA_SHADER_FRAGMENT)) &&
      (pipeline->templates.shaders[MESA_SHADER_FRAGMENT].nir->info.inputs_read & VARYING_BIT_PRIMITIVE_ID);

   if (pipeline->use_gs_for_polygon_mode_point) {
      /* TODO: Cache */
      struct dzn_nir_point_gs_info gs_info = {
         .primitive_id = fs_reads_primitive_id,
         .cull_mode = info->pRasterizationState->cullMode,
         .front_ccw = info->pRasterizationState->frontFace == VK_FRONT_FACE_COUNTER_CLOCKWISE,
         .depth_bias = info->pRasterizationState->depthBiasEnable,
         .depth_bias_dynamic = pipeline->zsa.dynamic_depth_bias,
         .ds_fmt = pipeline->zsa.ds_fmt,
         .constant_depth_bias = info->pRasterizationState->depthBiasConstantFactor,
         .slope_scaled_depth_bias = info->pRasterizationState->depthBiasSlopeFactor,
         .depth_bias_clamp = info->pRasterizationState->depthBiasClamp,
         .runtime_data_cbv = {
            .register_space = DZN_REGISTER_SPACE_SYSVALS,
            .base_shader_register = 0,
         }
      };
      pipeline->templates.shaders[MESA_SHADER_GEOMETRY].nir =
         dzn_nir_polygon_point_mode_gs(pipeline->templates.shaders[depth_clip_stage].nir,
                                       &gs_info);

      struct dxil_spirv_runtime_conf conf = {
         .runtime_data_cbv = {
            .register_space = DZN_REGISTER_SPACE_SYSVALS,
            .base_shader_register = 0,
         },
         .yz_flip = {
            .mode = yz_flip_mode,
            .y_mask = y_flip_mask,
            .z_mask = z_flip_mask,
         },
      };

      bool requires_runtime_data;
      NIR_PASS(_, pipeline->templates.shaders[MESA_SHADER_GEOMETRY].nir, dxil_spirv_nir_lower_yz_flip,
                 &conf, &requires_runtime_data);
      /* For the flip and a dynamic depth bias, which read it */
      dxil_spirv_nir_add_runtime_data(pipeline->templates.shaders[MESA_SHADER_GEOMETRY].nir, &conf);

      active_stage_mask |= (1 << MESA_SHADER_GEOMETRY);
      memcpy(stages[MESA_SHADER_GEOMETRY].spirv_hash, stages[depth_clip_stage].spirv_hash, BLAKE3_KEY_LEN);

      if ((active_stage_mask & (1 << MESA_SHADER_FRAGMENT)) &&
          BITSET_TEST(pipeline->templates.shaders[MESA_SHADER_FRAGMENT].nir->info.system_values_read, SYSTEM_VALUE_FRONT_FACE))
         NIR_PASS(_, pipeline->templates.shaders[MESA_SHADER_FRAGMENT].nir, dxil_nir_forward_front_face);
   }

   if (pipeline->use_gs_for_point_size) {
      struct dxil_spirv_runtime_conf conf = {
         .runtime_data_cbv = {
            .register_space = DZN_REGISTER_SPACE_SYSVALS,
            .base_shader_register = 0,
         },
         .yz_flip = {
            .mode = yz_flip_mode,
            .y_mask = y_flip_mask,
            .z_mask = z_flip_mask,
         },
      };
      const struct dzn_nir_point_size_gs_info gs_info = {
         .y_flip_dynamic = pipeline->vp.dynamic,
         .primitive_id = fs_reads_primitive_id,
         .y_flip = y_flip_mask & 1,
         .runtime_data_cbv = {
            .register_space = DZN_REGISTER_SPACE_SYSVALS,
            .base_shader_register = 0,
         },
      };
      nir_shader *gs = dzn_nir_point_size_gs(pipeline->templates.shaders[MESA_SHADER_VERTEX].nir, &gs_info);
      pipeline->templates.shaders[MESA_SHADER_GEOMETRY].nir = gs;

      bool requires_runtime_data;
      NIR_PASS(_, gs, dxil_spirv_nir_lower_yz_flip, &conf, &requires_runtime_data);
      dxil_spirv_nir_add_runtime_data(gs, &conf);

      active_stage_mask |= BITFIELD_BIT(MESA_SHADER_GEOMETRY);
      memcpy(stages[MESA_SHADER_GEOMETRY].spirv_hash, stages[MESA_SHADER_VERTEX].spirv_hash, BLAKE3_KEY_LEN);

      /* What the geometry shader is made from, for the key of its DXIL */
      blake3_hasher gs_hash_ctx;
      _mesa_blake3_init(&gs_hash_ctx);
      _mesa_blake3_update(&gs_hash_ctx, "point size", sizeof("point size"));
      _mesa_blake3_update(&gs_hash_ctx, stages[MESA_SHADER_VERTEX].nir_hash, BLAKE3_KEY_LEN);
      _mesa_blake3_update(&gs_hash_ctx, &conf.yz_flip, sizeof(conf.yz_flip));
      _mesa_blake3_update(&gs_hash_ctx, &fs_reads_primitive_id, sizeof(fs_reads_primitive_id));
      _mesa_blake3_final(&gs_hash_ctx, stages[MESA_SHADER_GEOMETRY].nir_hash);
   }

   if (active_stage_mask & BITFIELD_BIT(MESA_SHADER_FRAGMENT)) {
      if (unorm_round->blend_constants)
         dzn_nir_output_blend_constants(pipeline->templates.shaders[MESA_SHADER_FRAGMENT].nir);
      NIR_PASS(_, pipeline->templates.shaders[MESA_SHADER_FRAGMENT].nir, nir_shader_intrinsics_pass,
               dzn_nir_round_unorm_output, nir_metadata_control_flow, (void *)unorm_round);
   }

   /* Third step: link those NIR shaders. We iterate in reverse order
    * so we can eliminate outputs that are never read by the next stage.
    */
   uint32_t link_mask = active_stage_mask;
   while (link_mask != 0) {
      mesa_shader_stage stage = util_last_bit(link_mask) - 1;
      link_mask &= ~BITFIELD_BIT(stage);
      mesa_shader_stage prev_stage = util_last_bit(link_mask) - 1;

      struct dxil_spirv_runtime_conf conf = {
         .runtime_data_cbv = {
            .register_space = DZN_REGISTER_SPACE_SYSVALS,
            .base_shader_register = 0,
      }};

      assert(pipeline->templates.shaders[stage].nir);
      struct dxil_spirv_metadata metadata = { 0 };
      dxil_spirv_nir_link(pipeline->templates.shaders[stage].nir,
                          prev_stage != MESA_SHADER_NONE ?
                          pipeline->templates.shaders[prev_stage].nir : NULL,
                          &conf, &metadata);

      /* What the driver's own geometry shader only passed on for an output that just went is no input of it: the stage
       * before links by its inputs, and the two must agree on their registers.
       */
      if (prev_stage == MESA_SHADER_GEOMETRY &&
          (pipeline->use_gs_for_point_size || pipeline->use_gs_for_polygon_mode_point)) {
         nir_shader *gs = pipeline->templates.shaders[prev_stage].nir;
         NIR_PASS(_, gs, nir_opt_dce);
         NIR_PASS(_, gs, nir_remove_dead_derefs);
         NIR_PASS(_, gs, nir_remove_dead_variables, nir_var_shader_in, NULL);
         nir_shader_gather_info(gs, nir_shader_get_entrypoint(gs));
      }

      if (prev_stage != MESA_SHADER_NONE) {
         memcpy(stages[stage].link_hashes[0], stages[prev_stage].spirv_hash, BLAKE3_KEY_LEN);
         memcpy(stages[prev_stage].link_hashes[1], stages[stage].spirv_hash, BLAKE3_KEY_LEN);
      }
   }

   u_foreach_bit(stage, active_stage_mask) {
      uint8_t bindings_hash[BLAKE3_KEY_LEN];

      NIR_PASS(_, pipeline->templates.shaders[stage].nir, adjust_var_bindings, device, layout,
                 cache ? bindings_hash : NULL);

      if (cache) {
         blake3_hasher dxil_hash_ctx;

         _mesa_blake3_init(&dxil_hash_ctx);
         _mesa_blake3_update(&dxil_hash_ctx, stages[stage].nir_hash, sizeof(stages[stage].nir_hash));
         _mesa_blake3_update(&dxil_hash_ctx, stages[stage].spirv_hash, sizeof(stages[stage].spirv_hash));
         _mesa_blake3_update(&dxil_hash_ctx, stages[stage].link_hashes[0], sizeof(stages[stage].link_hashes[0]));
         _mesa_blake3_update(&dxil_hash_ctx, stages[stage].link_hashes[1], sizeof(stages[stage].link_hashes[1]));
         _mesa_blake3_update(&dxil_hash_ctx, bindings_hash, sizeof(bindings_hash));
         if (stage == MESA_SHADER_FRAGMENT)
            _mesa_blake3_update(&dxil_hash_ctx, unorm_round, sizeof(*unorm_round));
         _mesa_blake3_final(&dxil_hash_ctx, stages[stage].dxil_hash);
         dxil_hashes[stage] = stages[stage].dxil_hash;

         mesa_shader_stage cached_stage;
         D3D12_SHADER_BYTECODE bc;
         ret = dzn_pipeline_cache_lookup_dxil_shader(cache, stages[stage].dxil_hash, &cached_stage, &bc);
         if (ret != VK_SUCCESS)
            goto out;

         if (cached_stage != MESA_SHADER_NONE) {
            assert(cached_stage == stage);
            D3D12_SHADER_BYTECODE *slot =
               dzn_pipeline_get_gfx_shader_slot(out, stage);
            *slot = bc;
            pipeline->templates.shaders[stage].bc = slot;
         }
      }
   }

   if (pipeline->templates.shaders[MESA_SHADER_VERTEX].nir) {
      /* Now, declare one D3D12_INPUT_ELEMENT_DESC per VS input variable, so
       * we can handle location overlaps properly.
       */
      nir_foreach_shader_in_variable(var, pipeline->templates.shaders[MESA_SHADER_VERTEX].nir) {
         assert(var->data.location >= VERT_ATTRIB_GENERIC0);
         unsigned loc = var->data.location - VERT_ATTRIB_GENERIC0;
         assert(vert_input_count < D3D12_VS_INPUT_REGISTER_COUNT);
         assert(loc < MAX_VERTEX_GENERIC_ATTRIBS);

         pipeline->templates.inputs[vert_input_count] = attribs[loc];
         pipeline->templates.inputs[vert_input_count].SemanticIndex = vert_input_count;
         var->data.driver_location = vert_input_count++;
      }

      if (vert_input_count > 0) {
         d3d12_gfx_pipeline_state_stream_new_desc(out, INPUT_LAYOUT, D3D12_INPUT_LAYOUT_DESC, desc);
         desc->pInputElementDescs = pipeline->templates.inputs;
         desc->NumElements = vert_input_count;
      }
   }

   /* Last step: translate NIR shaders into DXIL modules */
   u_foreach_bit(stage, active_stage_mask) {
      mesa_shader_stage prev_stage =
         util_last_bit(active_stage_mask & BITFIELD_MASK(stage)) - 1;
      uint32_t prev_stage_output_clip_size = 0;
      if (stage == MESA_SHADER_FRAGMENT) {
         /* Disable rasterization if the last geometry stage doesn't
          * write the position.
          */
         if (prev_stage == MESA_SHADER_NONE ||
             !(pipeline->templates.shaders[prev_stage].nir->info.outputs_written & VARYING_BIT_POS)) {
            pipeline->rast_disabled_from_missing_position = true;
            /* Clear a cache hit if there was one. */
            if (pipeline->templates.shaders[stage].bc) {
               free((void *)pipeline->templates.shaders[stage].bc->pShaderBytecode);
               *pipeline->templates.shaders[stage].bc = (D3D12_SHADER_BYTECODE){ 0 };
               pipeline->templates.shaders[stage].bc = NULL;
            }
            continue;
         }
      } else if (prev_stage != MESA_SHADER_NONE) {
         prev_stage_output_clip_size = pipeline->templates.shaders[prev_stage].nir->info.clip_distance_array_size;
      }

      /* Cache hit, we can skip the compilation. */
      if (pipeline->templates.shaders[stage].bc)
         continue;

      D3D12_SHADER_BYTECODE *slot =
         dzn_pipeline_get_gfx_shader_slot(out, stage);

      ret = dzn_pipeline_compile_shader(device, pipeline->templates.shaders[stage].nir, prev_stage_output_clip_size, slot);
      if (ret != VK_SUCCESS)
         goto out;

      pipeline->templates.shaders[stage].bc = slot;

      if (cache)
         dzn_pipeline_cache_add_dxil_shader(cache, stages[stage].dxil_hash, stage, slot);
   }

   if (cache)
      dzn_pipeline_cache_add_gfx_pipeline(pipeline, cache, vert_input_count, pipeline_hash,
                                          dxil_hashes);

out:
   dzn_shared_compile_end(device, &shared, pipeline, ret, vert_input_count, dxil_hashes);
   return ret;
}

VkFormat
dzn_graphics_pipeline_patch_vi_format(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_A2R10G10B10_SNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_SSCALED_PACK32:
   case VK_FORMAT_A2R10G10B10_USCALED_PACK32:
   case VK_FORMAT_A2B10G10R10_SNORM_PACK32:
   case VK_FORMAT_A2B10G10R10_SSCALED_PACK32:
   case VK_FORMAT_A2B10G10R10_USCALED_PACK32:
      return VK_FORMAT_R32_UINT;
   case VK_FORMAT_R8G8B8A8_SSCALED:
      return VK_FORMAT_R8G8B8A8_SINT;
   case VK_FORMAT_R8G8B8A8_USCALED:
      return VK_FORMAT_R8G8B8A8_UINT;
   case VK_FORMAT_R16G16B16A16_USCALED:
      return VK_FORMAT_R16G16B16A16_UINT;
   case VK_FORMAT_R16G16B16A16_SSCALED:
      return VK_FORMAT_R16G16B16A16_SINT;
   default:
      return format;
   }
}

static VkResult
dzn_graphics_pipeline_translate_vi(struct dzn_graphics_pipeline *pipeline,
                                   const VkGraphicsPipelineCreateInfo *in,
                                   D3D12_INPUT_ELEMENT_DESC *inputs,
                                   enum pipe_format *vi_conversions)
{
   const VkPipelineVertexInputStateCreateInfo *in_vi =
      in->pVertexInputState;
   const VkPipelineVertexInputDivisorStateCreateInfoEXT *divisors =
      (const VkPipelineVertexInputDivisorStateCreateInfoEXT *)
      vk_find_struct_const(in_vi, PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT);

   if (!in_vi->vertexAttributeDescriptionCount)
      return VK_SUCCESS;

   D3D12_INPUT_CLASSIFICATION slot_class[MAX_VBS];

   pipeline->vb.count = 0;
   for (uint32_t i = 0; i < in_vi->vertexBindingDescriptionCount; i++) {
      const struct VkVertexInputBindingDescription *bdesc =
         &in_vi->pVertexBindingDescriptions[i];

      pipeline->vb.count = MAX2(pipeline->vb.count, bdesc->binding + 1);
      pipeline->vb.strides[bdesc->binding] = bdesc->stride;
      if (bdesc->inputRate == VK_VERTEX_INPUT_RATE_INSTANCE) {
         slot_class[bdesc->binding] = D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
      } else {
         assert(bdesc->inputRate == VK_VERTEX_INPUT_RATE_VERTEX);
         slot_class[bdesc->binding] = D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA;
      }
   }

   for (uint32_t i = 0; i < in_vi->vertexAttributeDescriptionCount; i++) {
      const VkVertexInputAttributeDescription *attr =
         &in_vi->pVertexAttributeDescriptions[i];
      const VkVertexInputBindingDivisorDescriptionEXT *divisor = NULL;

      if (slot_class[attr->binding] == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA &&
          divisors) {
         for (uint32_t d = 0; d < divisors->vertexBindingDivisorCount; d++) {
            if (attr->binding == divisors->pVertexBindingDivisors[d].binding) {
               divisor = &divisors->pVertexBindingDivisors[d];
               break;
            }
         }
      }

      VkFormat patched_format = dzn_graphics_pipeline_patch_vi_format(attr->format);
      if (patched_format != attr->format)
         vi_conversions[attr->location] = vk_format_to_pipe_format(attr->format);

      /* nir_to_dxil() name all vertex inputs as TEXCOORDx */
      inputs[attr->location] = (D3D12_INPUT_ELEMENT_DESC) {
         .SemanticName = "TEXCOORD",
         .Format = dzn_buffer_get_dxgi_format(patched_format),
         .InputSlot = attr->binding,
         .InputSlotClass = slot_class[attr->binding],
         .InstanceDataStepRate =
            divisor ? divisor->divisor :
            slot_class[attr->binding] == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA ? 1 : 0,
         .AlignedByteOffset = attr->offset,
      };
   }

   return VK_SUCCESS;
}

static D3D12_PRIMITIVE_TOPOLOGY_TYPE
to_prim_topology_type(VkPrimitiveTopology in)
{
   switch (in) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      return D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      return D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
   case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
      return D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
   default: UNREACHABLE("Invalid primitive topology");
   }
}

D3D12_PRIMITIVE_TOPOLOGY
dzn_translate_prim_topology(VkPrimitiveTopology in, unsigned patch_control_points,
                            bool support_triangle_fan)
{
   switch (in) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: return D3D_PRIMITIVE_TOPOLOGY_LINELIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: return D3D_PRIMITIVE_TOPOLOGY_LINESTRIP;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY: return D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: return D3D_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: return D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: return D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
   /* Triangle fans are emulated using an intermediate index buffer. */
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: return support_triangle_fan ?
      D3D_PRIMITIVE_TOPOLOGY_TRIANGLEFAN : D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY: return D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY: return D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ;
   case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
      assert(patch_control_points);
      return (D3D12_PRIMITIVE_TOPOLOGY)(D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST + patch_control_points - 1);
   default: UNREACHABLE("Invalid primitive topology");
   }
}

/* The dzn_dynamic_state bit of an extended dynamic state, 0 for another. */
static uint32_t
dzn_extended_dynamic_state_bit(VkDynamicState state)
{
   switch (state) {
   case VK_DYNAMIC_STATE_CULL_MODE: return DZN_DYN_CULL_MODE;
   case VK_DYNAMIC_STATE_FRONT_FACE: return DZN_DYN_FRONT_FACE;
   case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY: return DZN_DYN_TOPOLOGY;
   case VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT: return DZN_DYN_VIEWPORT_COUNT;
   case VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT: return DZN_DYN_SCISSOR_COUNT;
   case VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE: return DZN_DYN_VERTEX_STRIDE;
   case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE: return DZN_DYN_DEPTH_TEST;
   case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE: return DZN_DYN_DEPTH_WRITE;
   case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP: return DZN_DYN_DEPTH_COMPARE;
   case VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE: return DZN_DYN_DEPTH_BOUNDS_TEST;
   case VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE: return DZN_DYN_STENCIL_TEST;
   case VK_DYNAMIC_STATE_STENCIL_OP: return DZN_DYN_STENCIL_OP;
   case VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE: return DZN_DYN_DEPTH_BIAS_ENABLE;
   case VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE: return DZN_DYN_RASTERIZER_DISCARD;
   case VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE: return DZN_DYN_PRIMITIVE_RESTART;
   default: return 0;
   }
}

/* The create info's values of the states a variant rebuilds. */
static void
dzn_graphics_pipeline_record_eds_statics(struct dzn_graphics_pipeline *pipeline,
                                         const VkGraphicsPipelineCreateInfo *in)
{
   const VkPipelineRasterizationStateCreateInfo *rast = in->pRasterizationState;
   const VkPipelineDepthStencilStateCreateInfo *zsa = in->pDepthStencilState;
   const VkPipelineInputAssemblyStateCreateInfo *ia = in->pInputAssemblyState;
   struct dzn_extended_dynamic_state *s = &pipeline->eds.statics;

   const VkPipelineRenderingCreateInfo *ri = vk_get_pipeline_rendering_create_info(in);
   pipeline->eds.has_depth = ri && ri->depthAttachmentFormat != VK_FORMAT_UNDEFINED;
   pipeline->eds.has_stencil = ri && ri->stencilAttachmentFormat != VK_FORMAT_UNDEFINED;

   if (rast) {
      s->cull_mode = rast->cullMode;
      s->front_face = rast->frontFace;
      s->depth_bias = rast->depthBiasEnable;
      s->rasterizer_discard = rast->rasterizerDiscardEnable;
      pipeline->eds.depth_bias_constant = rast->depthBiasConstantFactor;
      pipeline->eds.depth_bias_slope = rast->depthBiasSlopeFactor;
      pipeline->eds.depth_bias_clamp = rast->depthBiasClamp;
   }
   if (ia)
      s->primitive_restart = ia->primitiveRestartEnable;
   if (zsa) {
      s->depth_test = zsa->depthTestEnable;
      s->depth_write = zsa->depthWriteEnable;
      s->depth_compare = zsa->depthCompareOp;
      s->depth_bounds_test = zsa->depthBoundsTestEnable;
      s->stencil_test = zsa->stencilTestEnable;
      s->front[0] = zsa->front.failOp;
      s->front[1] = zsa->front.passOp;
      s->front[2] = zsa->front.depthFailOp;
      s->front[3] = zsa->front.compareOp;
      s->back[0] = zsa->back.failOp;
      s->back[1] = zsa->back.passOp;
      s->back[2] = zsa->back.depthFailOp;
      s->back[3] = zsa->back.compareOp;
   }
}

static VkResult
dzn_graphics_pipeline_translate_ia(struct dzn_device *device,
                                   struct dzn_graphics_pipeline *pipeline,
                                   D3D12_PIPELINE_STATE_STREAM_DESC *out,
                                   const VkGraphicsPipelineCreateInfo *in)
{
   struct dzn_physical_device *pdev =
      container_of(device->vk.physical, struct dzn_physical_device, vk);
   const VkPipelineInputAssemblyStateCreateInfo *in_ia =
      in->pInputAssemblyState;
   bool has_tes = false;
   for (uint32_t i = 0; i < in->stageCount; i++) {
      if (in->pStages[i].stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT ||
          in->pStages[i].stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) {
         has_tes = true;
         break;
      }
   }
   const VkPipelineTessellationStateCreateInfo *in_tes =
      has_tes ? in->pTessellationState : NULL;
   VkResult ret = VK_SUCCESS;

   d3d12_gfx_pipeline_state_stream_new_desc(out, PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE, prim_top_type);
   *prim_top_type = to_prim_topology_type(in_ia->topology);
   pipeline->ia.triangle_fan = in_ia->topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN && !pdev->options15.TriangleFanSupported;
   pipeline->ia.patch_control_points = in_tes ? in_tes->patchControlPoints : 0;
   pipeline->ia.topology =
      dzn_translate_prim_topology(in_ia->topology, pipeline->ia.patch_control_points,
                                  pdev->options15.TriangleFanSupported);

   if (in_ia->primitiveRestartEnable ||
       (pipeline->eds.mask & DZN_DYN_PRIMITIVE_RESTART)) {
      d3d12_gfx_pipeline_state_stream_new_desc(out, IB_STRIP_CUT_VALUE, D3D12_INDEX_BUFFER_STRIP_CUT_VALUE, ib_strip_cut);
      pipeline->templates.desc_offsets.ib_strip_cut =
         (uintptr_t)ib_strip_cut - (uintptr_t)out->pPipelineStateSubobjectStream;
      *ib_strip_cut = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
      ret = dzn_graphics_pipeline_prepare_for_variants(device, pipeline);
   }

   return ret;
}

static D3D12_FILL_MODE
translate_polygon_mode(VkPolygonMode in)
{
   switch (in) {
   case VK_POLYGON_MODE_FILL: return D3D12_FILL_MODE_SOLID;
   case VK_POLYGON_MODE_LINE: return D3D12_FILL_MODE_WIREFRAME;
   case VK_POLYGON_MODE_POINT:
      /* This is handled elsewhere */
      return D3D12_FILL_MODE_SOLID;
   default: UNREACHABLE("Unsupported polygon mode");
   }
}

static D3D12_CULL_MODE
translate_cull_mode(VkCullModeFlags in)
{
   switch (in) {
   case VK_CULL_MODE_NONE: return D3D12_CULL_MODE_NONE;
   case VK_CULL_MODE_FRONT_BIT: return D3D12_CULL_MODE_FRONT;
   case VK_CULL_MODE_BACK_BIT: return D3D12_CULL_MODE_BACK;
   /* Front+back face culling is equivalent to 'rasterization disabled' */
   case VK_CULL_MODE_FRONT_AND_BACK: return D3D12_CULL_MODE_NONE;
   default: UNREACHABLE("Unsupported cull mode");
   }
}

static int32_t
translate_depth_bias(double depth_bias)
{
   if (depth_bias > INT32_MAX)
      return INT32_MAX;
   else if (depth_bias < INT32_MIN)
      return INT32_MIN;

   return depth_bias;
}

/* Whether the pipeline draws points, which a geometry shader is to make quads of */
static bool
dzn_graphics_pipeline_draws_points(const struct dzn_graphics_pipeline *pipeline,
                                   const VkGraphicsPipelineCreateInfo *in)
{
   if (!in->pInputAssemblyState || in->pInputAssemblyState->topology != VK_PRIMITIVE_TOPOLOGY_POINT_LIST ||
       dzn_graphics_pipeline_static_discard(pipeline, in->pRasterizationState))
      return false;

   for (uint32_t i = 0; i < in->stageCount; i++) {
      if (in->pStages[i].stage == VK_SHADER_STAGE_GEOMETRY_BIT)
         return false;
   }
   return true;
}

static void
dzn_graphics_pipeline_translate_rast(struct dzn_device *device,
                                     struct dzn_graphics_pipeline *pipeline,
                                     D3D12_PIPELINE_STATE_STREAM_DESC *out,
                                     const VkGraphicsPipelineCreateInfo *in)
{
   struct dzn_physical_device *pdev = container_of(device->vk.physical, struct dzn_physical_device, vk);
   const VkPipelineRasterizationStateCreateInfo *in_rast =
      in->pRasterizationState;
   const VkPipelineViewportStateCreateInfo *in_vp =
      dzn_graphics_pipeline_static_discard(pipeline, in_rast) ? NULL : in->pViewportState;
   const VkPipelineMultisampleStateCreateInfo *in_ms =
      dzn_graphics_pipeline_static_discard(pipeline, in_rast) ? NULL : in->pMultisampleState;

   if (in_vp) {
      pipeline->vp.count = in_vp->viewportCount;
      if (in_vp->pViewports) {
         for (uint32_t i = 0; in_vp->pViewports && i < in_vp->viewportCount; i++)
            dzn_translate_viewport(&pipeline->vp.desc[i], &in_vp->pViewports[i]);
      }

      pipeline->scissor.count = in_vp->scissorCount;
      if (in_vp->pScissors) {
         for (uint32_t i = 0; i < in_vp->scissorCount; i++)
            dzn_translate_rect(&pipeline->scissor.desc[i], &in_vp->pScissors[i]);
      }
   }

   /* The quads of points are neither culled nor drawn as their edges */
   const D3D12_FILL_MODE fill = pipeline->use_gs_for_point_size ?
      D3D12_FILL_MODE_SOLID : translate_polygon_mode(in_rast->polygonMode);
   const D3D12_CULL_MODE cull = pipeline->use_gs_for_point_size ?
      D3D12_CULL_MODE_NONE : translate_cull_mode(in_rast->cullMode);

   if (pdev->options19.NarrowQuadrilateralLinesSupported) {
      assert(pdev->options16.DynamicDepthBiasSupported);
      d3d12_gfx_pipeline_state_stream_new_desc(out, RASTERIZER2, D3D12_RASTERIZER_DESC2, desc);
      pipeline->templates.desc_offsets.rast =
         (uintptr_t)desc - (uintptr_t)out->pPipelineStateSubobjectStream;
      desc->DepthClipEnable = !in_rast->depthClampEnable;
      desc->FillMode = fill;
      desc->CullMode = cull;
      desc->FrontCounterClockwise =
         in_rast->frontFace == VK_FRONT_FACE_COUNTER_CLOCKWISE;
      if (in_rast->depthBiasEnable) {
         desc->DepthBias = in_rast->depthBiasConstantFactor;
         desc->SlopeScaledDepthBias = in_rast->depthBiasSlopeFactor;
         desc->DepthBiasClamp = in_rast->depthBiasClamp;
      }
      /* Without strictLines, Vulkan leaves a single-sampled line's rasterization to the driver. Aliased lines take the
       * pixels whose diamond they exit, one a step whatever they start at; the narrow quadrilateral of a horizontal
       * line between two rows of pixels covers the centers of neither on Intel's GPUs, and nothing is drawn.
       */
      desc->LineRasterizationMode = in_ms && in_ms->rasterizationSamples > 1 ?
         D3D12_LINE_RASTERIZATION_MODE_QUADRILATERAL_NARROW : D3D12_LINE_RASTERIZATION_MODE_ALIASED;
   } else {
      static_assert(sizeof(D3D12_RASTERIZER_DESC) == sizeof(D3D12_RASTERIZER_DESC1), "Casting between these");
      D3D12_PIPELINE_STATE_SUBOBJECT_TYPE rast_type = pdev->options16.DynamicDepthBiasSupported ?
         D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1 :
         D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER;
      d3d12_pipeline_state_stream_new_desc(out, MAX_GFX_PIPELINE_STATE_STREAM_SIZE, rast_type, D3D12_RASTERIZER_DESC, desc);
      pipeline->templates.desc_offsets.rast =
         (uintptr_t)desc - (uintptr_t)out->pPipelineStateSubobjectStream;
      desc->DepthClipEnable = !in_rast->depthClampEnable;
      desc->FillMode = fill;
      desc->CullMode = cull;
      desc->FrontCounterClockwise =
         in_rast->frontFace == VK_FRONT_FACE_COUNTER_CLOCKWISE;
      if (in_rast->depthBiasEnable) {
         if (rast_type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1)
            ((D3D12_RASTERIZER_DESC1 *)desc)->DepthBias = in_rast->depthBiasConstantFactor;
         else
            desc->DepthBias = translate_depth_bias(in_rast->depthBiasConstantFactor);
         desc->SlopeScaledDepthBias = in_rast->depthBiasSlopeFactor;
         desc->DepthBiasClamp = in_rast->depthBiasClamp;
      }

      /* The Vulkan conformance tests use different reference rasterizers for single-sampled
       * and multi-sampled lines. The single-sampled lines can be bresenham lines, but multi-
       * sampled need to be quadrilateral lines. This still isn't *quite* sufficient, because
       * D3D only supports a line width of 1.4 (per spec), but Vulkan requires us to support
       * 1.0 (and without claiming wide lines, that's all we can support).
       */
      if (in_ms && in_ms->rasterizationSamples > 1)
         desc->MultisampleEnable = true;
   }

   assert(in_rast->lineWidth == 1.0f);
}

static void
dzn_graphics_pipeline_translate_ms(struct dzn_graphics_pipeline *pipeline,
                                   D3D12_PIPELINE_STATE_STREAM_DESC *out,
                                   const VkGraphicsPipelineCreateInfo *in)
{
   const VkPipelineRasterizationStateCreateInfo *in_rast =
      in->pRasterizationState;
   const VkPipelineMultisampleStateCreateInfo *in_ms =
      dzn_graphics_pipeline_static_discard(pipeline, in_rast) ? NULL : in->pMultisampleState;

   if (!in_ms)
      return;

   /* TODO: minSampleShading (use VRS), alphaToOneEnable */
   d3d12_gfx_pipeline_state_stream_new_desc(out, SAMPLE_DESC, DXGI_SAMPLE_DESC, desc);
   desc->Count = in_ms ? in_ms->rasterizationSamples : 1;
   desc->Quality = 0;

   if (!in_ms->pSampleMask)
      return;

   d3d12_gfx_pipeline_state_stream_new_desc(out, SAMPLE_MASK, UINT, mask);
   *mask = *in_ms->pSampleMask;
}

static D3D12_STENCIL_OP
translate_stencil_op(VkStencilOp in)
{
   switch (in) {
   case VK_STENCIL_OP_KEEP: return D3D12_STENCIL_OP_KEEP;
   case VK_STENCIL_OP_ZERO: return D3D12_STENCIL_OP_ZERO;
   case VK_STENCIL_OP_REPLACE: return D3D12_STENCIL_OP_REPLACE;
   case VK_STENCIL_OP_INCREMENT_AND_CLAMP: return D3D12_STENCIL_OP_INCR_SAT;
   case VK_STENCIL_OP_DECREMENT_AND_CLAMP: return D3D12_STENCIL_OP_DECR_SAT;
   case VK_STENCIL_OP_INCREMENT_AND_WRAP: return D3D12_STENCIL_OP_INCR;
   case VK_STENCIL_OP_DECREMENT_AND_WRAP: return D3D12_STENCIL_OP_DECR;
   case VK_STENCIL_OP_INVERT: return D3D12_STENCIL_OP_INVERT;
   default: UNREACHABLE("Invalid stencil op");
   }
}

static void
translate_stencil_test(struct dzn_graphics_pipeline *pipeline,
                       D3D12_DEPTH_STENCIL_DESC2 *out,
                       const VkGraphicsPipelineCreateInfo *in)
{
   const VkPipelineDepthStencilStateCreateInfo *in_zsa =
      in->pDepthStencilState;

   bool front_test_uses_ref =
      !(in->pRasterizationState->cullMode & VK_CULL_MODE_FRONT_BIT) &&
      in_zsa->front.compareOp != VK_COMPARE_OP_NEVER &&
      in_zsa->front.compareOp != VK_COMPARE_OP_ALWAYS &&
      (pipeline->zsa.stencil_test.dynamic_compare_mask ||
       in_zsa->front.compareMask != 0);
   bool back_test_uses_ref =
      !(in->pRasterizationState->cullMode & VK_CULL_MODE_BACK_BIT) &&
      in_zsa->back.compareOp != VK_COMPARE_OP_NEVER &&
      in_zsa->back.compareOp != VK_COMPARE_OP_ALWAYS &&
      (pipeline->zsa.stencil_test.dynamic_compare_mask ||
       in_zsa->back.compareMask != 0);

   if (front_test_uses_ref && pipeline->zsa.stencil_test.dynamic_compare_mask)
      pipeline->zsa.stencil_test.front.compare_mask = UINT32_MAX;
   else if (front_test_uses_ref)
      pipeline->zsa.stencil_test.front.compare_mask = in_zsa->front.compareMask;
   else
      pipeline->zsa.stencil_test.front.compare_mask = 0;

   if (back_test_uses_ref && pipeline->zsa.stencil_test.dynamic_compare_mask)
      pipeline->zsa.stencil_test.back.compare_mask = UINT32_MAX;
   else if (back_test_uses_ref)
      pipeline->zsa.stencil_test.back.compare_mask = in_zsa->back.compareMask;
   else
      pipeline->zsa.stencil_test.back.compare_mask = 0;

   bool depth_test = out->DepthEnable && in_zsa->depthTestEnable;
   bool back_wr_uses_ref =
      !(in->pRasterizationState->cullMode & VK_CULL_MODE_BACK_BIT) &&
      ((in_zsa->back.compareOp != VK_COMPARE_OP_ALWAYS &&
        in_zsa->back.failOp == VK_STENCIL_OP_REPLACE) ||
       (in_zsa->back.compareOp != VK_COMPARE_OP_NEVER &&
        (!depth_test || in_zsa->depthCompareOp != VK_COMPARE_OP_NEVER) &&
        in_zsa->back.passOp == VK_STENCIL_OP_REPLACE) ||
       (depth_test &&
        in_zsa->depthCompareOp != VK_COMPARE_OP_ALWAYS &&
        in_zsa->back.depthFailOp == VK_STENCIL_OP_REPLACE));
   bool front_wr_uses_ref =
      !(in->pRasterizationState->cullMode & VK_CULL_MODE_FRONT_BIT) &&
      ((in_zsa->front.compareOp != VK_COMPARE_OP_ALWAYS &&
        in_zsa->front.failOp == VK_STENCIL_OP_REPLACE) ||
       (in_zsa->front.compareOp != VK_COMPARE_OP_NEVER &&
        (!depth_test || in_zsa->depthCompareOp != VK_COMPARE_OP_NEVER) &&
        in_zsa->front.passOp == VK_STENCIL_OP_REPLACE) ||
       (depth_test &&
        in_zsa->depthCompareOp != VK_COMPARE_OP_ALWAYS &&
        in_zsa->front.depthFailOp == VK_STENCIL_OP_REPLACE));

   pipeline->zsa.stencil_test.front.write_mask =
      (pipeline->zsa.stencil_test.dynamic_write_mask ||
       (in->pRasterizationState->cullMode & VK_CULL_MODE_FRONT_BIT)) ?
      0 : in_zsa->front.writeMask;
   pipeline->zsa.stencil_test.back.write_mask =
      (pipeline->zsa.stencil_test.dynamic_write_mask ||
       (in->pRasterizationState->cullMode & VK_CULL_MODE_BACK_BIT)) ?
      0 : in_zsa->back.writeMask;

   pipeline->zsa.stencil_test.front.uses_ref = front_test_uses_ref || front_wr_uses_ref;
   pipeline->zsa.stencil_test.back.uses_ref = back_test_uses_ref || back_wr_uses_ref;

   pipeline->zsa.stencil_test.front.ref =
      pipeline->zsa.stencil_test.dynamic_ref ? 0 : in_zsa->front.reference;
   pipeline->zsa.stencil_test.back.ref =
      pipeline->zsa.stencil_test.dynamic_ref ? 0 : in_zsa->back.reference;

   out->FrontFace.StencilReadMask = pipeline->zsa.stencil_test.front.compare_mask;
   out->BackFace.StencilReadMask = pipeline->zsa.stencil_test.back.compare_mask;
   out->FrontFace.StencilWriteMask = pipeline->zsa.stencil_test.front.write_mask;
   out->BackFace.StencilWriteMask = pipeline->zsa.stencil_test.back.write_mask;
}

static void
dzn_graphics_pipeline_translate_zsa(struct dzn_device *device,
                                    struct dzn_graphics_pipeline *pipeline,
                                    D3D12_PIPELINE_STATE_STREAM_DESC *out,
                                    const VkGraphicsPipelineCreateInfo *in)
{
   struct dzn_physical_device *pdev =
      container_of(device->vk.physical, struct dzn_physical_device, vk);

   const VkPipelineRasterizationStateCreateInfo *in_rast =
      in->pRasterizationState;
   const VkPipelineDepthStencilStateCreateInfo *in_zsa =
      dzn_graphics_pipeline_static_discard(pipeline, in_rast) ? NULL : in->pDepthStencilState;

   if (!in_zsa ||
       dzn_graphics_pipeline_static_cull_all(pipeline, in_rast)) {
      /* Ensure depth is disabled if the rasterizer should be disabled / everything culled */
      if (pdev->options14.IndependentFrontAndBackStencilRefMaskSupported) {
         d3d12_gfx_pipeline_state_stream_new_desc(out, DEPTH_STENCIL2, D3D12_DEPTH_STENCIL_DESC2, stream_desc);
         pipeline->templates.desc_offsets.ds = (uintptr_t)stream_desc - (uintptr_t)out->pPipelineStateSubobjectStream;
         memset(stream_desc, 0, sizeof(*stream_desc));
      } else {
         d3d12_gfx_pipeline_state_stream_new_desc(out, DEPTH_STENCIL1, D3D12_DEPTH_STENCIL_DESC1, stream_desc);
         pipeline->templates.desc_offsets.ds = (uintptr_t)stream_desc - (uintptr_t)out->pPipelineStateSubobjectStream;
         memset(stream_desc, 0, sizeof(*stream_desc));
      }
      return;
   }

   D3D12_DEPTH_STENCIL_DESC2 desc;
   memset(&desc, 0, sizeof(desc));

   const VkPipelineRenderingCreateInfo *ri =
      vk_get_pipeline_rendering_create_info(in);
   bool has_depth = ri && ri->depthAttachmentFormat != VK_FORMAT_UNDEFINED;
   bool has_stencil = ri && ri->stencilAttachmentFormat != VK_FORMAT_UNDEFINED;

   desc.DepthEnable = has_depth &&
      (in_zsa->depthTestEnable || in_zsa->depthBoundsTestEnable);
   if (desc.DepthEnable) {
      desc.DepthWriteMask =
         (in_zsa->depthTestEnable && in_zsa->depthWriteEnable) ?
         D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
      desc.DepthFunc =
         in_zsa->depthTestEnable ?
         dzn_translate_compare_op(in_zsa->depthCompareOp) :
         D3D12_COMPARISON_FUNC_ALWAYS;
   }
   desc.DepthBoundsTestEnable = has_depth && in_zsa->depthBoundsTestEnable;
   if (desc.DepthBoundsTestEnable) {
      pipeline->zsa.depth_bounds.enable = true;
      pipeline->zsa.depth_bounds.min = in_zsa->minDepthBounds;
      pipeline->zsa.depth_bounds.max = in_zsa->maxDepthBounds;
   }
   desc.StencilEnable = has_stencil && in_zsa->stencilTestEnable;
   const uint32_t stencil_dynamic =
      DZN_DYN_STENCIL_TEST | DZN_DYN_STENCIL_OP | DZN_DYN_CULL_MODE |
      DZN_DYN_DEPTH_TEST | DZN_DYN_DEPTH_COMPARE;
   if (desc.StencilEnable || (has_stencil && (pipeline->eds.mask & stencil_dynamic))) {
      desc.FrontFace.StencilFailOp = translate_stencil_op(in_zsa->front.failOp);
      desc.FrontFace.StencilDepthFailOp = translate_stencil_op(in_zsa->front.depthFailOp);
      desc.FrontFace.StencilPassOp = translate_stencil_op(in_zsa->front.passOp);
      desc.FrontFace.StencilFunc = dzn_translate_compare_op(in_zsa->front.compareOp);
      desc.BackFace.StencilFailOp = translate_stencil_op(in_zsa->back.failOp);
      desc.BackFace.StencilDepthFailOp = translate_stencil_op(in_zsa->back.depthFailOp);
      desc.BackFace.StencilPassOp = translate_stencil_op(in_zsa->back.passOp);
      desc.BackFace.StencilFunc = dzn_translate_compare_op(in_zsa->back.compareOp);

      pipeline->zsa.stencil_test.enable = true;

      translate_stencil_test(pipeline, &desc, in);
      if (pipeline->eds.mask & stencil_dynamic) {
         if (!pipeline->zsa.stencil_test.dynamic_compare_mask) {
            pipeline->zsa.stencil_test.front.compare_mask = in_zsa->front.compareMask;
            pipeline->zsa.stencil_test.back.compare_mask = in_zsa->back.compareMask;
         }
         if (!pipeline->zsa.stencil_test.dynamic_write_mask) {
            pipeline->zsa.stencil_test.front.write_mask = in_zsa->front.writeMask;
            pipeline->zsa.stencil_test.back.write_mask = in_zsa->back.writeMask;
         }
         pipeline->zsa.stencil_test.front.uses_ref = true;
         pipeline->zsa.stencil_test.back.uses_ref = true;
         desc.FrontFace.StencilReadMask = pipeline->zsa.stencil_test.front.compare_mask;
         desc.BackFace.StencilReadMask = pipeline->zsa.stencil_test.back.compare_mask;
         desc.FrontFace.StencilWriteMask = pipeline->zsa.stencil_test.front.write_mask;
         desc.BackFace.StencilWriteMask = pipeline->zsa.stencil_test.back.write_mask;
      }
   }

   if (pdev->options14.IndependentFrontAndBackStencilRefMaskSupported) {
      d3d12_gfx_pipeline_state_stream_new_desc(out, DEPTH_STENCIL2, D3D12_DEPTH_STENCIL_DESC2, stream_desc);
      pipeline->templates.desc_offsets.ds =
         (uintptr_t)stream_desc - (uintptr_t)out->pPipelineStateSubobjectStream;
      *stream_desc = desc;
   } else {
      d3d12_gfx_pipeline_state_stream_new_desc(out, DEPTH_STENCIL1, D3D12_DEPTH_STENCIL_DESC1, stream_desc);
      pipeline->templates.desc_offsets.ds =
         (uintptr_t)stream_desc - (uintptr_t)out->pPipelineStateSubobjectStream;

      stream_desc->DepthEnable = desc.DepthEnable;
      stream_desc->DepthWriteMask = desc.DepthWriteMask;
      stream_desc->DepthFunc = desc.DepthFunc;
      stream_desc->DepthBoundsTestEnable = desc.DepthBoundsTestEnable;
      stream_desc->StencilEnable = desc.StencilEnable;
      stream_desc->FrontFace.StencilFailOp = desc.FrontFace.StencilFailOp;
      stream_desc->FrontFace.StencilDepthFailOp = desc.FrontFace.StencilDepthFailOp;
      stream_desc->FrontFace.StencilPassOp = desc.FrontFace.StencilPassOp;
      stream_desc->FrontFace.StencilFunc = desc.FrontFace.StencilFunc;
      stream_desc->BackFace.StencilFailOp = desc.BackFace.StencilFailOp;
      stream_desc->BackFace.StencilDepthFailOp = desc.BackFace.StencilDepthFailOp;
      stream_desc->BackFace.StencilPassOp = desc.BackFace.StencilPassOp;
      stream_desc->BackFace.StencilFunc = desc.BackFace.StencilFunc;

      /* No support for independent front/back, just pick front (if set, else back) */
      stream_desc->StencilReadMask = desc.FrontFace.StencilReadMask ? desc.FrontFace.StencilReadMask : desc.BackFace.StencilReadMask;
      stream_desc->StencilWriteMask = desc.FrontFace.StencilWriteMask ? desc.FrontFace.StencilWriteMask : desc.BackFace.StencilWriteMask;
   }
}

static D3D12_BLEND
translate_blend_factor(VkBlendFactor in, bool is_alpha, bool support_alpha_blend_factor)
{
   switch (in) {
   case VK_BLEND_FACTOR_ZERO: return D3D12_BLEND_ZERO;
   case VK_BLEND_FACTOR_ONE: return D3D12_BLEND_ONE;
   case VK_BLEND_FACTOR_SRC_COLOR:
      return is_alpha ? D3D12_BLEND_SRC_ALPHA : D3D12_BLEND_SRC_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR:
      return is_alpha ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_INV_SRC_COLOR;
   case VK_BLEND_FACTOR_DST_COLOR:
      return is_alpha ? D3D12_BLEND_DEST_ALPHA : D3D12_BLEND_DEST_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR:
      return is_alpha ? D3D12_BLEND_INV_DEST_ALPHA : D3D12_BLEND_INV_DEST_COLOR;
   case VK_BLEND_FACTOR_SRC_ALPHA: return D3D12_BLEND_SRC_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: return D3D12_BLEND_INV_SRC_ALPHA;
   case VK_BLEND_FACTOR_DST_ALPHA: return D3D12_BLEND_DEST_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: return D3D12_BLEND_INV_DEST_ALPHA;
   case VK_BLEND_FACTOR_CONSTANT_COLOR:
      return is_alpha && support_alpha_blend_factor ? D3D12_BLEND_ALPHA_FACTOR : D3D12_BLEND_BLEND_FACTOR;
   case VK_BLEND_FACTOR_CONSTANT_ALPHA:
      return support_alpha_blend_factor ? D3D12_BLEND_ALPHA_FACTOR : D3D12_BLEND_BLEND_FACTOR;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR:
      return is_alpha && support_alpha_blend_factor ? D3D12_BLEND_INV_ALPHA_FACTOR : D3D12_BLEND_INV_BLEND_FACTOR;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA:
      return support_alpha_blend_factor ? D3D12_BLEND_INV_ALPHA_FACTOR : D3D12_BLEND_INV_BLEND_FACTOR;
   case VK_BLEND_FACTOR_SRC1_COLOR:
      return is_alpha ? D3D12_BLEND_SRC1_ALPHA : D3D12_BLEND_SRC1_COLOR;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR:
      return is_alpha ? D3D12_BLEND_INV_SRC1_ALPHA : D3D12_BLEND_INV_SRC1_COLOR;
   case VK_BLEND_FACTOR_SRC1_ALPHA: return D3D12_BLEND_SRC1_ALPHA;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA: return D3D12_BLEND_INV_SRC1_ALPHA;
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE: return D3D12_BLEND_SRC_ALPHA_SAT;
   default: UNREACHABLE("Invalid blend factor");
   }
}

static D3D12_BLEND_OP
translate_blend_op(VkBlendOp in)
{
   switch (in) {
   case VK_BLEND_OP_ADD: return D3D12_BLEND_OP_ADD;
   case VK_BLEND_OP_SUBTRACT: return D3D12_BLEND_OP_SUBTRACT;
   case VK_BLEND_OP_REVERSE_SUBTRACT: return D3D12_BLEND_OP_REV_SUBTRACT;
   case VK_BLEND_OP_MIN: return D3D12_BLEND_OP_MIN;
   case VK_BLEND_OP_MAX: return D3D12_BLEND_OP_MAX;
   default: UNREACHABLE("Invalid blend op");
   }
}

static D3D12_LOGIC_OP
translate_logic_op(VkLogicOp in)
{
   switch (in) {
   case VK_LOGIC_OP_CLEAR: return D3D12_LOGIC_OP_CLEAR;
   case VK_LOGIC_OP_AND: return D3D12_LOGIC_OP_AND;
   case VK_LOGIC_OP_AND_REVERSE: return D3D12_LOGIC_OP_AND_REVERSE;
   case VK_LOGIC_OP_COPY: return D3D12_LOGIC_OP_COPY;
   case VK_LOGIC_OP_AND_INVERTED: return D3D12_LOGIC_OP_AND_INVERTED;
   case VK_LOGIC_OP_NO_OP: return D3D12_LOGIC_OP_NOOP;
   case VK_LOGIC_OP_XOR: return D3D12_LOGIC_OP_XOR;
   case VK_LOGIC_OP_OR: return D3D12_LOGIC_OP_OR;
   case VK_LOGIC_OP_NOR: return D3D12_LOGIC_OP_NOR;
   case VK_LOGIC_OP_EQUIVALENT: return D3D12_LOGIC_OP_EQUIV;
   case VK_LOGIC_OP_INVERT: return D3D12_LOGIC_OP_INVERT;
   case VK_LOGIC_OP_OR_REVERSE: return D3D12_LOGIC_OP_OR_REVERSE;
   case VK_LOGIC_OP_COPY_INVERTED: return D3D12_LOGIC_OP_COPY_INVERTED;
   case VK_LOGIC_OP_OR_INVERTED: return D3D12_LOGIC_OP_OR_INVERTED;
   case VK_LOGIC_OP_NAND: return D3D12_LOGIC_OP_NAND;
   case VK_LOGIC_OP_SET: return D3D12_LOGIC_OP_SET;
   default: UNREACHABLE("Invalid logic op");
   }
}

static void
dzn_graphics_pipeline_translate_blend(struct dzn_graphics_pipeline *pipeline,
                                      D3D12_PIPELINE_STATE_STREAM_DESC *out,
                                      const VkGraphicsPipelineCreateInfo *in,
                                      const VkFormat *vk_fmts,
                                      const DXGI_FORMAT *rt_fmts,
                                      uint32_t rt_count)
{
   const VkPipelineRasterizationStateCreateInfo *in_rast =
      in->pRasterizationState;
   const VkPipelineColorBlendStateCreateInfo *in_blend =
      dzn_graphics_pipeline_static_discard(pipeline, in_rast) ? NULL : in->pColorBlendState;
   const VkPipelineMultisampleStateCreateInfo *in_ms =
      dzn_graphics_pipeline_static_discard(pipeline, in_rast) ? NULL : in->pMultisampleState;

   if (!in_blend || !in_ms)
      return;

   struct dzn_device *device =
      container_of(pipeline->base.base.device, struct dzn_device, vk);
   struct dzn_physical_device *pdev =
      container_of(device->vk.physical, struct dzn_physical_device, vk);
   bool support_alpha_blend_factor = pdev->options13.AlphaBlendFactorSupported;

   /* Culled both ways, the pipeline has no fragment shader (dzn_graphics_pipeline_compile_shaders()) */
   pipeline->blend.constants_by_shader = !dzn_graphics_pipeline_static_cull_all(pipeline, in_rast) &&
                                         dzn_blend_constants_by_shader(pdev, in, vk_fmts, rt_count);

   d3d12_gfx_pipeline_state_stream_new_desc(out, BLEND, D3D12_BLEND_DESC, desc);
   D3D12_LOGIC_OP logicop =
      in_blend->logicOpEnable ?
      translate_logic_op(in_blend->logicOp) : D3D12_LOGIC_OP_NOOP;
   desc->AlphaToCoverageEnable = in_ms->alphaToCoverageEnable;
   memcpy(pipeline->blend.constants, in_blend->blendConstants,
          sizeof(pipeline->blend.constants));

   for (uint32_t i = 0; i < in_blend->attachmentCount; i++) {
      VkPipelineColorBlendAttachmentState factors = in_blend->pAttachments[i];
      if (pipeline->blend.constants_by_shader) {
         factors.srcColorBlendFactor = blend_constant_to_second_source(factors.srcColorBlendFactor);
         factors.dstColorBlendFactor = blend_constant_to_second_source(factors.dstColorBlendFactor);
         factors.srcAlphaBlendFactor = blend_constant_to_second_source(factors.srcAlphaBlendFactor);
         factors.dstAlphaBlendFactor = blend_constant_to_second_source(factors.dstAlphaBlendFactor);
      }

      bool is_r9g9b9e5 =
         i < rt_count && rt_fmts[i] == DXGI_FORMAT_R9G9B9E5_SHAREDEXP;
      bool r9g9b9e5_disable_write =
         is_r9g9b9e5 &&
         !(in_blend->pAttachments[i].colorWriteMask &
           (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT));

      /* D3D12 requires RenderTargetWriteMask == ALL for R9G9B9E5_SHAREDEXP
       * (for the shared exponent); emulate RGB-masked writes (0x0/0x8 per
       * VUID-VkGraphicsPipelineCreateInfo-None-09043) via 0*src + 1*dst blend.
       */
      desc->RenderTarget[i].BlendEnable =
         r9g9b9e5_disable_write || in_blend->pAttachments[i].blendEnable;
      desc->RenderTarget[i].RenderTargetWriteMask =
         is_r9g9b9e5 ? D3D12_COLOR_WRITE_ENABLE_ALL :
         in_blend->pAttachments[i].colorWriteMask;
      if (i < rt_count && dzn_format_exchanges_red_blue(vk_fmts[i])) {
         const VkColorComponentFlags mask = in_blend->pAttachments[i].colorWriteMask;
         desc->RenderTarget[i].RenderTargetWriteMask =
            (mask & (VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_A_BIT)) |
            (mask & VK_COLOR_COMPONENT_R_BIT ? D3D12_COLOR_WRITE_ENABLE_BLUE : 0) |
            (mask & VK_COLOR_COMPONENT_B_BIT ? D3D12_COLOR_WRITE_ENABLE_RED : 0);
         /* One set of constants for all attachments: that of an exchanged one wins */
         pipeline->blend.exchange_red_blue |= in_blend->pAttachments[i].blendEnable;
      }

      if (r9g9b9e5_disable_write) {
         desc->RenderTarget[i].SrcBlend = D3D12_BLEND_ZERO;
         desc->RenderTarget[i].DestBlend = D3D12_BLEND_ONE;
         desc->RenderTarget[i].BlendOp = D3D12_BLEND_OP_ADD;
         desc->RenderTarget[i].SrcBlendAlpha = D3D12_BLEND_ZERO;
         desc->RenderTarget[i].DestBlendAlpha = D3D12_BLEND_ONE;
         desc->RenderTarget[i].BlendOpAlpha = D3D12_BLEND_OP_ADD;
      } else if (in_blend->logicOpEnable) {
         desc->RenderTarget[i].LogicOpEnable = true;
         desc->RenderTarget[i].LogicOp = logicop;
      } else {
         desc->RenderTarget[i].SrcBlend =
            translate_blend_factor(factors.srcColorBlendFactor, false, support_alpha_blend_factor);
         desc->RenderTarget[i].DestBlend =
            translate_blend_factor(factors.dstColorBlendFactor, false, support_alpha_blend_factor);
         desc->RenderTarget[i].BlendOp =
            translate_blend_op(in_blend->pAttachments[i].colorBlendOp);
         desc->RenderTarget[i].SrcBlendAlpha =
            translate_blend_factor(factors.srcAlphaBlendFactor, true, support_alpha_blend_factor);
         desc->RenderTarget[i].DestBlendAlpha =
            translate_blend_factor(factors.dstAlphaBlendFactor, true, support_alpha_blend_factor);
         desc->RenderTarget[i].BlendOpAlpha =
            translate_blend_op(in_blend->pAttachments[i].alphaBlendOp);
      }

      if (i > 0 &&
          memcmp(&desc->RenderTarget[i - 1], &desc->RenderTarget[i],
                 sizeof(desc->RenderTarget[i])) != 0)
         desc->IndependentBlendEnable = true;
   }
}


static void
dzn_pipeline_init(struct dzn_pipeline *pipeline,
                  struct dzn_device *device,
                  VkPipelineBindPoint type,
                  VkPipelineCreateFlags2KHR flags,
                  struct dzn_pipeline_layout *layout,
                  D3D12_PIPELINE_STATE_STREAM_DESC *stream_desc)
{
   pipeline->type = type;
   pipeline->flags = flags;
   pipeline->root.sets_param_count = layout->root.sets_param_count;
   pipeline->root.sysval_cbv_param_idx = layout->root.sysval_cbv_param_idx;
   pipeline->root.push_constant_cbv_param_idx = layout->root.push_constant_cbv_param_idx;
   pipeline->root.push_constant_size = layout->root.push_constant_size;
   pipeline->root.dynamic_buffer_bindless_param_idx = layout->root.dynamic_buffer_bindless_param_idx;
   STATIC_ASSERT(sizeof(pipeline->root.type) == sizeof(layout->root.type));
   memcpy(pipeline->root.type, layout->root.type, sizeof(pipeline->root.type));
   pipeline->root.sig = layout->root.sig;
   ID3D12RootSignature_AddRef(pipeline->root.sig);
   memcpy(pipeline->root.sig_hash, layout->root.sig_hash, sizeof(pipeline->root.sig_hash));

   STATIC_ASSERT(sizeof(layout->desc_count) == sizeof(pipeline->desc_count));
   memcpy(pipeline->desc_count, layout->desc_count, sizeof(pipeline->desc_count));

   STATIC_ASSERT(sizeof(layout->sets) == sizeof(pipeline->sets));
   memcpy(pipeline->sets, layout->sets, sizeof(pipeline->sets));
   pipeline->set_count = layout->set_count;
   pipeline->dynamic_buffer_count = layout->dynamic_buffer_count;
   vk_object_base_init(&device->vk, &pipeline->base, VK_OBJECT_TYPE_PIPELINE);

   ASSERTED uint32_t max_streamsz =
      type == VK_PIPELINE_BIND_POINT_GRAPHICS ?
      MAX_GFX_PIPELINE_STATE_STREAM_SIZE :
      MAX_COMPUTE_PIPELINE_STATE_STREAM_SIZE;

   d3d12_pipeline_state_stream_new_desc_abbrev(stream_desc, max_streamsz, ROOT_SIGNATURE,
                                               ID3D12RootSignature *, root_sig);
   *root_sig = pipeline->root.sig;
}

static void
dzn_pipeline_finish(struct dzn_pipeline *pipeline)
{
   if (pipeline->state)
      ID3D12PipelineState_Release(pipeline->state);
   if (pipeline->root.sig)
      ID3D12RootSignature_Release(pipeline->root.sig);

   vk_object_base_finish(&pipeline->base);
}

static void dzn_graphics_pipeline_delete_variant(struct hash_entry *he)
{
   struct dzn_graphics_pipeline_variant *variant = he->data;

   if (variant->state)
      ID3D12PipelineState_Release(variant->state);
}

static void dzn_graphics_pipeline_delete_cmd_sig(struct hash_entry *he)
{
   ID3D12CommandSignature_Release((ID3D12CommandSignature *)he->data);
}

static void
dzn_graphics_pipeline_cleanup_nir_shaders(struct dzn_graphics_pipeline *pipeline)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(pipeline->templates.shaders); i++) {
      ralloc_free(pipeline->templates.shaders[i].nir);
      pipeline->templates.shaders[i].nir = NULL;
   }
}

static void
dzn_graphics_pipeline_cleanup_dxil_shaders(struct dzn_graphics_pipeline *pipeline)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(pipeline->templates.shaders); i++) {
      if (pipeline->templates.shaders[i].bc) {
         free((void *)pipeline->templates.shaders[i].bc->pShaderBytecode);
         pipeline->templates.shaders[i].bc = NULL;
      }
   }
}

static void
dzn_graphics_pipeline_destroy(struct dzn_graphics_pipeline *pipeline,
                              const VkAllocationCallbacks *alloc)
{
   if (!pipeline)
      return;

   if (pipeline->variants)
      mtx_destroy(&pipeline->variants_lock);
   _mesa_hash_table_destroy(pipeline->variants,
                            dzn_graphics_pipeline_delete_variant);

   dzn_graphics_pipeline_cleanup_nir_shaders(pipeline);
   dzn_graphics_pipeline_cleanup_dxil_shaders(pipeline);

   for (uint32_t i = 0; i < ARRAY_SIZE(pipeline->indirect_cmd_sigs); i++) {
      if (pipeline->indirect_cmd_sigs[i])
         ID3D12CommandSignature_Release(pipeline->indirect_cmd_sigs[i]);
   }
   _mesa_hash_table_destroy(pipeline->custom_stride_cmd_sigs,
                            dzn_graphics_pipeline_delete_cmd_sig);

   dzn_pipeline_finish(&pipeline->base);
   vk_free2(&pipeline->base.base.device->alloc, alloc, pipeline);
}

static VkResult
dzn_graphics_pipeline_create(struct dzn_device *device,
                             VkPipelineCache cache,
                             const VkGraphicsPipelineCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *pAllocator,
                             VkPipeline *out)
{
   struct dzn_physical_device *pdev =
      container_of(device->vk.physical, struct dzn_physical_device, vk);
   const VkPipelineRenderingCreateInfo *ri = (const VkPipelineRenderingCreateInfo *)
      vk_find_struct_const(pCreateInfo, PIPELINE_RENDERING_CREATE_INFO);
   VK_FROM_HANDLE(vk_pipeline_cache, pcache, cache);
   VK_FROM_HANDLE(vk_render_pass, pass, pCreateInfo->renderPass);
   VK_FROM_HANDLE(dzn_pipeline_layout, layout, pCreateInfo->layout);
   uint32_t color_count = 0;
   VkFormat color_fmts[MAX_RTS] = { 0 };
   VkFormat zs_fmt = VK_FORMAT_UNDEFINED;
   VkResult ret;
   HRESULT hres = 0;
   D3D12_VIEW_INSTANCE_LOCATION vi_locs[D3D12_MAX_VIEW_INSTANCE_COUNT];

   struct dzn_graphics_pipeline *pipeline =
      vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*pipeline), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!pipeline)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   D3D12_PIPELINE_STATE_STREAM_DESC *stream_desc = &pipeline->templates.stream_desc;
   stream_desc->pPipelineStateSubobjectStream = pipeline->templates.stream_buf;

   dzn_pipeline_init(&pipeline->base, device,
                     VK_PIPELINE_BIND_POINT_GRAPHICS,
                     vk_graphics_pipeline_create_flags(pCreateInfo),
                     layout, stream_desc);
   D3D12_INPUT_ELEMENT_DESC attribs[MAX_VERTEX_GENERIC_ATTRIBS] = { 0 };
   enum pipe_format vi_conversions[MAX_VERTEX_GENERIC_ATTRIBS] = { 0 };

   ret = dzn_graphics_pipeline_translate_vi(pipeline, pCreateInfo,
                                            attribs, vi_conversions);
   if (ret != VK_SUCCESS)
      goto out;

   d3d12_gfx_pipeline_state_stream_new_desc(stream_desc, FLAGS, D3D12_PIPELINE_STATE_FLAGS, flags);
   *flags = D3D12_PIPELINE_STATE_FLAG_NONE;

   if (pCreateInfo->pDynamicState) {
      for (uint32_t i = 0; i < pCreateInfo->pDynamicState->dynamicStateCount; i++)
         pipeline->eds.mask |=
            dzn_extended_dynamic_state_bit(pCreateInfo->pDynamicState->pDynamicStates[i]);
      if (pipeline->eds.mask & DZN_DYN_VIEWPORT_COUNT)
         pipeline->vp.dynamic = true;
      if (pipeline->eds.mask & DZN_DYN_SCISSOR_COUNT)
         pipeline->scissor.dynamic = true;
      if (pipeline->eds.mask & DZN_DYN_PSO_STATES) {
         ret = dzn_graphics_pipeline_prepare_for_variants(device, pipeline);
         if (ret)
            goto out;
      }
      dzn_graphics_pipeline_record_eds_statics(pipeline, pCreateInfo);

      for (uint32_t i = 0; i < pCreateInfo->pDynamicState->dynamicStateCount; i++) {
         if (dzn_extended_dynamic_state_bit(pCreateInfo->pDynamicState->pDynamicStates[i]))
            continue;
         switch (pCreateInfo->pDynamicState->pDynamicStates[i]) {
         case VK_DYNAMIC_STATE_VIEWPORT:
            pipeline->vp.dynamic = true;
            break;
         case VK_DYNAMIC_STATE_SCISSOR:
            pipeline->scissor.dynamic = true;
            break;
         case VK_DYNAMIC_STATE_STENCIL_REFERENCE:
            pipeline->zsa.stencil_test.dynamic_ref = true;
            break;
         case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK:
            pipeline->zsa.stencil_test.dynamic_compare_mask = true;
            ret = dzn_graphics_pipeline_prepare_for_variants(device, pipeline);
            if (ret)
               goto out;
            break;
         case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK:
            pipeline->zsa.stencil_test.dynamic_write_mask = true;
            ret = dzn_graphics_pipeline_prepare_for_variants(device, pipeline);
            if (ret)
               goto out;
            break;
         case VK_DYNAMIC_STATE_BLEND_CONSTANTS:
            pipeline->blend.dynamic_constants = true;
            break;
         case VK_DYNAMIC_STATE_DEPTH_BOUNDS:
            pipeline->zsa.depth_bounds.dynamic = true;
            break;
         case VK_DYNAMIC_STATE_DEPTH_BIAS:
            if (pCreateInfo->pRasterizationState &&
                (pCreateInfo->pRasterizationState->depthBiasEnable ||
                 (pipeline->eds.mask & DZN_DYN_DEPTH_BIAS_ENABLE))) {
               pipeline->zsa.dynamic_depth_bias = true;
               if (pdev->options16.DynamicDepthBiasSupported) {
                  *flags |= D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS;
               } else {
                  ret = dzn_graphics_pipeline_prepare_for_variants(device, pipeline);
                  if (ret)
                     goto out;
               }
            }
            break;
         case VK_DYNAMIC_STATE_LINE_WIDTH:
            /* Nothing to do since we just support lineWidth = 1. */
            break;
         default: UNREACHABLE("Unsupported dynamic state");
         }
      }
   }

   ret = dzn_graphics_pipeline_translate_ia(device, pipeline, stream_desc, pCreateInfo);
   if (ret)
      goto out;

   pipeline->use_gs_for_point_size = dzn_graphics_pipeline_draws_points(pipeline, pCreateInfo);
   dzn_graphics_pipeline_translate_rast(device, pipeline, stream_desc, pCreateInfo);
   dzn_graphics_pipeline_translate_ms(pipeline, stream_desc, pCreateInfo);
   dzn_graphics_pipeline_translate_zsa(device, pipeline, stream_desc, pCreateInfo);

   unsigned view_mask = 0;
   if (pass) {
      const struct vk_subpass *subpass = &pass->subpasses[pCreateInfo->subpass];
      color_count = subpass->color_count;
      for (uint32_t i = 0; i < subpass->color_count; i++) {
         uint32_t idx = subpass->color_attachments[i].attachment;

         if (idx == VK_ATTACHMENT_UNUSED) continue;

         const struct vk_render_pass_attachment *attachment =
            &pass->attachments[idx];

         color_fmts[i] = attachment->format;
      }

      if (subpass->depth_stencil_attachment &&
          subpass->depth_stencil_attachment->attachment != VK_ATTACHMENT_UNUSED) {
         const struct vk_render_pass_attachment *attachment =
            &pass->attachments[subpass->depth_stencil_attachment->attachment];

         zs_fmt = attachment->format;
      }

      view_mask = subpass->view_mask;
   } else if (ri) {
      color_count = ri->colorAttachmentCount;
      memcpy(color_fmts, ri->pColorAttachmentFormats,
             sizeof(color_fmts[0]) * color_count);
      if (ri->depthAttachmentFormat != VK_FORMAT_UNDEFINED)
         zs_fmt = ri->depthAttachmentFormat;
      else if (ri->stencilAttachmentFormat != VK_FORMAT_UNDEFINED)
         zs_fmt = ri->stencilAttachmentFormat;

      view_mask = ri->viewMask;
   }

   uint32_t rt_count = 0;
   DXGI_FORMAT rt_fmts[MAX_RTS] = { 0 };
   for (uint32_t i = 0; i < color_count; i++) {
      rt_fmts[i] =
         dzn_image_get_dxgi_format(pdev, color_fmts[i],
                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                   VK_IMAGE_ASPECT_COLOR_BIT);
      if (rt_fmts[i] != DXGI_FORMAT_UNKNOWN)
         rt_count = i + 1;
   }

   dzn_graphics_pipeline_translate_blend(pipeline, stream_desc, pCreateInfo,
                                         color_fmts, rt_fmts, rt_count);

   if (rt_count > 0) {
      d3d12_gfx_pipeline_state_stream_new_desc(stream_desc, RENDER_TARGET_FORMATS, struct D3D12_RT_FORMAT_ARRAY, rts);
      rts->NumRenderTargets = rt_count;
      memcpy(rts->RTFormats, rt_fmts, sizeof(rt_fmts[0]) * rt_count);
   }

   if (zs_fmt != VK_FORMAT_UNDEFINED) {
      d3d12_gfx_pipeline_state_stream_new_desc(stream_desc, DEPTH_STENCIL_FORMAT, DXGI_FORMAT, ds_fmt);
      *ds_fmt =
         dzn_image_get_dxgi_format(pdev, zs_fmt,
                                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                   VK_IMAGE_ASPECT_DEPTH_BIT |
                                   VK_IMAGE_ASPECT_STENCIL_BIT);
      pipeline->zsa.ds_fmt = *ds_fmt;
   }

   pipeline->multiview.view_mask = MAX2(view_mask, 1);
   if (view_mask != 0 && /* Is multiview */
       view_mask != 1 && /* Is non-trivially multiview */
       (view_mask & ~((1 << D3D12_MAX_VIEW_INSTANCE_COUNT) - 1)) == 0 && /* Uses only views 0 thru 3 */
       pdev->options3.ViewInstancingTier > D3D12_VIEW_INSTANCING_TIER_NOT_SUPPORTED /* Actually supported */) {
      d3d12_gfx_pipeline_state_stream_new_desc(stream_desc, VIEW_INSTANCING, D3D12_VIEW_INSTANCING_DESC, vi);
      vi->pViewInstanceLocations = vi_locs;
      for (uint32_t i = 0; i < D3D12_MAX_VIEW_INSTANCE_COUNT; ++i) {
         vi_locs[i].RenderTargetArrayIndex = i;
         vi_locs[i].ViewportArrayIndex = 0;
         if (view_mask & (1 << i))
            vi->ViewInstanceCount = i + 1;
      }
      vi->Flags = D3D12_VIEW_INSTANCING_FLAG_ENABLE_VIEW_INSTANCE_MASKING;
      pipeline->multiview.native_view_instancing = true;
   }

   struct dzn_unorm_round unorm_round;
   dzn_unorm_round_init(&unorm_round, pCreateInfo, color_fmts, color_count);
   unorm_round.blend_constants = pipeline->blend.constants_by_shader;
   ret = dzn_graphics_pipeline_compile_shaders(device, pipeline, pcache,
                                               layout, stream_desc,
                                               attribs, vi_conversions,
                                               pCreateInfo, &unorm_round);
   if (ret != VK_SUCCESS)
      goto out;

   if (pipeline->templates.shaders[MESA_SHADER_FRAGMENT].bc)
      pipeline->eds.ps_offset =
         (uintptr_t)pipeline->templates.shaders[MESA_SHADER_FRAGMENT].bc -
         (uintptr_t)pipeline->templates.stream_buf;

   /* If we have no position output from a pre-rasterizer stage, we need to make sure that
    * depth is disabled, to fully disable the rasterizer. We can only know this after compiling
    * or loading the shaders.
    */
   if (pipeline->rast_disabled_from_missing_position) {
      if (pdev->options14.IndependentFrontAndBackStencilRefMaskSupported) {
         D3D12_DEPTH_STENCIL_DESC2 *ds = dzn_graphics_pipeline_get_desc(pipeline, pipeline->templates.stream_buf, ds);
         if (ds)
            ds->DepthEnable = ds->StencilEnable = false;
      } else {
         D3D12_DEPTH_STENCIL_DESC1 *ds = dzn_graphics_pipeline_get_desc(pipeline, pipeline->templates.stream_buf, ds);
         if (ds)
            ds->DepthEnable = ds->StencilEnable = false;
      }
   }

   if (!pipeline->variants) {
      hres = dzn_pipeline_create_pso(device, pipeline->base.root.sig_hash, stream_desc,
                                     &pipeline->base.state);
      if (FAILED(hres)) {
         ret = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto out;
      }

      dzn_graphics_pipeline_cleanup_dxil_shaders(pipeline);
   }

   dzn_graphics_pipeline_cleanup_nir_shaders(pipeline);
   ret = VK_SUCCESS;

out:
   if (ret != VK_SUCCESS)
      dzn_graphics_pipeline_destroy(pipeline, pAllocator);
   else
      *out = dzn_graphics_pipeline_to_handle(pipeline);

   return ret;
}

static bool
stencil_func_reads_masks(D3D12_COMPARISON_FUNC func)
{
   return func != D3D12_COMPARISON_FUNC_NEVER &&
          func != D3D12_COMPARISON_FUNC_ALWAYS;
}

/* The stencil masks the variant takes from the command buffer. Whether the
 * stencil test is on, and the compare functions that read the compare masks,
 * are the variant's own under VK_EXT_extended_dynamic_state (the key's), not
 * the template's, which holds the pipeline's static ones. */
static void
mask_key_for_stencil_state(struct dzn_physical_device *pdev,
                           struct dzn_graphics_pipeline *pipeline,
                           const struct dzn_graphics_pipeline_variant_key *key,
                           struct dzn_graphics_pipeline_variant_key *masked_key)
{
   bool enable;
   D3D12_COMPARISON_FUNC front_func, back_func;
   if (pdev->options14.IndependentFrontAndBackStencilRefMaskSupported) {
      const D3D12_DEPTH_STENCIL_DESC2 *ds_templ =
         dzn_graphics_pipeline_get_desc_template(pipeline, ds);
      if (!ds_templ)
         return;
      enable = ds_templ->StencilEnable;
      front_func = ds_templ->FrontFace.StencilFunc;
      back_func = ds_templ->BackFace.StencilFunc;
   } else {
      const D3D12_DEPTH_STENCIL_DESC1 *ds_templ =
         dzn_graphics_pipeline_get_desc_template(pipeline, ds);
      if (!ds_templ)
         return;
      enable = ds_templ->StencilEnable;
      front_func = ds_templ->FrontFace.StencilFunc;
      back_func = ds_templ->BackFace.StencilFunc;
   }

   if (pipeline->eds.mask & DZN_DYN_STENCIL_TEST)
      enable = pipeline->eds.has_stencil && key->eds.stencil_test;
   if (pipeline->eds.mask & DZN_DYN_STENCIL_OP) {
      front_func = dzn_translate_compare_op(key->eds.front[3]);
      back_func = dzn_translate_compare_op(key->eds.back[3]);
   }
   if (!enable)
      return;

   if (stencil_func_reads_masks(front_func))
      masked_key->stencil_test.front.compare_mask = key->stencil_test.front.compare_mask;
   if (stencil_func_reads_masks(back_func))
      masked_key->stencil_test.back.compare_mask = key->stencil_test.back.compare_mask;
   if (pipeline->zsa.stencil_test.dynamic_write_mask) {
      masked_key->stencil_test.front.write_mask = key->stencil_test.front.write_mask;
      masked_key->stencil_test.back.write_mask = key->stencil_test.back.write_mask;
   }
}

static void
update_stencil_state(struct dzn_physical_device *pdev,
                     struct dzn_graphics_pipeline *pipeline,
                     uintptr_t *stream_buf,
                     const struct dzn_graphics_pipeline_variant_key *masked_key)
{
   if (pdev->options14.IndependentFrontAndBackStencilRefMaskSupported) {
      D3D12_DEPTH_STENCIL_DESC2 *ds =
         dzn_graphics_pipeline_get_desc(pipeline, stream_buf, ds);
      if (ds && ds->StencilEnable) {
         if (pipeline->zsa.stencil_test.dynamic_compare_mask) {
            if (ds->FrontFace.StencilFunc != D3D12_COMPARISON_FUNC_NEVER &&
                  ds->FrontFace.StencilFunc != D3D12_COMPARISON_FUNC_ALWAYS) {
               ds->FrontFace.StencilReadMask = masked_key->stencil_test.front.compare_mask;
            }

            if (ds->BackFace.StencilFunc != D3D12_COMPARISON_FUNC_NEVER &&
                  ds->BackFace.StencilFunc != D3D12_COMPARISON_FUNC_ALWAYS) {
               ds->BackFace.StencilReadMask = masked_key->stencil_test.back.compare_mask;
            }
         }

         if (pipeline->zsa.stencil_test.dynamic_write_mask) {
            ds->FrontFace.StencilWriteMask = masked_key->stencil_test.front.write_mask;
            ds->BackFace.StencilWriteMask = masked_key->stencil_test.back.write_mask;
         }
      }
   } else {
      D3D12_DEPTH_STENCIL_DESC1 *ds =
         dzn_graphics_pipeline_get_desc(pipeline, stream_buf, ds);
      if (ds && ds->StencilEnable) {
         if (pipeline->zsa.stencil_test.dynamic_compare_mask) {
            if (ds->FrontFace.StencilFunc != D3D12_COMPARISON_FUNC_NEVER &&
                  ds->FrontFace.StencilFunc != D3D12_COMPARISON_FUNC_ALWAYS) {
               ds->StencilReadMask = masked_key->stencil_test.front.compare_mask;
            }

            if (ds->BackFace.StencilFunc != D3D12_COMPARISON_FUNC_NEVER &&
                  ds->BackFace.StencilFunc != D3D12_COMPARISON_FUNC_ALWAYS) {
               ds->StencilReadMask = masked_key->stencil_test.back.compare_mask;
            }

            if (ds->FrontFace.StencilFunc != D3D12_COMPARISON_FUNC_NEVER &&
                  ds->FrontFace.StencilFunc != D3D12_COMPARISON_FUNC_ALWAYS &&
                  ds->BackFace.StencilFunc != D3D12_COMPARISON_FUNC_NEVER &&
                  ds->BackFace.StencilFunc != D3D12_COMPARISON_FUNC_ALWAYS)
               assert(masked_key->stencil_test.front.compare_mask == masked_key->stencil_test.back.compare_mask);
         }

         if (pipeline->zsa.stencil_test.dynamic_write_mask) {
            assert(!masked_key->stencil_test.front.write_mask ||
                     !masked_key->stencil_test.back.write_mask ||
                     masked_key->stencil_test.front.write_mask == masked_key->stencil_test.back.write_mask);
            ds->StencilWriteMask =
               masked_key->stencil_test.front.write_mask |
               masked_key->stencil_test.back.write_mask;
         }
      }
   }
}

/* The key's extended dynamic states the pipeline takes from the command buffer;
 * the others are left zero. */
static void
mask_key_for_eds(const struct dzn_graphics_pipeline *pipeline,
                 const struct dzn_graphics_pipeline_variant_key *key,
                 struct dzn_graphics_pipeline_variant_key *masked_key)
{
   uint32_t m = pipeline->eds.mask;
   const struct dzn_extended_dynamic_state *k = &key->eds;
   struct dzn_extended_dynamic_state *out = &masked_key->eds;
   if (m & DZN_DYN_CULL_MODE) out->cull_mode = k->cull_mode;
   if (m & DZN_DYN_FRONT_FACE) out->front_face = k->front_face;
   if (m & DZN_DYN_DEPTH_TEST) out->depth_test = k->depth_test;
   if (m & DZN_DYN_DEPTH_WRITE) out->depth_write = k->depth_write;
   if (m & DZN_DYN_DEPTH_COMPARE) out->depth_compare = k->depth_compare;
   if (m & DZN_DYN_DEPTH_BOUNDS_TEST) out->depth_bounds_test = k->depth_bounds_test;
   if (m & DZN_DYN_STENCIL_TEST) out->stencil_test = k->stencil_test;
   if (m & DZN_DYN_STENCIL_OP) {
      memcpy(out->front, k->front, sizeof(out->front));
      memcpy(out->back, k->back, sizeof(out->back));
   }
   if (m & DZN_DYN_DEPTH_BIAS_ENABLE) out->depth_bias = k->depth_bias;
   if (m & DZN_DYN_RASTERIZER_DISCARD) out->rasterizer_discard = k->rasterizer_discard;
   if (m & DZN_DYN_PRIMITIVE_RESTART) {
      out->primitive_restart = k->primitive_restart;
      masked_key->ib_strip_cut = k->primitive_restart ?
         key->ib_strip_cut : D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
   }
}

/* A rasterizer description's depth bias, by the description's type. */
static void
set_rast_depth_bias(struct dzn_physical_device *pdev, void *rast,
                    float constant, float slope, float clamp)
{
   if (pdev->options19.NarrowQuadrilateralLinesSupported) {
      D3D12_RASTERIZER_DESC2 *desc = rast;
      desc->DepthBias = constant;
      desc->SlopeScaledDepthBias = slope;
      desc->DepthBiasClamp = clamp;
   } else if (pdev->options16.DynamicDepthBiasSupported) {
      D3D12_RASTERIZER_DESC1 *desc = rast;
      desc->DepthBias = constant;
      desc->SlopeScaledDepthBias = slope;
      desc->DepthBiasClamp = clamp;
   } else {
      D3D12_RASTERIZER_DESC *desc = rast;
      desc->DepthBias = translate_depth_bias(constant);
      desc->SlopeScaledDepthBias = slope;
      desc->DepthBiasClamp = clamp;
   }
}

/* The rasterizer and depth/stencil of a variant, from its extended dynamic
 * states where the pipeline takes them from the command buffer and from the
 * create info elsewhere. Rasterization is off under discard or front-and-back
 * culling: no fragment shader, no depth or stencil test, as a pipeline made
 * with those static. */
static void
update_eds_state(struct dzn_physical_device *pdev,
                 struct dzn_graphics_pipeline *pipeline,
                 uintptr_t *stream_buf,
                 const struct dzn_graphics_pipeline_variant_key *masked_key)
{
   uint32_t m = pipeline->eds.mask;
   if (!(m & DZN_DYN_PSO_STATES))
      return;
   const struct dzn_extended_dynamic_state *s = &pipeline->eds.statics;
   const struct dzn_extended_dynamic_state *k = &masked_key->eds;
#define EFF(bit, field) ((m & (bit)) ? k->field : s->field)
   VkCullModeFlags cull = EFF(DZN_DYN_CULL_MODE, cull_mode);
   bool ccw = EFF(DZN_DYN_FRONT_FACE, front_face) == VK_FRONT_FACE_COUNTER_CLOCKWISE;
   bool depth_test = EFF(DZN_DYN_DEPTH_TEST, depth_test);
   bool depth_write = EFF(DZN_DYN_DEPTH_WRITE, depth_write);
   VkCompareOp depth_compare = EFF(DZN_DYN_DEPTH_COMPARE, depth_compare);
   bool bounds = EFF(DZN_DYN_DEPTH_BOUNDS_TEST, depth_bounds_test);
   bool stencil = EFF(DZN_DYN_STENCIL_TEST, stencil_test);
   bool bias = EFF(DZN_DYN_DEPTH_BIAS_ENABLE, depth_bias);
   bool discard = EFF(DZN_DYN_RASTERIZER_DISCARD, rasterizer_discard);
   const uint8_t *front = (m & DZN_DYN_STENCIL_OP) ? k->front : s->front;
   const uint8_t *back = (m & DZN_DYN_STENCIL_OP) ? k->back : s->back;
#undef EFF
   bool raster_off = discard || cull == VK_CULL_MODE_FRONT_AND_BACK;

   D3D12_RASTERIZER_DESC *rast = dzn_graphics_pipeline_get_desc(pipeline, stream_buf, rast);
   if (rast) {
      /* FillMode, CullMode and FrontCounterClockwise lead all three descriptions. */
      rast->CullMode = pipeline->use_gs_for_point_size ? D3D12_CULL_MODE_NONE : translate_cull_mode(cull);
      rast->FrontCounterClockwise = ccw;
      if ((m & DZN_DYN_DEPTH_BIAS_ENABLE) && !bias)
         set_rast_depth_bias(pdev, rast, 0.0f, 0.0f, 0.0f);
      else if ((m & DZN_DYN_DEPTH_BIAS_ENABLE) && !pipeline->zsa.dynamic_depth_bias)
         set_rast_depth_bias(pdev, rast, pipeline->eds.depth_bias_constant,
                             pipeline->eds.depth_bias_slope, pipeline->eds.depth_bias_clamp);
   }

   D3D12_DEPTH_STENCIL_DESC2 ds = { 0 };
   bool has_depth = pipeline->eds.has_depth, has_stencil = pipeline->eds.has_stencil;
   ds.DepthEnable = !raster_off && has_depth && (depth_test || bounds);
   if (ds.DepthEnable) {
      ds.DepthWriteMask = depth_test && depth_write ?
         D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
      ds.DepthFunc = depth_test ?
         dzn_translate_compare_op(depth_compare) : D3D12_COMPARISON_FUNC_ALWAYS;
   }
   ds.DepthBoundsTestEnable = !raster_off && has_depth && bounds;
   ds.StencilEnable = !raster_off && has_stencil && stencil;
   ds.FrontFace.StencilFailOp = translate_stencil_op(front[0]);
   ds.FrontFace.StencilPassOp = translate_stencil_op(front[1]);
   ds.FrontFace.StencilDepthFailOp = translate_stencil_op(front[2]);
   ds.FrontFace.StencilFunc = dzn_translate_compare_op(front[3]);
   ds.BackFace.StencilFailOp = translate_stencil_op(back[0]);
   ds.BackFace.StencilPassOp = translate_stencil_op(back[1]);
   ds.BackFace.StencilDepthFailOp = translate_stencil_op(back[2]);
   ds.BackFace.StencilFunc = dzn_translate_compare_op(back[3]);
   ds.FrontFace.StencilReadMask = pipeline->zsa.stencil_test.front.compare_mask;
   ds.BackFace.StencilReadMask = pipeline->zsa.stencil_test.back.compare_mask;
   ds.FrontFace.StencilWriteMask = pipeline->zsa.stencil_test.front.write_mask;
   ds.BackFace.StencilWriteMask = pipeline->zsa.stencil_test.back.write_mask;

   if (pdev->options14.IndependentFrontAndBackStencilRefMaskSupported) {
      D3D12_DEPTH_STENCIL_DESC2 *out = dzn_graphics_pipeline_get_desc(pipeline, stream_buf, ds);
      if (out)
         *out = ds;
   } else {
      D3D12_DEPTH_STENCIL_DESC1 *out = dzn_graphics_pipeline_get_desc(pipeline, stream_buf, ds);
      if (out) {
         out->DepthEnable = ds.DepthEnable;
         out->DepthWriteMask = ds.DepthWriteMask;
         out->DepthFunc = ds.DepthFunc;
         out->DepthBoundsTestEnable = ds.DepthBoundsTestEnable;
         out->StencilEnable = ds.StencilEnable;
         out->FrontFace.StencilFailOp = ds.FrontFace.StencilFailOp;
         out->FrontFace.StencilDepthFailOp = ds.FrontFace.StencilDepthFailOp;
         out->FrontFace.StencilPassOp = ds.FrontFace.StencilPassOp;
         out->FrontFace.StencilFunc = ds.FrontFace.StencilFunc;
         out->BackFace.StencilFailOp = ds.BackFace.StencilFailOp;
         out->BackFace.StencilDepthFailOp = ds.BackFace.StencilDepthFailOp;
         out->BackFace.StencilPassOp = ds.BackFace.StencilPassOp;
         out->BackFace.StencilFunc = ds.BackFace.StencilFunc;
         out->StencilReadMask = ds.FrontFace.StencilReadMask ?
            ds.FrontFace.StencilReadMask : ds.BackFace.StencilReadMask;
         out->StencilWriteMask = ds.FrontFace.StencilWriteMask ?
            ds.FrontFace.StencilWriteMask : ds.BackFace.StencilWriteMask;
      }
   }

   if (raster_off && pipeline->eds.ps_offset) {
      D3D12_SHADER_BYTECODE *ps =
         (D3D12_SHADER_BYTECODE *)((uint8_t *)stream_buf + pipeline->eds.ps_offset);
      ps->pShaderBytecode = NULL;
      ps->BytecodeLength = 0;
   }
}

ID3D12PipelineState *
dzn_graphics_pipeline_get_state(struct dzn_graphics_pipeline *pipeline,
                                const struct dzn_graphics_pipeline_variant_key *key)
{
   if (!pipeline->variants)
      return pipeline->base.state;

   struct dzn_device *device =
      container_of(pipeline->base.base.device, struct dzn_device, vk);
   struct dzn_physical_device *pdev =
      container_of(device->vk.physical, struct dzn_physical_device, vk);

   struct dzn_graphics_pipeline_variant_key masked_key = { 0 };

   if (dzn_graphics_pipeline_get_desc_template(pipeline, ib_strip_cut))
      masked_key.ib_strip_cut = key->ib_strip_cut;

   if (!pdev->options16.DynamicDepthBiasSupported &&
       dzn_graphics_pipeline_get_desc_template(pipeline, rast) &&
       pipeline->zsa.dynamic_depth_bias)
      masked_key.depth_bias = key->depth_bias;

   mask_key_for_stencil_state(pdev, pipeline, key, &masked_key);
   mask_key_for_eds(pipeline, key, &masked_key);

   /* Held over the compile: another draw that needs this variant has to wait for it anyway. */
   mtx_lock(&pipeline->variants_lock);
   struct hash_entry *he =
      _mesa_hash_table_search(pipeline->variants, &masked_key);

   struct dzn_graphics_pipeline_variant *variant;

   if (!he) {
      variant = rzalloc(pipeline->variants, struct dzn_graphics_pipeline_variant);
      variant->key = masked_key;

      uintptr_t stream_buf[MAX_GFX_PIPELINE_STATE_STREAM_SIZE / sizeof(uintptr_t)];
      D3D12_PIPELINE_STATE_STREAM_DESC stream_desc = {
         .SizeInBytes = pipeline->templates.stream_desc.SizeInBytes,
         .pPipelineStateSubobjectStream = stream_buf,
      };

      memcpy(stream_buf, pipeline->templates.stream_buf, stream_desc.SizeInBytes);

      D3D12_INDEX_BUFFER_STRIP_CUT_VALUE *ib_strip_cut =
         dzn_graphics_pipeline_get_desc(pipeline, stream_buf, ib_strip_cut);
      if (ib_strip_cut)
         *ib_strip_cut = masked_key.ib_strip_cut;

      D3D12_RASTERIZER_DESC *rast =
         dzn_graphics_pipeline_get_desc(pipeline, stream_buf, rast);
      if (!pdev->options16.DynamicDepthBiasSupported && rast && pipeline->zsa.dynamic_depth_bias) {
         rast->DepthBias = translate_depth_bias(masked_key.depth_bias.constant_factor);
         rast->DepthBiasClamp = masked_key.depth_bias.clamp;
         rast->SlopeScaledDepthBias = masked_key.depth_bias.slope_factor;
      }

      update_eds_state(pdev, pipeline, stream_buf, &masked_key);
      update_stencil_state(pdev, pipeline, stream_buf, &masked_key);

      ASSERTED HRESULT hres = dzn_pipeline_create_pso(device, pipeline->base.root.sig_hash, &stream_desc,
                                                      &variant->state);
      assert(!FAILED(hres));
      he = _mesa_hash_table_insert(pipeline->variants, &variant->key, variant);
      assert(he);
   } else {
      variant = he->data;
   }

   mtx_unlock(&pipeline->variants_lock);

   return variant->state;
}

#define DZN_INDIRECT_CMD_SIG_MAX_ARGS 4

ID3D12CommandSignature *
dzn_graphics_pipeline_get_indirect_cmd_sig(struct dzn_graphics_pipeline *pipeline,
                                           struct dzn_indirect_draw_cmd_sig_key key)
{
   assert(key.value < DZN_NUM_INDIRECT_DRAW_CMD_SIGS);

   struct dzn_device *device = container_of(pipeline->base.base.device, struct dzn_device, vk);

   uint32_t cmd_arg_count = 0;
   D3D12_INDIRECT_ARGUMENT_DESC cmd_args[DZN_INDIRECT_CMD_SIG_MAX_ARGS];
   uint32_t stride = 0;

   if (key.triangle_fan) {
      assert(key.indexed);
      cmd_args[cmd_arg_count++] = (D3D12_INDIRECT_ARGUMENT_DESC) {
         .Type = D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW,
      };
      stride += sizeof(D3D12_INDEX_BUFFER_VIEW);
   }

   if (key.draw_params) {
      cmd_args[cmd_arg_count++] = (D3D12_INDIRECT_ARGUMENT_DESC){
         .Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
         .Constant = {
            .RootParameterIndex = pipeline->base.root.sysval_cbv_param_idx,
            .DestOffsetIn32BitValues = offsetof(struct dxil_spirv_vertex_runtime_data, first_vertex) / 4,
            .Num32BitValuesToSet = 2,
         },
      };
      stride += sizeof(uint32_t) * 2;
   }

   if (key.draw_id) {
      struct dzn_physical_device *pdev = container_of(device->vk.physical, struct dzn_physical_device, vk);
      if (pdev->options21.ExecuteIndirectTier >= D3D12_EXECUTE_INDIRECT_TIER_1_1) {
         cmd_args[cmd_arg_count++] = (D3D12_INDIRECT_ARGUMENT_DESC){
            .Type = D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT,
            .IncrementingConstant = {
               .RootParameterIndex = pipeline->base.root.sysval_cbv_param_idx,
               .DestOffsetIn32BitValues = offsetof(struct dxil_spirv_vertex_runtime_data, draw_id) / 4,
            },
         };
      } else {
         cmd_args[cmd_arg_count++] = (D3D12_INDIRECT_ARGUMENT_DESC){
            .Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            .Constant = {
               .RootParameterIndex = pipeline->base.root.sysval_cbv_param_idx,
               .DestOffsetIn32BitValues = offsetof(struct dxil_spirv_vertex_runtime_data, draw_id) / 4,
               .Num32BitValuesToSet = 1,
            },
         };
         stride += sizeof(uint32_t);
      }
   }

   cmd_args[cmd_arg_count++] = (D3D12_INDIRECT_ARGUMENT_DESC) {
      .Type = key.indexed ?
              D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED :
              D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
   };
   stride += key.indexed ? sizeof(D3D12_DRAW_INDEXED_ARGUMENTS) :
                           sizeof(D3D12_DRAW_ARGUMENTS);

   assert(cmd_arg_count <= ARRAY_SIZE(cmd_args));
   assert(offsetof(struct dxil_spirv_vertex_runtime_data, first_vertex) == 0);
   ID3D12CommandSignature *cmdsig = NULL;

   if (key.custom_stride == 0 || key.custom_stride == stride)
      cmdsig = pipeline->indirect_cmd_sigs[key.value];
   else {
      if (!pipeline->custom_stride_cmd_sigs) {
         pipeline->custom_stride_cmd_sigs =
            _mesa_hash_table_create(NULL, gfx_pipeline_cmd_signature_key_hash, gfx_pipeline_cmd_signature_key_equal);
      }
      struct hash_entry *entry = _mesa_hash_table_search(pipeline->custom_stride_cmd_sigs, &key);
      if (entry)
         cmdsig = entry->data;
   }

   if (cmdsig)
      return cmdsig;

   D3D12_COMMAND_SIGNATURE_DESC cmd_sig_desc = {
      .ByteStride = key.custom_stride ? key.custom_stride : stride,
      .NumArgumentDescs = cmd_arg_count,
      .pArgumentDescs = cmd_args,
   };
   /* A root signature should be specified iff root params are changing */
   ID3D12RootSignature *root_sig = key.draw_id || key.draw_params ?
      pipeline->base.root.sig : NULL;
   HRESULT hres =
      ID3D12Device1_CreateCommandSignature(device->dev, &cmd_sig_desc,
                                           root_sig,
                                           &IID_ID3D12CommandSignature,
                                           (void **)&cmdsig);
   if (FAILED(hres))
      return NULL;

   if (key.custom_stride == 0 || key.custom_stride == stride)
      pipeline->indirect_cmd_sigs[key.value] = cmdsig;
   else
      _mesa_hash_table_insert(pipeline->custom_stride_cmd_sigs, &key, cmdsig);
   return cmdsig;
}

VKAPI_ATTR VkResult VKAPI_CALL
dzn_CreateGraphicsPipelines(VkDevice dev,
                            VkPipelineCache pipelineCache,
                            uint32_t count,
                            const VkGraphicsPipelineCreateInfo *pCreateInfos,
                            const VkAllocationCallbacks *pAllocator,
                            VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(dzn_device, device, dev);
   VkResult result = VK_SUCCESS;

   unsigned i;
   for (i = 0; i < count; i++) {
      result = dzn_graphics_pipeline_create(device,
                                            pipelineCache,
                                            &pCreateInfos[i],
                                            pAllocator,
                                            &pPipelines[i]);
      if (result != VK_SUCCESS) {
         pPipelines[i] = VK_NULL_HANDLE;

         /* Bail out on the first error != VK_PIPELINE_COMPILE_REQUIRED_EX as it
          * is not obvious what error should be report upon 2 different failures.
          */
         if (result != VK_PIPELINE_COMPILE_REQUIRED)
            break;

         if (pCreateInfos[i].flags & VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT)
            break;
      }
   }

   for (; i < count; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   return result;
}

static void
dzn_compute_pipeline_destroy(struct dzn_compute_pipeline *pipeline,
                             const VkAllocationCallbacks *alloc)
{
   if (!pipeline)
      return;

   if (pipeline->indirect_cmd_sig)
      ID3D12CommandSignature_Release(pipeline->indirect_cmd_sig);

   dzn_pipeline_finish(&pipeline->base);
   vk_free2(&pipeline->base.base.device->alloc, alloc, pipeline);
}

struct dzn_cached_compute_pipeline_header {
   uint32_t local_size[3];
   uint8_t dxil_hash[BLAKE3_KEY_LEN];
};

static VkResult
dzn_pipeline_cache_lookup_compute_pipeline(struct dzn_compute_pipeline *pipeline,
                                           struct vk_pipeline_cache *cache,
                                           const uint8_t *pipeline_hash,
                                           D3D12_PIPELINE_STATE_STREAM_DESC *stream_desc,
                                           D3D12_SHADER_BYTECODE *dxil,
                                           bool *cache_hit)
{
   *cache_hit = false;

   if (!cache)
      return VK_SUCCESS;

   struct vk_pipeline_cache_object *cache_obj =
      vk_pipeline_cache_lookup_object(cache, pipeline_hash, BLAKE3_KEY_LEN,
                                      &dzn_cached_blob_ops,
                                      NULL);
   if (!cache_obj)
      return VK_SUCCESS;

   struct dzn_cached_blob *cached_blob =
      container_of(cache_obj, struct dzn_cached_blob, base);
   VkResult ret = VK_SUCCESS;

   if (cached_blob->size != sizeof(struct dzn_cached_compute_pipeline_header))
      goto out;

   struct dzn_cached_compute_pipeline_header info;
   memcpy(&info, cached_blob->data, sizeof(info));

   mesa_shader_stage stage;
   ret = dzn_pipeline_cache_lookup_dxil_shader(cache, info.dxil_hash, &stage, dxil);
   if (ret != VK_SUCCESS || stage == MESA_SHADER_NONE)
      goto out;

   assert(stage == MESA_SHADER_COMPUTE);

   pipeline->local_size.x = MAX2(info.local_size[0], 1);
   pipeline->local_size.y = MAX2(info.local_size[1], 1);
   pipeline->local_size.z = MAX2(info.local_size[2], 1);

   d3d12_compute_pipeline_state_stream_new_desc(stream_desc, CS, D3D12_SHADER_BYTECODE, slot);
   *slot = *dxil;
   *cache_hit = true;

out:
   vk_pipeline_cache_object_unref(cache->base.device, cache_obj);
   return ret;
}

static void
dzn_pipeline_cache_add_compute_pipeline(const struct dzn_compute_pipeline *pipeline,
                                        struct vk_pipeline_cache *cache,
                                        const uint8_t *pipeline_hash,
                                        const uint8_t *dxil_hash)
{
   struct dzn_cached_compute_pipeline_header info = {
      .local_size = {
         pipeline->local_size.x,
         pipeline->local_size.y,
         pipeline->local_size.z,
      },
   };
   memcpy(info.dxil_hash, dxil_hash, BLAKE3_KEY_LEN);

   struct vk_pipeline_cache_object *cache_obj =
      dzn_cached_blob_create(cache->base.device, pipeline_hash, &info, sizeof(info));
   if (!cache_obj)
      return;

   cache_obj = vk_pipeline_cache_add_object(cache, cache_obj);
   vk_pipeline_cache_object_unref(cache->base.device, cache_obj);
}

static VkResult
dzn_compute_pipeline_compile_shader(struct dzn_device *device,
                                    struct dzn_compute_pipeline *pipeline,
                                    struct vk_pipeline_cache *cache,
                                    const struct dzn_pipeline_layout *layout,
                                    D3D12_PIPELINE_STATE_STREAM_DESC *stream_desc,
                                    D3D12_SHADER_BYTECODE *shader,
                                    const VkComputePipelineCreateInfo *info)
{
   struct dzn_physical_device *pdev =
      container_of(device->vk.physical, struct dzn_physical_device, vk);
   uint8_t spirv_hash[BLAKE3_KEY_LEN], pipeline_hash[BLAKE3_KEY_LEN], nir_hash[BLAKE3_KEY_LEN];
   VkResult ret = VK_SUCCESS;
   nir_shader *nir = NULL;

   if (cache) {
      blake3_hasher pipeline_hash_ctx;

      _mesa_blake3_init(&pipeline_hash_ctx);
      vk_pipeline_hash_shader_stage(pipeline->base.flags, &info->stage, NULL, spirv_hash);
      _mesa_blake3_update(&pipeline_hash_ctx, &device->bindless, sizeof(device->bindless));
      _mesa_blake3_update(&pipeline_hash_ctx, spirv_hash, sizeof(spirv_hash));
      _mesa_blake3_update(&pipeline_hash_ctx, layout->stages[MESA_SHADER_COMPUTE].hash,
                        sizeof(layout->stages[MESA_SHADER_COMPUTE].hash));
      _mesa_blake3_final(&pipeline_hash_ctx, pipeline_hash);

      bool cache_hit = false;
      ret = dzn_pipeline_cache_lookup_compute_pipeline(pipeline, cache, pipeline_hash,
                                                       stream_desc, shader,
                                                       &cache_hit);
      if (ret != VK_SUCCESS || cache_hit)
         goto out;
   }

   if (cache) {
      blake3_hasher nir_hash_ctx;
      _mesa_blake3_init(&nir_hash_ctx);
      _mesa_blake3_update(&nir_hash_ctx, &device->bindless, sizeof(device->bindless));
      _mesa_blake3_update(&nir_hash_ctx, spirv_hash, sizeof(spirv_hash));
      _mesa_blake3_final(&nir_hash_ctx, nir_hash);
   }
   nir_shader_compiler_options nir_opts;
   const unsigned supported_bit_sizes = 16 | 32 | 64;
   dxil_get_nir_compiler_options(&nir_opts, dzn_get_shader_model(pdev), supported_bit_sizes, supported_bit_sizes);
   struct dzn_nir_options options = {
      .nir_opts = &nir_opts,
   };
   struct dxil_spirv_metadata metadata = { 0 };
   ret = dzn_pipeline_get_nir_shader(device, layout, cache, nir_hash,
                                     pipeline->base.flags, &info->stage,
                                     MESA_SHADER_COMPUTE,
                                     &options, &metadata, &nir);
   if (ret != VK_SUCCESS)
      return ret;

   pipeline->local_size.x = MAX2(nir->info.workgroup_size[0], 1);
   pipeline->local_size.y = MAX2(nir->info.workgroup_size[1], 1);
   pipeline->local_size.z = MAX2(nir->info.workgroup_size[2], 1);

   uint8_t bindings_hash[BLAKE3_KEY_LEN], dxil_hash[BLAKE3_KEY_LEN];

   NIR_PASS(_, nir, adjust_var_bindings, device, layout, cache ? bindings_hash : NULL);

   if (cache) {
      blake3_hasher dxil_hash_ctx;

      _mesa_blake3_init(&dxil_hash_ctx);
      _mesa_blake3_update(&dxil_hash_ctx, nir_hash, sizeof(nir_hash));
      _mesa_blake3_update(&dxil_hash_ctx, spirv_hash, sizeof(spirv_hash));
      _mesa_blake3_update(&dxil_hash_ctx, bindings_hash, sizeof(bindings_hash));
      _mesa_blake3_final(&dxil_hash_ctx, dxil_hash);

      mesa_shader_stage stage;

      ret = dzn_pipeline_cache_lookup_dxil_shader(cache, dxil_hash, &stage, shader);
      if (ret != VK_SUCCESS)
         goto out;

      if (stage != MESA_SHADER_NONE) {
         assert(stage == MESA_SHADER_COMPUTE);
         d3d12_compute_pipeline_state_stream_new_desc(stream_desc, CS, D3D12_SHADER_BYTECODE, cs);
         *cs = *shader;
         dzn_pipeline_cache_add_compute_pipeline(pipeline, cache, pipeline_hash, dxil_hash);
         goto out;
      }
   }

   ret = dzn_pipeline_compile_shader(device, nir, 0, shader);
   if (ret != VK_SUCCESS)
      goto out;

   d3d12_compute_pipeline_state_stream_new_desc(stream_desc, CS, D3D12_SHADER_BYTECODE, cs);
   *cs = *shader;

   if (cache) {
      dzn_pipeline_cache_add_dxil_shader(cache, dxil_hash, MESA_SHADER_COMPUTE, shader);
      dzn_pipeline_cache_add_compute_pipeline(pipeline, cache, pipeline_hash, dxil_hash);
   }

out:
   ralloc_free(nir);
   return ret;
}

static VkResult
dzn_compute_pipeline_create(struct dzn_device *device,
                            VkPipelineCache cache,
                            const VkComputePipelineCreateInfo *pCreateInfo,
                            const VkAllocationCallbacks *pAllocator,
                            VkPipeline *out)
{
   VK_FROM_HANDLE(dzn_pipeline_layout, layout, pCreateInfo->layout);
   VK_FROM_HANDLE(vk_pipeline_cache, pcache, cache);

   struct dzn_compute_pipeline *pipeline =
      vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*pipeline), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!pipeline)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   uintptr_t state_buf[MAX_COMPUTE_PIPELINE_STATE_STREAM_SIZE / sizeof(uintptr_t)];
   D3D12_PIPELINE_STATE_STREAM_DESC stream_desc = {
      .pPipelineStateSubobjectStream = state_buf,
   };

   dzn_pipeline_init(&pipeline->base, device,
                     VK_PIPELINE_BIND_POINT_COMPUTE,
                     vk_compute_pipeline_create_flags(pCreateInfo),
                     layout, &stream_desc);

   D3D12_SHADER_BYTECODE shader = { 0 };
   VkResult ret =
      dzn_compute_pipeline_compile_shader(device, pipeline, pcache, layout,
                                          &stream_desc, &shader, pCreateInfo);
   if (ret != VK_SUCCESS)
      goto out;

   if (FAILED(dzn_pipeline_create_pso(device, pipeline->base.root.sig_hash, &stream_desc,
                                      &pipeline->base.state)))
      ret = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

out:
   free((void *)shader.pShaderBytecode);
   if (ret != VK_SUCCESS)
      dzn_compute_pipeline_destroy(pipeline, pAllocator);
   else
      *out = dzn_compute_pipeline_to_handle(pipeline);

   return ret;
}

ID3D12CommandSignature *
dzn_compute_pipeline_get_indirect_cmd_sig(struct dzn_compute_pipeline *pipeline)
{
   if (pipeline->indirect_cmd_sig)
      return pipeline->indirect_cmd_sig;

   struct dzn_device *device =
      container_of(pipeline->base.base.device, struct dzn_device, vk);

   D3D12_INDIRECT_ARGUMENT_DESC indirect_dispatch_args[] = {
      {
         .Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
         .Constant = {
            .RootParameterIndex = pipeline->base.root.sysval_cbv_param_idx,
            .DestOffsetIn32BitValues = 0,
            .Num32BitValuesToSet = 3,
         },
      },
      {
         .Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
      },
   };

   D3D12_COMMAND_SIGNATURE_DESC indirect_dispatch_desc = {
      .ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS) * 2,
      .NumArgumentDescs = ARRAY_SIZE(indirect_dispatch_args),
      .pArgumentDescs = indirect_dispatch_args,
   };

   HRESULT hres =
      ID3D12Device1_CreateCommandSignature(device->dev, &indirect_dispatch_desc,
                                           pipeline->base.root.sig,
                                           &IID_ID3D12CommandSignature,
                                           (void **)&pipeline->indirect_cmd_sig);
   if (FAILED(hres))
      return NULL;

   return pipeline->indirect_cmd_sig;
}

VKAPI_ATTR VkResult VKAPI_CALL
dzn_CreateComputePipelines(VkDevice dev,
                           VkPipelineCache pipelineCache,
                           uint32_t count,
                           const VkComputePipelineCreateInfo *pCreateInfos,
                           const VkAllocationCallbacks *pAllocator,
                           VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(dzn_device, device, dev);
   VkResult result = VK_SUCCESS;

   unsigned i;
   for (i = 0; i < count; i++) {
      result = dzn_compute_pipeline_create(device,
                                           pipelineCache,
                                           &pCreateInfos[i],
                                           pAllocator,
                                           &pPipelines[i]);
      if (result != VK_SUCCESS) {
         pPipelines[i] = VK_NULL_HANDLE;

         /* Bail out on the first error != VK_PIPELINE_COMPILE_REQUIRED_EX as it
          * is not obvious what error should be report upon 2 different failures.
          */
         if (result != VK_PIPELINE_COMPILE_REQUIRED)
            break;

         if (pCreateInfos[i].flags & VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT)
            break;
      }
   }

   for (; i < count; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   return result;
}

VKAPI_ATTR void VKAPI_CALL
dzn_DestroyPipeline(VkDevice device,
                    VkPipeline pipeline,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(dzn_pipeline, pipe, pipeline);

   if (!pipe)
      return;

   if (pipe->type == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      struct dzn_graphics_pipeline *gfx = container_of(pipe, struct dzn_graphics_pipeline, base);
      dzn_graphics_pipeline_destroy(gfx, pAllocator);
   } else {
      assert(pipe->type == VK_PIPELINE_BIND_POINT_COMPUTE);
      struct dzn_compute_pipeline *compute = container_of(pipe, struct dzn_compute_pipeline, base);
      dzn_compute_pipeline_destroy(compute, pAllocator);
   }
}
