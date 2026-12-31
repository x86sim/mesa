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

#include "spirv_to_dxil.h"
#include "nir_to_dxil.h"

#include "dxil_nir.h"
#include "dxil_nir_lower_int_samplers.h"
#include "dxil_validator.h"

#include "util/half_float.h"

static void
dzn_meta_compile_shader(struct dzn_device *device, nir_shader *nir,
                        D3D12_SHADER_BYTECODE *slot)
{
   struct dzn_instance *instance =
      container_of(device->vk.physical->instance, struct dzn_instance, vk);
   struct dzn_physical_device *pdev =
      container_of(device->vk.physical, struct dzn_physical_device, vk);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   if ((instance->debug_flags & DZN_DEBUG_NIR) &&
       (instance->debug_flags & DZN_DEBUG_INTERNAL))
      nir_print_shader(nir, stderr);

   struct nir_to_dxil_options opts = {
      .environment = DXIL_ENVIRONMENT_VULKAN,
      .shader_model_max = dzn_get_shader_model(pdev),
#ifdef _WIN32
      .validator_version_max = dxil_get_validator_version(instance->dxil_validator),
#endif
   };
   struct blob dxil_blob;
   ASSERTED bool ret = nir_to_dxil(nir, &opts, NULL, &dxil_blob);
   assert(ret);

#ifdef _WIN32
   char *err = NULL;
   bool res = dxil_validate_module(instance->dxil_validator,
                                   dxil_blob.data,
                                   dxil_blob.size, &err);

   if ((instance->debug_flags & DZN_DEBUG_DXIL) &&
       (instance->debug_flags & DZN_DEBUG_INTERNAL)) {
      char *disasm = dxil_disasm_module(instance->dxil_validator,
                                        dxil_blob.data,
                                        dxil_blob.size);
      if (disasm) {
         fprintf(stderr,
                 "== BEGIN SHADER ============================================\n"
                 "%s\n"
                 "== END SHADER ==============================================\n",
                  disasm);
         ralloc_free(disasm);
      }
   }

   if ((instance->debug_flags & DZN_DEBUG_DXIL) &&
       (instance->debug_flags & DZN_DEBUG_INTERNAL) &&
       !res && !(instance->debug_flags & DZN_DEBUG_EXPERIMENTAL)) {
      fprintf(stderr,
            "== VALIDATION ERROR =============================================\n"
            "%s\n"
            "== END ==========================================================\n",
            err ? err : "unknown");
      ralloc_free(err);
   }
   assert(res || (instance->debug_flags & DZN_DEBUG_EXPERIMENTAL));
#endif

   void *data;
   size_t size;
   blob_finish_get_buffer(&dxil_blob, &data, &size);
   slot->pShaderBytecode = data;
   slot->BytecodeLength = size;
}

#define DZN_META_INDIRECT_DRAW_MAX_PARAM_COUNT 5

static void
dzn_meta_indirect_draw_finish(struct dzn_device *device, struct dzn_indirect_draw_type type)
{
   struct dzn_meta_indirect_draw *meta = &device->indirect_draws[type.value];

   if (meta->root_sig)
      ID3D12RootSignature_Release(meta->root_sig);

   if (meta->pipeline_state)
      ID3D12PipelineState_Release(meta->pipeline_state);
}

static VkResult
dzn_meta_indirect_draw_init(struct dzn_device *device,
                            struct dzn_indirect_draw_type type)
{
   struct dzn_meta_indirect_draw *meta = &device->indirect_draws[type.value];
   struct dzn_instance *instance =
      container_of(device->vk.physical->instance, struct dzn_instance, vk);
   VkResult ret = VK_SUCCESS;

   glsl_type_singleton_init_or_ref();

   nir_shader *nir = dzn_nir_indirect_draw_shader(type);
   uint32_t shader_params_size =
      type.triangle_fan_primitive_restart ?
      sizeof(struct dzn_indirect_draw_triangle_fan_prim_restart_rewrite_params) :
      type.triangle_fan ?
      sizeof(struct dzn_indirect_draw_triangle_fan_rewrite_params) :
      sizeof(struct dzn_indirect_draw_rewrite_params);

   uint32_t root_param_count = 0;
   D3D12_ROOT_PARAMETER1 root_params[DZN_META_INDIRECT_DRAW_MAX_PARAM_COUNT];

   root_params[root_param_count++] = (D3D12_ROOT_PARAMETER1) {
      .ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
      .Constants = {
         .ShaderRegister = 0,
         .RegisterSpace = 0,
         .Num32BitValues = shader_params_size / 4,
      },
      .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
   };

   root_params[root_param_count++] = (D3D12_ROOT_PARAMETER1) {
      .ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV,
      .Descriptor = {
         .ShaderRegister = 1,
         .RegisterSpace = 0,
         .Flags = D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
      },
      .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
   };

   root_params[root_param_count++] = (D3D12_ROOT_PARAMETER1) {
      .ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV,
      .Descriptor = {
         .ShaderRegister = 2,
         .RegisterSpace = 0,
         .Flags = D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
      },
      .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
   };

   if (type.indirect_count) {
      root_params[root_param_count++] = (D3D12_ROOT_PARAMETER1) {
         .ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV,
         .Descriptor = {
            .ShaderRegister = 3,
            .RegisterSpace = 0,
            .Flags = D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
         },
         .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
      };
   }


   if (type.triangle_fan) {
      root_params[root_param_count++] = (D3D12_ROOT_PARAMETER1) {
         .ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV,
         .Descriptor = {
            .ShaderRegister = 4,
            .RegisterSpace = 0,
            .Flags = D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
         },
         .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
      };
   }

   assert(root_param_count <= ARRAY_SIZE(root_params));

   D3D12_VERSIONED_ROOT_SIGNATURE_DESC root_sig_desc = {
      .Version = D3D_ROOT_SIGNATURE_VERSION_1_1,
      .Desc_1_1 = {
         .NumParameters = root_param_count,
         .pParameters = root_params,
         .Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE,
      },
   };

   D3D12_COMPUTE_PIPELINE_STATE_DESC desc = {
      .Flags = D3D12_PIPELINE_STATE_FLAG_NONE,
   };

   meta->root_sig =
      dzn_device_create_root_sig(device, &root_sig_desc);
   if (!meta->root_sig) {
      ret = vk_error(instance, VK_ERROR_INITIALIZATION_FAILED);
      goto out;
   }

   desc.pRootSignature = meta->root_sig;
   dzn_meta_compile_shader(device, nir, &desc.CS);
   assert(desc.CS.pShaderBytecode);

   if (FAILED(ID3D12Device1_CreateComputePipelineState(device->dev, &desc,
                                                       &IID_ID3D12PipelineState,
                                                       (void **)&meta->pipeline_state)))
      ret = vk_error(instance, VK_ERROR_INITIALIZATION_FAILED);

out:
   free((void *)desc.CS.pShaderBytecode);
   ralloc_free(nir);
   glsl_type_singleton_decref();

   return ret;
}

static void
dzn_meta_compute_stats_finish(struct dzn_device *device)
{
   struct dzn_meta_compute_stats *meta = &device->compute_stats;

   if (meta->root_sig)
      ID3D12RootSignature_Release(meta->root_sig);

   if (meta->pipeline_state)
      ID3D12PipelineState_Release(meta->pipeline_state);
}

static VkResult
dzn_meta_compute_stats_init(struct dzn_device *device)
{
   struct dzn_meta_compute_stats *meta = &device->compute_stats;
   struct dzn_physical_device *pdev =
      container_of(device->vk.physical, struct dzn_physical_device, vk);
   struct dzn_instance *instance =
      container_of(device->vk.physical->instance, struct dzn_instance, vk);
   VkResult ret = VK_SUCCESS;

   glsl_type_singleton_init_or_ref();

   nir_shader_compiler_options nir_opts;
   unsigned supported_int_sizes = pdev->options1.Int64ShaderOps ? (32 | 64) : 32;
   dxil_get_nir_compiler_options(&nir_opts, dzn_get_shader_model(pdev), supported_int_sizes, 32);
   nir_shader *nir = dzn_nir_compute_stats_shader(&nir_opts);
   D3D12_ROOT_PARAMETER1 root_params[] = {
      {
         .ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
         .Constants = { .ShaderRegister = 0, .Num32BitValues = sizeof(struct dzn_compute_stats_params) / 4 },
         .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
      },
      {
         .ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV,
         .Descriptor = { .ShaderRegister = 1 },
         .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
      },
      {
         .ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV,
         .Descriptor = { .ShaderRegister = 2 },
         .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
      },
   };
   D3D12_VERSIONED_ROOT_SIGNATURE_DESC root_sig_desc = {
      .Version = D3D_ROOT_SIGNATURE_VERSION_1_1,
      .Desc_1_1 = {
         .NumParameters = ARRAY_SIZE(root_params),
         .pParameters = root_params,
      },
   };
   D3D12_COMPUTE_PIPELINE_STATE_DESC desc = { 0 };

   meta->root_sig = dzn_device_create_root_sig(device, &root_sig_desc);
   if (!meta->root_sig) {
      ret = vk_error(instance, VK_ERROR_INITIALIZATION_FAILED);
      goto out;
   }

   desc.pRootSignature = meta->root_sig;
   dzn_meta_compile_shader(device, nir, &desc.CS);
   assert(desc.CS.pShaderBytecode);

   if (FAILED(ID3D12Device1_CreateComputePipelineState(device->dev, &desc,
                                                       &IID_ID3D12PipelineState,
                                                       (void **)&meta->pipeline_state)))
      ret = vk_error(instance, VK_ERROR_INITIALIZATION_FAILED);

out:
   free((void *)desc.CS.pShaderBytecode);
   ralloc_free(nir);
   glsl_type_singleton_decref();

   return ret;
}

#define DZN_META_TRIANGLE_FAN_REWRITE_IDX_MAX_PARAM_COUNT 4

static void
dzn_meta_triangle_fan_rewrite_index_finish(struct dzn_device *device,
                                           enum dzn_index_type old_index_type)
{
   struct dzn_meta_triangle_fan_rewrite_index *meta =
      &device->triangle_fan[old_index_type];

   if (meta->root_sig)
      ID3D12RootSignature_Release(meta->root_sig);
   if (meta->pipeline_state)
      ID3D12PipelineState_Release(meta->pipeline_state);
   if (meta->cmd_sig)
      ID3D12CommandSignature_Release(meta->cmd_sig);
}

static VkResult
dzn_meta_triangle_fan_rewrite_index_init(struct dzn_device *device,
                                         enum dzn_index_type old_index_type)
{
   struct dzn_meta_triangle_fan_rewrite_index *meta =
      &device->triangle_fan[old_index_type];
   struct dzn_instance *instance =
      container_of(device->vk.physical->instance, struct dzn_instance, vk);
   VkResult ret = VK_SUCCESS;

   glsl_type_singleton_init_or_ref();

   uint8_t old_index_size = dzn_index_size(old_index_type);
   bool prim_restart =
      old_index_type == DZN_INDEX_2B_WITH_PRIM_RESTART ||
      old_index_type == DZN_INDEX_4B_WITH_PRIM_RESTART;

   nir_shader *nir =
      prim_restart ?
      dzn_nir_triangle_fan_prim_restart_rewrite_index_shader(old_index_size) :
      dzn_nir_triangle_fan_rewrite_index_shader(old_index_size);

   uint32_t root_param_count = 0;
   D3D12_ROOT_PARAMETER1 root_params[DZN_META_TRIANGLE_FAN_REWRITE_IDX_MAX_PARAM_COUNT];

   root_params[root_param_count++] = (D3D12_ROOT_PARAMETER1) {
      .ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV,
      .Descriptor = {
         .ShaderRegister = 1,
         .RegisterSpace = 0,
         .Flags = D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
      },
      .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
   };

   uint32_t params_size =
      prim_restart ?
      sizeof(struct dzn_triangle_fan_prim_restart_rewrite_index_params) :
      sizeof(struct dzn_triangle_fan_rewrite_index_params);

   root_params[root_param_count++] = (D3D12_ROOT_PARAMETER1) {
      .ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
      .Constants = {
         .ShaderRegister = 0,
         .RegisterSpace = 0,
         .Num32BitValues = params_size / 4,
      },
      .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
   };

   if (old_index_type != DZN_NO_INDEX) {
      root_params[root_param_count++] = (D3D12_ROOT_PARAMETER1) {
         .ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV,
         .Descriptor = {
            .ShaderRegister = 2,
            .RegisterSpace = 0,
            .Flags = D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
         },
         .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
      };
   }

   if (prim_restart) {
      root_params[root_param_count++] = (D3D12_ROOT_PARAMETER1) {
         .ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV,
         .Descriptor = {
            .ShaderRegister = 3,
            .RegisterSpace = 0,
            .Flags = D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
         },
         .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
      };
   }

   assert(root_param_count <= ARRAY_SIZE(root_params));

   D3D12_VERSIONED_ROOT_SIGNATURE_DESC root_sig_desc = {
      .Version = D3D_ROOT_SIGNATURE_VERSION_1_1,
      .Desc_1_1 = {
         .NumParameters = root_param_count,
         .pParameters = root_params,
         .Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE,
      },
   };

   D3D12_COMPUTE_PIPELINE_STATE_DESC desc = {
      .Flags = D3D12_PIPELINE_STATE_FLAG_NONE,
   };

   uint32_t cmd_arg_count = 0;
   D3D12_INDIRECT_ARGUMENT_DESC cmd_args[4];

   cmd_args[cmd_arg_count++] = (D3D12_INDIRECT_ARGUMENT_DESC) {
      .Type = D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
      .UnorderedAccessView = {
         .RootParameterIndex = 0,
      },
   };

   cmd_args[cmd_arg_count++] = (D3D12_INDIRECT_ARGUMENT_DESC) {
      .Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
      .Constant = {
         .RootParameterIndex = 1,
         .DestOffsetIn32BitValues = 0,
         .Num32BitValuesToSet = params_size / 4,
      },
   };

   if (prim_restart) {
      cmd_args[cmd_arg_count++] = (D3D12_INDIRECT_ARGUMENT_DESC) {
         .Type = D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
         .UnorderedAccessView = {
            .RootParameterIndex = 3,
         },
      };
   }

   cmd_args[cmd_arg_count++] = (D3D12_INDIRECT_ARGUMENT_DESC) {
      .Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
   };

   assert(cmd_arg_count <= ARRAY_SIZE(cmd_args));

   uint32_t exec_params_size =
      prim_restart ?
      sizeof(struct dzn_indirect_triangle_fan_prim_restart_rewrite_index_exec_params) :
      sizeof(struct dzn_indirect_triangle_fan_rewrite_index_exec_params);

   D3D12_COMMAND_SIGNATURE_DESC cmd_sig_desc = {
      .ByteStride = exec_params_size,
      .NumArgumentDescs = cmd_arg_count,
      .pArgumentDescs = cmd_args,
   };

   assert((cmd_sig_desc.ByteStride & 7) == 0);

   meta->root_sig = dzn_device_create_root_sig(device, &root_sig_desc);
   if (!meta->root_sig) {
      ret = vk_error(instance, VK_ERROR_INITIALIZATION_FAILED);
      goto out;
   }


   desc.pRootSignature = meta->root_sig;
   dzn_meta_compile_shader(device, nir, &desc.CS);

   if (FAILED(ID3D12Device1_CreateComputePipelineState(device->dev, &desc,
                                                       &IID_ID3D12PipelineState,
                                                       (void **)&meta->pipeline_state))) {
      ret = vk_error(instance, VK_ERROR_INITIALIZATION_FAILED);
      goto out;
   }

   if (FAILED(ID3D12Device1_CreateCommandSignature(device->dev, &cmd_sig_desc,
                                                   meta->root_sig,
                                                   &IID_ID3D12CommandSignature,
                                                   (void **)&meta->cmd_sig)))
      ret = vk_error(instance, VK_ERROR_INITIALIZATION_FAILED);

out:
   free((void *)desc.CS.pShaderBytecode);
   ralloc_free(nir);
   glsl_type_singleton_decref();

   return ret;
}

static bool
dzn_meta_compile_and_copy_shader(struct dzn_device *device, nir_shader *nir,
                                 D3D12_SHADER_BYTECODE *slot)
{
   D3D12_SHADER_BYTECODE bc = { 0 };
   dzn_meta_compile_shader(device, nir, &bc);
   if (!bc.pShaderBytecode || !bc.BytecodeLength) {
      free((void *)bc.pShaderBytecode);
      return false;
   }

   void *bytecode =
      vk_alloc(&device->vk.alloc, bc.BytecodeLength, 8,
               VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (bytecode) {
      memcpy(bytecode, bc.pShaderBytecode, bc.BytecodeLength);
      slot->pShaderBytecode = bytecode;
      slot->BytecodeLength = bc.BytecodeLength;
   }
   free((void *)bc.pShaderBytecode);
   return bytecode != NULL;
}

static const D3D12_SHADER_BYTECODE *
dzn_meta_blits_get_vs(struct dzn_device *device)
{
   struct dzn_meta_blits *meta = &device->blits;

   mtx_lock(&meta->shaders_lock);

   if (meta->vs.pShaderBytecode == NULL) {
      nir_shader *nir = dzn_nir_blit_vs();

      NIR_PASS(_, nir, nir_lower_system_values);

      gl_system_value system_values[] = {
         SYSTEM_VALUE_FIRST_VERTEX,
         SYSTEM_VALUE_BASE_VERTEX,
      };

      NIR_PASS(_, nir, dxil_nir_lower_system_values_to_zero, system_values,
                ARRAY_SIZE(system_values));

      dzn_meta_compile_and_copy_shader(device, nir, &meta->vs);
      ralloc_free(nir);
   }

   const D3D12_SHADER_BYTECODE *out =
      meta->vs.pShaderBytecode ? &meta->vs : NULL;

   mtx_unlock(&meta->shaders_lock);

   return out;
}

static const D3D12_SHADER_BYTECODE *
dzn_meta_blits_get_fs(struct dzn_device *device,
                      const struct dzn_nir_blit_info *info)
{
   struct dzn_meta_blits *meta = &device->blits;
   D3D12_SHADER_BYTECODE *out = NULL;

   mtx_lock(&meta->shaders_lock);

   STATIC_ASSERT(sizeof(struct dzn_nir_blit_info) == sizeof(uint32_t));

   const void *key = (const void *)(uintptr_t)info->hash_key;
   struct hash_entry *he = _mesa_hash_table_search(meta->fs, key);

   if (!he) {
      nir_shader *nir = dzn_nir_blit_fs(info);

      if (info->out_type != GLSL_TYPE_FLOAT) {
         dxil_wrap_sampler_state wrap_state = {
            .is_int_sampler = 1,
            .is_linear_filtering = 0,
            .skip_boundary_conditions = 1,
         };
         dxil_lower_sample_to_txf_for_integer_tex(nir, 1, &wrap_state, NULL, 0);
      }

      D3D12_SHADER_BYTECODE bc;

      dzn_meta_compile_shader(device, nir, &bc);

      out = vk_alloc(&device->vk.alloc,
                     sizeof(D3D12_SHADER_BYTECODE) + bc.BytecodeLength, 8,
                     VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      if (out) {
         out->pShaderBytecode = out + 1;
         memcpy((void *)out->pShaderBytecode, bc.pShaderBytecode, bc.BytecodeLength);
         out->BytecodeLength = bc.BytecodeLength;
         if (!_mesa_hash_table_insert(meta->fs, key, out)) {
            vk_free(&device->vk.alloc, out);
            out = NULL;
         }
      }
      free((void *)bc.pShaderBytecode);
      ralloc_free(nir);
   } else {
      out = he->data;
   }

   mtx_unlock(&meta->shaders_lock);

   return out;
}

static void
dzn_meta_blit_destroy(struct dzn_device *device, struct dzn_meta_blit *blit)
{
   if (!blit)
      return;

   if (blit->root_sig)
      ID3D12RootSignature_Release(blit->root_sig);
   if (blit->pipeline_state)
      ID3D12PipelineState_Release(blit->pipeline_state);

   vk_free(&device->vk.alloc, blit);
}

/* x86sim: the bits of each channel of a UNORM blit destination whose channels all have as many, 0 for any other
 * format (dzn_nir_blit_info::unorm_bits). DZN_UNORM_ROUNDING=false: 0. */
static unsigned
dzn_unorm_bits(DXGI_FORMAT fmt)
{
   if (!debug_get_bool_option("DZN_UNORM_ROUNDING", true))
      return 0;
   switch (fmt) {
   case DXGI_FORMAT_R8_UNORM:
   case DXGI_FORMAT_A8_UNORM:
   case DXGI_FORMAT_R8G8_UNORM:
   case DXGI_FORMAT_R8G8B8A8_UNORM:
   case DXGI_FORMAT_B8G8R8A8_UNORM:
   case DXGI_FORMAT_B8G8R8X8_UNORM:
      return 8;
   case DXGI_FORMAT_R16_UNORM:
   case DXGI_FORMAT_R16G16_UNORM:
   case DXGI_FORMAT_R16G16B16A16_UNORM:
      return 16;
   default:
      return 0;
   }
}

static struct dzn_meta_blit *
dzn_meta_blit_create(struct dzn_device *device, const struct dzn_meta_blit_key *key)
{
   struct dzn_meta_blit *blit =
      vk_zalloc(&device->vk.alloc, sizeof(*blit), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);

   if (!blit)
      return NULL;

   D3D12_DESCRIPTOR_RANGE1 ranges[] = {
      {
         .RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
         .NumDescriptors = 1,
         .BaseShaderRegister = 0,
         .RegisterSpace = 0,
         .Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_STATIC_KEEPING_BUFFER_BOUNDS_CHECKS,
         .OffsetInDescriptorsFromTableStart = 0,
      },
   };
   D3D12_DESCRIPTOR_RANGE1 sampler_ranges[] = {
      {
         .RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
         .NumDescriptors = 1,
         .BaseShaderRegister = 0,
         .RegisterSpace = 0,
         .Flags = 0,
         .OffsetInDescriptorsFromTableStart = 0,
      },
   };

   D3D12_STATIC_SAMPLER_DESC samplers[] = {
      {
         .Filter = key->linear_filter ?
                   D3D12_FILTER_MIN_MAG_MIP_LINEAR :
                   D3D12_FILTER_MIN_MAG_MIP_POINT,
         .AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
         .AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
         .AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
         .MipLODBias = 0,
         .MaxAnisotropy = 0,
         .MinLOD = 0,
         .MaxLOD = D3D12_FLOAT32_MAX,
         .ShaderRegister = 0,
         .RegisterSpace = 0,
         .ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL,
      },
   };

   D3D12_ROOT_PARAMETER1 root_params[4] = {
      {
         .ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
         .DescriptorTable = {
            .NumDescriptorRanges = ARRAY_SIZE(ranges),
            .pDescriptorRanges = ranges,
         },
         .ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL,
      },
      {
         .ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
         .Constants = {
            .ShaderRegister = 0,
            .RegisterSpace = 0,
            .Num32BitValues = 17,
         },
         .ShaderVisibility = D3D12_SHADER_VISIBILITY_VERTEX,
      },
      {
         .ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
         .DescriptorTable = {
            .NumDescriptorRanges = ARRAY_SIZE(sampler_ranges),
            .pDescriptorRanges = sampler_ranges,
         },
         .ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL,
      },
      {
         .ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
         .Constants = {
            .ShaderRegister = 0,
            .RegisterSpace = 0,
            .Num32BitValues = 1,
         },
         .ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL,
      },
   };
   uint32_t num_root_params = 2;

   uint32_t samples = key->resolve_mode == dzn_blit_resolve_none ?
      key->samples : 1;
   D3D12_GRAPHICS_PIPELINE_STATE_DESC desc = {
      .SampleMask = (1ULL << samples) - 1,
      .RasterizerState = {
         .FillMode = D3D12_FILL_MODE_SOLID,
         .CullMode = D3D12_CULL_MODE_NONE,
         .DepthClipEnable = true,
      },
      .PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
      .SampleDesc = {
         .Count = samples,
         .Quality = 0,
      },
      .Flags = D3D12_PIPELINE_STATE_FLAG_NONE,
   };

   struct dzn_nir_blit_info blit_fs_info = {
      .src_samples = key->samples,
      .loc = key->loc,
      .out_type = key->out_type,
      .sampler_dim = key->sampler_dim,
      .src_is_array = key->src_is_array,
      .resolve_mode = key->resolve_mode,
      .stencil_fallback = key->loc == FRAG_RESULT_STENCIL && key->stencil_bit != 0xf,
      .unorm_bits = key->loc == FRAG_RESULT_DATA0 ? dzn_unorm_bits(key->out_format) : 0,
      .exchange_red_blue = key->exchange_red_blue,
      .padding = 0,
   };

   D3D12_VERSIONED_ROOT_SIGNATURE_DESC root_sig_desc = {
      .Version = D3D_ROOT_SIGNATURE_VERSION_1_1,
      .Desc_1_1 = {
         .NumParameters = num_root_params,
         .pParameters = root_params,
         .NumStaticSamplers = ARRAY_SIZE(samplers),
         .pStaticSamplers = samplers,
         .Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE,
      },
   };

   if (!device->support_static_samplers) {
      root_sig_desc.Desc_1_1.NumStaticSamplers = 0;
      root_sig_desc.Desc_1_1.NumParameters = 3;
   }

   /* Don't need fs constants unless we're doing the stencil fallback */
   if (blit_fs_info.stencil_fallback) {
      if (device->support_static_samplers) {
         root_params[2] = root_params[3];
         root_sig_desc.Desc_1_1.NumParameters = 3;
      } else {
         root_sig_desc.Desc_1_1.NumParameters = 4;
      }
   }

   blit->root_sig = dzn_device_create_root_sig(device, &root_sig_desc);
   if (!blit->root_sig) {
      dzn_meta_blit_destroy(device, blit);
      return NULL;
   }

   desc.pRootSignature = blit->root_sig;

   const D3D12_SHADER_BYTECODE *vs, *fs;

   vs = dzn_meta_blits_get_vs(device);
   if (!vs) {
      dzn_meta_blit_destroy(device, blit);
      return NULL;
   }

   desc.VS = *vs;
   assert(desc.VS.pShaderBytecode);

   fs = dzn_meta_blits_get_fs(device, &blit_fs_info);
   if (!fs) {
      dzn_meta_blit_destroy(device, blit);
      return NULL;
   }

   desc.PS = *fs;
   assert(desc.PS.pShaderBytecode);

   assert(key->loc == FRAG_RESULT_DATA0 ||
          key->loc == FRAG_RESULT_DEPTH ||
          key->loc == FRAG_RESULT_STENCIL);

   if (key->loc == FRAG_RESULT_DATA0) {
      desc.NumRenderTargets = 1;
      desc.RTVFormats[0] = key->out_format;
      desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xf;
   } else {
      desc.DSVFormat = key->out_format;
      if (key->loc == FRAG_RESULT_DEPTH) {
         desc.DepthStencilState.DepthEnable = true;
         desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
         desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
      } else {
         assert(key->loc == FRAG_RESULT_STENCIL);
         desc.DepthStencilState.StencilEnable = true;
         desc.DepthStencilState.StencilWriteMask = key->stencil_bit == 0xf ? 0xff : (1 << key->stencil_bit);
         desc.DepthStencilState.FrontFace.StencilFailOp = D3D12_STENCIL_OP_REPLACE;
         desc.DepthStencilState.FrontFace.StencilDepthFailOp = D3D12_STENCIL_OP_REPLACE;
         desc.DepthStencilState.FrontFace.StencilPassOp = D3D12_STENCIL_OP_REPLACE;
         desc.DepthStencilState.FrontFace.StencilFunc = D3D12_COMPARISON_FUNC_ALWAYS;
         desc.DepthStencilState.BackFace = desc.DepthStencilState.FrontFace;
      }
   }

   if (FAILED(ID3D12Device1_CreateGraphicsPipelineState(device->dev, &desc,
                                                        &IID_ID3D12PipelineState,
                                                        (void **)&blit->pipeline_state))) {
      dzn_meta_blit_destroy(device, blit);
      return NULL;
   }

   return blit;
}

const struct dzn_meta_blit *
dzn_meta_blits_get_context(struct dzn_device *device,
                           const struct dzn_meta_blit_key *key)
{
   struct dzn_meta_blit *out = NULL;

   STATIC_ASSERT(sizeof(*key) == sizeof(uint64_t));

   mtx_lock(&device->blits.contexts_lock);

   out =
      _mesa_hash_table_u64_search(device->blits.contexts, key->u64);
   if (!out) {
      out = dzn_meta_blit_create(device, key);

      if (out)
         _mesa_hash_table_u64_insert(device->blits.contexts, key->u64, out);
   }

   mtx_unlock(&device->blits.contexts_lock);

   return out;
}

static void
dzn_meta_blits_finish(struct dzn_device *device)
{
   struct dzn_meta_blits *meta = &device->blits;

   vk_free(&device->vk.alloc, (void *)meta->vs.pShaderBytecode);

   if (meta->fs) {
      hash_table_foreach(meta->fs, he)
         vk_free(&device->vk.alloc, he->data);
      _mesa_hash_table_destroy(meta->fs, NULL);
   }

   if (meta->contexts) {
      hash_table_foreach(&meta->contexts->table, he)
         dzn_meta_blit_destroy(device, he->data);
      _mesa_hash_table_u64_destroy(meta->contexts);
   }

   mtx_destroy(&meta->shaders_lock);
   mtx_destroy(&meta->contexts_lock);
}

static VkResult
dzn_meta_blits_init(struct dzn_device *device)
{
   struct dzn_instance *instance =
      container_of(device->vk.physical->instance, struct dzn_instance, vk);
   struct dzn_meta_blits *meta = &device->blits;

   mtx_init(&meta->shaders_lock, mtx_plain);
   mtx_init(&meta->contexts_lock, mtx_plain);

   meta->fs = _mesa_hash_table_create_u32_keys(NULL);
   if (!meta->fs)
      return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);

   meta->contexts = _mesa_hash_table_u64_create(NULL);
   if (!meta->contexts)
      return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);

   return VK_SUCCESS;
}

static VkResult
dzn_meta_clears_init_shaders_locked(struct dzn_device *device, bool is_sint)
{
   struct dzn_meta_clears *meta = &device->clears;
   struct dzn_instance *instance =
      container_of(device->vk.physical->instance, struct dzn_instance, vk);

   if (!meta->root_sig) {
      D3D12_ROOT_PARAMETER1 root_param = {
         .ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
         .Constants = {
            .ShaderRegister = 0,
            .RegisterSpace = 0,
            .Num32BitValues = 4,
         },
         .ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL,
      };
      D3D12_VERSIONED_ROOT_SIGNATURE_DESC root_sig_desc = {
         .Version = D3D_ROOT_SIGNATURE_VERSION_1_1,
         .Desc_1_1 = {
            .NumParameters = 1,
            .pParameters = &root_param,
            .Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE,
         },
      };

      meta->root_sig = dzn_device_create_root_sig(device, &root_sig_desc);
      if (!meta->root_sig)
         return vk_error(instance, VK_ERROR_INITIALIZATION_FAILED);
   }

   if (!meta->psos) {
      meta->psos = _mesa_hash_table_u64_create(NULL);
      if (!meta->psos)
         return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   if (!meta->vs.pShaderBytecode) {
      glsl_type_singleton_init_or_ref();
      nir_shader *nir = dzn_nir_clear_vs();

      NIR_PASS(_, nir, nir_lower_system_values);

      gl_system_value system_values[] = {
         SYSTEM_VALUE_FIRST_VERTEX,
         SYSTEM_VALUE_BASE_VERTEX,
      };
      NIR_PASS(_, nir, dxil_nir_lower_system_values_to_zero, system_values,
               ARRAY_SIZE(system_values));

      bool ok = dzn_meta_compile_and_copy_shader(device, nir, &meta->vs);
      ralloc_free(nir);
      glsl_type_singleton_decref();
      if (!ok)
         return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   D3D12_SHADER_BYTECODE *fs = &meta->fs[is_sint];
   if (!fs->pShaderBytecode) {
      glsl_type_singleton_init_or_ref();
      nir_shader *nir =
         dzn_nir_clear_fs(is_sint ? GLSL_TYPE_INT : GLSL_TYPE_UINT);
      bool ok = dzn_meta_compile_and_copy_shader(device, nir, fs);
      ralloc_free(nir);
      glsl_type_singleton_decref();
      if (!ok)
         return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   return VK_SUCCESS;
}

ID3D12PipelineState *
dzn_meta_clears_get_pso(struct dzn_device *device,
                        const struct dzn_meta_clear_key *key,
                        ID3D12RootSignature **root_sig)
{
   struct dzn_meta_clears *meta = &device->clears;
   ID3D12PipelineState *pso = NULL;

   uint64_t key_u64;
   STATIC_ASSERT(sizeof(*key) == sizeof(key_u64));
   memcpy(&key_u64, key, sizeof(key_u64));
   assert(key_u64 != 0);

   *root_sig = NULL;
   mtx_lock(&meta->lock);

   if (meta->psos)
      pso = _mesa_hash_table_u64_search(meta->psos, key_u64);

   if (!pso &&
       dzn_meta_clears_init_shaders_locked(device, key->is_sint) == VK_SUCCESS) {
      D3D12_GRAPHICS_PIPELINE_STATE_DESC desc = {
         .pRootSignature = meta->root_sig,
         .VS = meta->vs,
         .PS = meta->fs[key->is_sint],
         .BlendState = {
            .RenderTarget[0] = {
               .RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL,
            },
         },
         .SampleMask = D3D12_DEFAULT_SAMPLE_MASK,
         .RasterizerState = {
            .FillMode = D3D12_FILL_MODE_SOLID,
            .CullMode = D3D12_CULL_MODE_NONE,
            .DepthClipEnable = true,
         },
         .PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
         .NumRenderTargets = 1,
         .RTVFormats = { key->out_format },
         .SampleDesc = {
            .Count = key->samples,
            .Quality = 0,
         },
         .Flags = D3D12_PIPELINE_STATE_FLAG_NONE,
      };

      if (SUCCEEDED(ID3D12Device1_CreateGraphicsPipelineState(device->dev, &desc,
                                                              &IID_ID3D12PipelineState,
                                                              (void **)&pso))) {
         _mesa_hash_table_u64_insert(meta->psos, key_u64, pso);
      }
   }

   if (pso)
      *root_sig = meta->root_sig;

   mtx_unlock(&meta->lock);
   return pso;
}

static void
dzn_meta_clears_finish(struct dzn_device *device)
{
   struct dzn_meta_clears *meta = &device->clears;

   if (meta->root_sig)
      ID3D12RootSignature_Release(meta->root_sig);

   vk_free(&device->vk.alloc, (void *)meta->vs.pShaderBytecode);
   for (uint32_t i = 0; i < ARRAY_SIZE(meta->fs); i++)
      vk_free(&device->vk.alloc, (void *)meta->fs[i].pShaderBytecode);

   if (meta->psos) {
      hash_table_foreach(&meta->psos->table, he)
         ID3D12PipelineState_Release((ID3D12PipelineState *)he->data);
      _mesa_hash_table_u64_destroy(meta->psos);
   }

   mtx_destroy(&meta->lock);
}

void
dzn_meta_finish(struct dzn_device *device)
{
   dzn_meta_compute_stats_finish(device);

   for (uint32_t i = 0; i < ARRAY_SIZE(device->triangle_fan); i++)
      dzn_meta_triangle_fan_rewrite_index_finish(device, i);

   for (uint32_t i = 0; i < ARRAY_SIZE(device->indirect_draws); i++)
      dzn_meta_indirect_draw_finish(device, (struct dzn_indirect_draw_type) { .value = i });

   dzn_meta_clears_finish(device);
   dzn_meta_blits_finish(device);
}

static void
dzn_meta_f2f16_probe(const void *data)
{
   /* Ties, what is next to them, and both ends of the range, for normal and for denormal results */
   static const uint32_t vals[] = {
      0x3f801000, 0x3f803000, 0xbf801000, 0xbf803000, 0x3f801001, 0x3f802fff, 0xbf800fff,
      0x33000000, 0x33000001, 0x33800000, 0x33c00000, 0xb3c00000, 0x34200000, 0x387fc000,
      0x387fe000, 0x477fefff, 0x477ff000, 0xc77ff000, 0x7f7fffff, 0x7f800000, 0x7fc00000,
      0x80000000, 0x3eaaaaab, 0xc0490fdb,
   };
   struct dzn_device *device = (struct dzn_device *)data;
   struct dzn_physical_device *pdev =
      container_of(device->vk.physical, struct dzn_physical_device, vk);

   if (!pdev->options4.Native16BitShaderOpsSupported)
      return;

   ID3D12Resource *buf = NULL;
   ID3D12RootSignature *root_sig = NULL;
   ID3D12PipelineState *pso = NULL;
   ID3D12CommandQueue *queue = NULL;
   ID3D12CommandAllocator *alloc = NULL;
   ID3D12GraphicsCommandList *cmdlist = NULL;
   ID3D12Fence *fence = NULL;
   D3D12_COMPUTE_PIPELINE_STATE_DESC desc = { 0 };
   uint32_t *map = NULL;

   glsl_type_singleton_init_or_ref();

   nir_shader_compiler_options nir_opts;
   dxil_get_nir_compiler_options(&nir_opts, dzn_get_shader_model(pdev), 16 | 32, 16 | 32);
   nir_shader *nir = dzn_nir_f2f16_shader(&nir_opts, ARRAY_SIZE(vals));

   D3D12_ROOT_PARAMETER1 root_param = {
      .ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV,
      .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
   };
   D3D12_VERSIONED_ROOT_SIGNATURE_DESC root_sig_desc = {
      .Version = D3D_ROOT_SIGNATURE_VERSION_1_1,
      .Desc_1_1 = {
         .NumParameters = 1,
         .pParameters = &root_param,
      },
   };
   D3D12_COMMAND_QUEUE_DESC queue_desc = { .Type = D3D12_COMMAND_LIST_TYPE_COMPUTE };
   D3D12_HEAP_PROPERTIES heap_props =
      dzn_ID3D12Device4_GetCustomHeapProperties(device->dev, 0, D3D12_HEAP_TYPE_READBACK);
   D3D12_RESOURCE_DESC buf_desc = {
      .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
      .Width = sizeof(vals),
      .Height = 1,
      .DepthOrArraySize = 1,
      .MipLevels = 1,
      .Format = DXGI_FORMAT_UNKNOWN,
      .SampleDesc = { .Count = 1 },
      .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
      .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
   };

   root_sig = dzn_device_create_root_sig(device, &root_sig_desc);
   if (!root_sig)
      goto out;

   desc.pRootSignature = root_sig;
   dzn_meta_compile_shader(device, nir, &desc.CS);

   if (FAILED(ID3D12Device1_CreateComputePipelineState(device->dev, &desc, &IID_ID3D12PipelineState,
                                                       (void **)&pso)) ||
       FAILED(ID3D12Device1_CreateCommittedResource(device->dev, &heap_props, D3D12_HEAP_FLAG_NONE,
                                                    &buf_desc, D3D12_RESOURCE_STATE_COMMON, NULL,
                                                    &IID_ID3D12Resource, (void **)&buf)) ||
       FAILED(ID3D12Resource_Map(buf, 0, NULL, (void **)&map)) ||
       FAILED(ID3D12Device1_CreateCommandQueue(device->dev, &queue_desc, &IID_ID3D12CommandQueue,
                                               (void **)&queue)) ||
       FAILED(ID3D12Device1_CreateCommandAllocator(device->dev, queue_desc.Type,
                                                   &IID_ID3D12CommandAllocator, (void **)&alloc)) ||
       FAILED(ID3D12Device1_CreateCommandList(device->dev, 0, queue_desc.Type, alloc, pso,
                                              &IID_ID3D12GraphicsCommandList, (void **)&cmdlist)) ||
       FAILED(ID3D12Device1_CreateFence(device->dev, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence,
                                        (void **)&fence)))
      goto out;

   memcpy(map, vals, sizeof(vals));
   ID3D12GraphicsCommandList_SetComputeRootSignature(cmdlist, root_sig);
   ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(cmdlist, 0, ID3D12Resource_GetGPUVirtualAddress(buf));
   ID3D12GraphicsCommandList_Dispatch(cmdlist, 1, 1, 1);
   if (FAILED(ID3D12GraphicsCommandList_Close(cmdlist)))
      goto out;

   ID3D12CommandQueue_ExecuteCommandLists(queue, 1, (ID3D12CommandList **)&cmdlist);
   if (FAILED(ID3D12CommandQueue_Signal(queue, fence, 1)) ||
       FAILED(ID3D12Fence_SetEventOnCompletion(fence, 1, NULL)) ||
       FAILED(ID3D12Device1_GetDeviceRemovedReason(device->dev)))
      goto out;

   bool to_even = true;
   for (unsigned i = 0; i < ARRAY_SIZE(vals); i++) {
      const uint16_t want = _mesa_float_to_half(uif(vals[i]));
      const bool nan = (want & 0x7fff) > 0x7c00;
      to_even &= nan ? (map[i] & 0x7fff) > 0x7c00 : map[i] == want;
   }
   device->f2f16.to_even = to_even;

out:
   if (fence)
      ID3D12Fence_Release(fence);
   if (cmdlist)
      ID3D12GraphicsCommandList_Release(cmdlist);
   if (alloc)
      ID3D12CommandAllocator_Release(alloc);
   if (queue)
      ID3D12CommandQueue_Release(queue);
   if (buf)
      ID3D12Resource_Release(buf);
   if (pso)
      ID3D12PipelineState_Release(pso);
   if (root_sig)
      ID3D12RootSignature_Release(root_sig);
   free((void *)desc.CS.pShaderBytecode);
   ralloc_free(nir);
   glsl_type_singleton_decref();
}

/* Whether the GPU rounds a conversion to a 16-bit float to nearest even. Asked the first time a shader wants that:
 * without it, each conversion takes 15 instructions.
 */
bool
dzn_device_f2f16_rounds_to_even(struct dzn_device *device)
{
   util_call_once_data(&device->f2f16.once, dzn_meta_f2f16_probe, device);
   return device->f2f16.to_even;
}

VkResult
dzn_meta_init(struct dzn_device *device)
{
   struct dzn_physical_device *pdev = container_of(device->vk.physical, struct dzn_physical_device, vk);
   mtx_init(&device->clears.lock, mtx_plain);

   VkResult result = dzn_meta_blits_init(device);
   if (result != VK_SUCCESS)
      return result;

   if (device->vk.enabled_features.pipelineStatisticsQuery) {
      result = dzn_meta_compute_stats_init(device);
      if (result != VK_SUCCESS)
         return result;
   }

   for (uint32_t i = 0; i < ARRAY_SIZE(device->indirect_draws); i++) {
      struct dzn_indirect_draw_type type = { .value = i };
      if (type.triangle_fan_primitive_restart && !type.triangle_fan)
         continue;
      if (type.triangle_fan && pdev->options15.TriangleFanSupported)
         continue;
      if (type.draw_params && pdev->options21.ExtendedCommandInfoSupported)
         continue;
      if (type.draw_id && pdev->options21.ExecuteIndirectTier >= D3D12_EXECUTE_INDIRECT_TIER_1_1)
         continue;
      result = dzn_meta_indirect_draw_init(device, type);
      if (result != VK_SUCCESS)
         return result;
   }

   if (!pdev->options15.TriangleFanSupported) {
      for (uint32_t i = 0; i < ARRAY_SIZE(device->triangle_fan); i++) {
         result = dzn_meta_triangle_fan_rewrite_index_init(device, i);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   return VK_SUCCESS;
}
