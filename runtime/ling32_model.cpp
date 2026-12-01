#include "runtime/ling32_runtime.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "kernels/rocm/ling32_kernels.h"

namespace gufo::models::ling32_air {
namespace {

int ToLing32Type(core::GgmlType type) {
  switch (type) {
    case core::GgmlType::kF32:
      return LING32_TYPE_F32;
    case core::GgmlType::kF16:
      return LING32_TYPE_F16;
    case core::GgmlType::kQ4_0:
      return LING32_TYPE_Q4_0;
    case core::GgmlType::kQ8_0:
      return LING32_TYPE_Q8_0;
    case core::GgmlType::kQ4_K:
      return LING32_TYPE_Q4_K;
    case core::GgmlType::kQ5_K:
      return LING32_TYPE_Q5_K;
    case core::GgmlType::kQ6_K:
      return LING32_TYPE_Q6_K;
    case core::GgmlType::kBF16:
      return LING32_TYPE_BF16;
    default:
      return -1;
  }
}

std::vector<std::uint64_t> ReadUintArray(const core::GgufReader& r,
                                         std::string_view key,
                                         std::size_t count,
                                         std::uint64_t fallback) {
  std::vector<std::uint64_t> out(count, fallback);
  const auto* mv = r.FindMetadata(key);
  if (mv == nullptr) return out;
  if (const auto* u64 = std::get_if<std::vector<std::uint64_t>>(&mv->value)) {
    for (std::size_t i = 0; i < std::min(count, u64->size()); ++i)
      out[i] = (*u64)[i];
  } else if (const auto* i64 =
                 std::get_if<std::vector<std::int64_t>>(&mv->value)) {
    for (std::size_t i = 0; i < std::min(count, i64->size()); ++i)
      out[i] = static_cast<std::uint64_t>((*i64)[i]);
  } else if (const auto* sv = std::get_if<std::uint64_t>(&mv->value)) {
    std::fill(out.begin(), out.end(), *sv);
  }
  return out;
}

std::vector<float> ReadFloatArray(const core::GgufReader& r,
                                  std::string_view key, std::size_t count,
                                  float fallback) {
  std::vector<float> out(count, fallback);
  const auto* mv = r.FindMetadata(key);
  if (mv == nullptr) return out;
  if (const auto* dv = std::get_if<std::vector<double>>(&mv->value)) {
    for (std::size_t i = 0; i < std::min(count, dv->size()); ++i)
      out[i] = static_cast<float>((*dv)[i]);
  } else if (const auto* d = std::get_if<double>(&mv->value)) {
    std::fill(out.begin(), out.end(), static_cast<float>(*d));
  }
  return out;
}

bool ParseConfig(const core::GgufReader& r, Config* cfg, std::string* error) {
  if (r.GetMetadataString("general.architecture").value_or("") !=
      "bailingmoe3") {
    if (error) *error = "ling32air: GGUF architecture is not bailingmoe3";
    return false;
  }
  cfg->block_count = r.GetMetadataUint32("bailingmoe3.block_count").value_or(0);
  cfg->nextn_layers =
      r.GetMetadataUint32("bailingmoe3.nextn_predict_layers").value_or(0);
  if (cfg->block_count <= cfg->nextn_layers) {
    if (error) *error = "ling32air: invalid block_count / nextn_predict_layers";
    return false;
  }
  cfg->n_layer = cfg->block_count - cfg->nextn_layers;
  cfg->context_length =
      r.GetMetadataUint32("bailingmoe3.context_length").value_or(262144);
  cfg->d_model =
      r.GetMetadataUint32("bailingmoe3.embedding_length").value_or(2560);
  cfg->d_ff =
      r.GetMetadataUint32("bailingmoe3.feed_forward_length").value_or(6144);
  cfg->n_head =
      r.GetMetadataUint32("bailingmoe3.attention.head_count").value_or(32);
  cfg->n_vocab = r.GetMetadataUint32("bailingmoe3.vocab_size").value_or(0);
  if (cfg->n_vocab == 0) {
    const auto* emb = r.FindTensor("token_embd.weight");
    if (emb != nullptr && emb->dimensions.size() >= 2) {
      cfg->n_vocab = static_cast<std::uint32_t>(emb->dimensions[1]);
    }
  }
  cfg->leading_dense =
      r.GetMetadataUint32("bailingmoe3.leading_dense_block_count").value_or(2);

  cfg->kda_head_dim =
      r.GetMetadataUint32("bailingmoe3.kda.head_dim").value_or(128);
  cfg->kda_d_inner = cfg->n_head * cfg->kda_head_dim;
  cfg->ssm_d_conv =
      r.GetMetadataUint32("bailingmoe3.ssm.conv_kernel").value_or(4);
  cfg->kda_gate_lower_bound =
      r.GetMetadataFloat32("bailingmoe3.kda.gate_lower_bound").value_or(-5.0f);

  cfg->kv_lora_rank =
      r.GetMetadataUint32("bailingmoe3.attention.kv_lora_rank").value_or(512);
  cfg->qk_rope_head_dim =
      r.GetMetadataUint32("bailingmoe3.rope.dimension_count").value_or(64);
  cfg->qk_head_dim =
      r.GetMetadataUint32("bailingmoe3.attention.key_length_mla").value_or(192);
  cfg->qk_nope_head_dim = cfg->qk_head_dim - cfg->qk_rope_head_dim;
  cfg->v_head_dim =
      r.GetMetadataUint32("bailingmoe3.attention.value_length_mla")
          .value_or(128);
  cfg->mla_dk = cfg->kv_lora_rank + cfg->qk_rope_head_dim;
  cfg->rope_freq_base =
      r.GetMetadataFloat32("bailingmoe3.rope.freq_base").value_or(6000000.0f);
  cfg->rms_norm_eps =
      r.GetMetadataFloat32("bailingmoe3.attention.layer_norm_rms_epsilon")
          .value_or(1e-6f);

  cfg->n_expert =
      r.GetMetadataUint32("bailingmoe3.expert_count").value_or(512);
  cfg->n_expert_used =
      r.GetMetadataUint32("bailingmoe3.expert_used_count").value_or(8);
  cfg->n_group =
      r.GetMetadataUint32("bailingmoe3.expert_group_count").value_or(8);
  cfg->topk_group =
      r.GetMetadataUint32("bailingmoe3.expert_group_used_count").value_or(4);
  cfg->d_ff_exp =
      r.GetMetadataUint32("bailingmoe3.expert_feed_forward_length")
          .value_or(768);
  cfg->d_ff_shexp =
      r.GetMetadataUint32("bailingmoe3.expert_shared_feed_forward_length")
          .value_or(cfg->d_ff_exp);
  cfg->expert_weights_norm =
      r.GetMetadataBool("bailingmoe3.expert_weights_norm").value_or(true);
  cfg->expert_weights_scale =
      r.GetMetadataFloat32("bailingmoe3.expert_weights_scale").value_or(2.5f);

  if (cfg->kda_head_dim != 128 || cfg->ssm_d_conv != 4 ||
      cfg->kv_lora_rank != 512 || cfg->qk_rope_head_dim != 64 ||
      cfg->qk_nope_head_dim != 128 || cfg->v_head_dim != 128) {
    if (error) *error = "ling32air: unsupported KDA/MLA head dimensions";
    return false;
  }

  const auto head_kv = ReadUintArray(r, "bailingmoe3.attention.head_count_kv",
                                     cfg->block_count, 1);
  cfg->is_kda.resize(cfg->block_count, false);
  cfg->n_kda_layers = 0;
  cfg->n_mla_layers = 0;
  for (std::uint32_t il = 0; il < cfg->n_layer; ++il) {
    cfg->is_kda[il] = (head_kv[il] == 0);
    if (cfg->is_kda[il])
      ++cfg->n_kda_layers;
    else
      ++cfg->n_mla_layers;
  }
  cfg->swiglu_clamp_exp =
      ReadFloatArray(r, "bailingmoe3.swiglu_clamp_exp", cfg->block_count, 0.0f);
  cfg->swiglu_clamp_shexp = ReadFloatArray(r, "bailingmoe3.swiglu_clamp_shexp",
                                           cfg->block_count, 0.0f);
  return true;
}

struct PendingUpload {
  const core::GgufTensorInfo* info = nullptr;
  DeviceTensor* dst = nullptr;
};

bool QueueTensor(const core::GgufReader& r, const std::string& name,
                 bool required, std::vector<PendingUpload>* list,
                 DeviceTensor* dst, std::string* error) {
  const auto* t = r.FindTensor(name);
  if (t == nullptr) {
    if (!required) return true;
    if (error) *error = "ling32air: missing required tensor " + name;
    return false;
  }
  const int ltype = ToLing32Type(t->type);
  if (ltype < 0) {
    if (error) {
      *error = "ling32air: unsupported ggml type " +
               std::string(core::ToString(t->type)) + " for tensor " + name;
    }
    return false;
  }
  dst->type = ltype;
  dst->bytes = t->size_bytes;
  list->push_back(PendingUpload{t, dst});
  return true;
}

}  // namespace

Model::~Model() {
  for (void* p : owned_allocs_) {
    if (p != nullptr) (void)hipFree(p);
  }
}

std::unique_ptr<Model> Model::Load(const std::filesystem::path& gguf_path,
                                   std::string* error) {
  auto reader = core::GgufReader::OpenFile(gguf_path, error);
  if (reader == nullptr) return nullptr;

  std::unique_ptr<Model> model(new Model());
  if (!ParseConfig(*reader, &model->config_, error)) return nullptr;

  model->tokenizer_ = Tokenizer::Load(*reader, error);
  if (model->tokenizer_ == nullptr) return nullptr;

  const auto& cfg = model->config_;
  std::vector<PendingUpload> uploads;
  uploads.reserve(cfg.block_count * 24 + 8);

  if (!QueueTensor(*reader, "token_embd.weight", true, &uploads,
                   &model->tok_embd_, error) ||
      !QueueTensor(*reader, "output_norm.weight", true, &uploads,
                   &model->output_norm_, error)) {
    return nullptr;
  }
  if (reader->HasTensor("output.weight")) {
    if (!QueueTensor(*reader, "output.weight", true, &uploads, &model->output_,
                     error)) {
      return nullptr;
    }
  } else {
    // Tied embeddings fallback.
    model->output_.type = model->tok_embd_.type;
    model->output_.bytes = model->tok_embd_.bytes;
  }

  model->layers_.resize(cfg.n_layer);
  std::uint32_t kda_idx = 0;
  std::uint32_t mla_idx = 0;

  for (std::uint32_t il = 0; il < cfg.n_layer; ++il) {
    auto& L = model->layers_[il];
    const std::string p = "blk." + std::to_string(il) + ".";
    L.is_kda = cfg.is_kda[il];
    L.is_dense_ffn = (il < cfg.leading_dense);
    L.state_index = L.is_kda ? kda_idx++ : mla_idx++;
    L.clamp_exp = cfg.swiglu_clamp_exp[il];
    L.clamp_shexp = cfg.swiglu_clamp_shexp[il];

    if (!QueueTensor(*reader, p + "attn_norm.weight", true, &uploads,
                     &L.attn_norm, error)) {
      return nullptr;
    }
    if (L.is_kda) {
      if (!QueueTensor(*reader, p + "attn_q.weight", true, &uploads, &L.wq,
                       error) ||
          !QueueTensor(*reader, p + "attn_k.weight", true, &uploads, &L.wk,
                       error) ||
          !QueueTensor(*reader, p + "attn_v.weight", true, &uploads, &L.wv,
                       error) ||
          !QueueTensor(*reader, p + "ssm_conv1d_q.weight", true, &uploads,
                       &L.ssm_conv1d_q, error) ||
          !QueueTensor(*reader, p + "ssm_conv1d_k.weight", true, &uploads,
                       &L.ssm_conv1d_k, error) ||
          !QueueTensor(*reader, p + "ssm_conv1d_v.weight", true, &uploads,
                       &L.ssm_conv1d_v, error) ||
          !QueueTensor(*reader, p + "ssm_f_a.weight", true, &uploads,
                       &L.ssm_f_a, error) ||
          !QueueTensor(*reader, p + "ssm_g_a.weight", true, &uploads,
                       &L.ssm_g_a, error) ||
          !QueueTensor(*reader, p + "ssm_beta.weight", true, &uploads,
                       &L.ssm_beta, error) ||
          !QueueTensor(*reader, p + "ssm_a", true, &uploads, &L.ssm_a, error) ||
          !QueueTensor(*reader, p + "ssm_dt.bias", true, &uploads, &L.ssm_dt_b,
                       error) ||
          !QueueTensor(*reader, p + "ssm_norm.weight", true, &uploads,
                       &L.ssm_norm, error) ||
          !QueueTensor(*reader, p + "attn_output.weight", true, &uploads, &L.wo,
                       error)) {
        return nullptr;
      }
    } else {
      if (!QueueTensor(*reader, p + "attn_q.weight", true, &uploads, &L.wq,
                       error) ||
          !QueueTensor(*reader, p + "attn_kv_a_mqa.weight", true, &uploads,
                       &L.wkv_a_mqa, error) ||
          !QueueTensor(*reader, p + "attn_kv_a_norm.weight", true, &uploads,
                       &L.attn_kv_a_norm, error) ||
          !QueueTensor(*reader, p + "attn_k_b.weight", true, &uploads, &L.wk_b,
                       error) ||
          !QueueTensor(*reader, p + "attn_v_b.weight", true, &uploads, &L.wv_b,
                       error) ||
          !QueueTensor(*reader, p + "attn_gate.weight", true, &uploads,
                       &L.attn_gate, error) ||
          !QueueTensor(*reader, p + "attn_output.weight", true, &uploads, &L.wo,
                       error)) {
        return nullptr;
      }
    }

    if (!QueueTensor(*reader, p + "ffn_norm.weight", true, &uploads,
                     &L.ffn_norm, error)) {
      return nullptr;
    }
    if (L.is_dense_ffn) {
      if (!QueueTensor(*reader, p + "ffn_gate.weight", true, &uploads,
                       &L.ffn_gate, error) ||
          !QueueTensor(*reader, p + "ffn_up.weight", true, &uploads, &L.ffn_up,
                       error) ||
          !QueueTensor(*reader, p + "ffn_down.weight", true, &uploads,
                       &L.ffn_down, error)) {
        return nullptr;
      }
    } else {
      if (!QueueTensor(*reader, p + "ffn_gate_inp.weight", true, &uploads,
                       &L.ffn_gate_inp, error) ||
          !QueueTensor(*reader, p + "exp_probs_b.bias", true, &uploads,
                       &L.exp_probs_b, error) ||
          !QueueTensor(*reader, p + "ffn_gate_exps.weight", true, &uploads,
                       &L.ffn_gate_exps, error) ||
          !QueueTensor(*reader, p + "ffn_up_exps.weight", true, &uploads,
                       &L.ffn_up_exps, error) ||
          !QueueTensor(*reader, p + "ffn_down_exps.weight", true, &uploads,
                       &L.ffn_down_exps, error) ||
          !QueueTensor(*reader, p + "ffn_gate_shexp.weight", true, &uploads,
                       &L.ffn_gate_shexp, error) ||
          !QueueTensor(*reader, p + "ffn_up_shexp.weight", true, &uploads,
                       &L.ffn_up_shexp, error) ||
          !QueueTensor(*reader, p + "ffn_down_shexp.weight", true, &uploads,
                       &L.ffn_down_shexp, error)) {
        return nullptr;
      }
      L.exp_gate_bytes = L.ffn_gate_exps.bytes / cfg.n_expert;
      L.exp_up_bytes = L.ffn_up_exps.bytes / cfg.n_expert;
      L.exp_down_bytes = L.ffn_down_exps.bytes / cfg.n_expert;
    }
  }

  // Optional MTP layer (blk.42) — check presence for Phase 6.
  if (cfg.nextn_layers >= 1) {
    const std::string mp = "blk." + std::to_string(cfg.n_layer) + ".";
    if (reader->HasTensor(mp + "nextn.eh_proj.weight")) {
      auto& M = model->mtp_layer_;
      M.is_kda = false;
      M.is_dense_ffn = false;
      M.clamp_exp = cfg.swiglu_clamp_exp[cfg.n_layer];
      M.clamp_shexp = cfg.swiglu_clamp_shexp[cfg.n_layer];
      if (QueueTensor(*reader, mp + "attn_norm.weight", true, &uploads,
                      &M.attn_norm, error) &&
          QueueTensor(*reader, mp + "attn_q.weight", true, &uploads, &M.wq,
                      error) &&
          QueueTensor(*reader, mp + "attn_kv_a_mqa.weight", true, &uploads,
                      &M.wkv_a_mqa, error) &&
          QueueTensor(*reader, mp + "attn_kv_a_norm.weight", true, &uploads,
                      &M.attn_kv_a_norm, error) &&
          QueueTensor(*reader, mp + "attn_k_b.weight", true, &uploads, &M.wk_b,
                      error) &&
          QueueTensor(*reader, mp + "attn_v_b.weight", true, &uploads, &M.wv_b,
                      error) &&
          QueueTensor(*reader, mp + "attn_gate.weight", true, &uploads,
                      &M.attn_gate, error) &&
          QueueTensor(*reader, mp + "attn_output.weight", true, &uploads, &M.wo,
                      error) &&
          QueueTensor(*reader, mp + "ffn_norm.weight", true, &uploads,
                      &M.ffn_norm, error) &&
          QueueTensor(*reader, mp + "ffn_gate_inp.weight", true, &uploads,
                      &M.ffn_gate_inp, error) &&
          QueueTensor(*reader, mp + "exp_probs_b.bias", true, &uploads,
                      &M.exp_probs_b, error) &&
          QueueTensor(*reader, mp + "ffn_gate_exps.weight", true, &uploads,
                      &M.ffn_gate_exps, error) &&
          QueueTensor(*reader, mp + "ffn_up_exps.weight", true, &uploads,
                      &M.ffn_up_exps, error) &&
          QueueTensor(*reader, mp + "ffn_down_exps.weight", true, &uploads,
                      &M.ffn_down_exps, error) &&
          QueueTensor(*reader, mp + "ffn_gate_shexp.weight", true, &uploads,
                      &M.ffn_gate_shexp, error) &&
          QueueTensor(*reader, mp + "ffn_up_shexp.weight", true, &uploads,
                      &M.ffn_up_shexp, error) &&
          QueueTensor(*reader, mp + "ffn_down_shexp.weight", true, &uploads,
                      &M.ffn_down_shexp, error) &&
          QueueTensor(*reader, mp + "nextn.eh_proj.weight", true, &uploads,
                      &M.nextn_eh_proj, error) &&
          QueueTensor(*reader, mp + "nextn.enorm.weight", true, &uploads,
                      &M.nextn_enorm, error) &&
          QueueTensor(*reader, mp + "nextn.hnorm.weight", true, &uploads,
                      &M.nextn_hnorm, error) &&
          QueueTensor(*reader, mp + "layer_output_norm.weight", true, &uploads,
                      &M.layer_output_norm, error)) {
        M.exp_gate_bytes = M.ffn_gate_exps.bytes / cfg.n_expert;
        M.exp_up_bytes = M.ffn_up_exps.bytes / cfg.n_expert;
        M.exp_down_bytes = M.ffn_down_exps.bytes / cfg.n_expert;
        model->has_mtp_ = true;
      } else {
        return nullptr;
      }
    }
  }

  std::uint64_t total_bytes = 0;
  for (const auto& u : uploads) total_bytes += u.info->size_bytes;

  gufo::hip::WeightAllocator alloc(total_bytes);
  auto uploader =
      gufo::hip::WeightUpload::Create(reader->GetMappedRegions(), error);
  if (uploader == nullptr) return nullptr;

  model->owned_allocs_.reserve(uploads.size());
  for (auto& u : uploads) {
    void* dev = nullptr;
    const hipError_t herr = alloc.Allocate(&dev, u.info->size_bytes);
    if (herr != hipSuccess) {
      if (error) {
        *error = std::string("ling32air: GPU allocation failed for ") +
                 std::string(u.info->name) + ": " + hipGetErrorString(herr);
      }
      return nullptr;
    }
    model->owned_allocs_.push_back(dev);
    u.dst->ptr = dev;
    if (!uploader->CopyMapped(u.info->data, u.info->size_bytes, dev, error)) {
      return nullptr;
    }
  }
  if (!uploader->Finish(error)) return nullptr;

  if (model->output_.ptr == nullptr) {
    model->output_.ptr = model->tok_embd_.ptr;
  }

  // Build FP16 wk_b (transposed per head) and wv_b for non-absorbed Flash-MLA
  // prefill (7 MLA layers + optional MTP layer blk.42 = up to 64 MiB).
  const std::size_t kvb_bytes =
      static_cast<std::size_t>(cfg.n_head) * cfg.qk_nope_head_dim *
      cfg.kv_lora_rank * sizeof(std::uint16_t);
  auto kvb_type_supported = [](int t) {
    return t == LING32_TYPE_Q8_0 || t == LING32_TYPE_Q4_0 ||
           t == LING32_TYPE_F16 || t == LING32_TYPE_BF16 ||
           t == LING32_TYPE_F32;
  };
  auto build_kvb = [&](LayerWeights& L) -> bool {
    if (L.is_kda || !kvb_type_supported(L.wk_b.type) ||
        !kvb_type_supported(L.wv_b.type)) {
      return true;
    }
    void* wk16 = nullptr;
    void* wv16 = nullptr;
    if (hipMalloc(&wk16, kvb_bytes) != hipSuccess ||
        hipMalloc(&wv16, kvb_bytes) != hipSuccess) {
      if (wk16) (void)hipFree(wk16);
      if (wv16) (void)hipFree(wv16);
      if (error) *error = "ling32air: hipMalloc failed for Flash-MLA wk/wv F16";
      return false;
    }
    model->owned_allocs_.push_back(wk16);
    model->owned_allocs_.push_back(wv16);
    if (ling32_mla_build_kvb_f16_typed(L.wk_b.type, L.wk_b.ptr, L.wv_b.type,
                                       L.wv_b.ptr,
                                       static_cast<std::uint16_t*>(wk16),
                                       static_cast<std::uint16_t*>(wv16),
                                       nullptr) != 0) {
      if (error) *error = "ling32air: ling32_mla_build_kvb_f16_typed failed";
      return false;
    }
    L.wk_b_f16 = {wk16, LING32_TYPE_F16, kvb_bytes};
    L.wv_b_f16 = {wv16, LING32_TYPE_F16, kvb_bytes};
    total_bytes += 2 * kvb_bytes;
    return true;
  };
  for (auto& L : model->layers_) {
    if (!build_kvb(L)) return nullptr;
  }
  if (model->has_mtp_ && !build_kvb(model->mtp_layer_)) {
    return nullptr;
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    if (error) *error = "ling32air: Flash-MLA wk/wv sync failed";
    return nullptr;
  }

  model->weight_bytes_ = total_bytes;
  return model;
}

}  // namespace gufo::models::ling32_air
