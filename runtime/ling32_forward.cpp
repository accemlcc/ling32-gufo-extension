#include "runtime/ling32_runtime.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <limits>
#include <string>
#include <vector>

#include "kernels/rocm/ling32_kernels.h"

namespace gufo::models::ling32_air {
namespace {

constexpr std::uint32_t kChunkMax = LING32_GEMV_MAX_TOKENS;

template<typename T>
bool AllocBuf(T** ptr, std::size_t count, std::vector<void*>* owned,
              std::uint64_t* tracked_bytes, std::string* error) {
  const std::size_t bytes = std::max<std::size_t>(count, 1) * sizeof(T);
  void* raw = nullptr;
  const hipError_t err = gufo::hip::AllocateDevice(&raw, bytes);
  if (err != hipSuccess) {
    if (error) {
      *error = std::string("ling32air: AllocateDevice(") +
               std::to_string(bytes) + ") failed: " + hipGetErrorString(err);
    }
    return false;
  }
  owned->push_back(raw);
  *ptr = static_cast<T*>(raw);
  if (tracked_bytes) *tracked_bytes += bytes;
  return true;
}

bool CheckKernel(int rc, const char* op, std::string* error) {
  if (rc == 0) return true;
  if (error) *error = std::string("ling32air: kernel failed: ") + op;
  return false;
}

bool LaunchDense(const DeviceTensor& w, const float* x, float* y,
                 std::uint32_t m, std::uint32_t k, std::uint32_t n,
                 void* scratch, hipStream_t stream, const char* op,
                 std::string* error) {
  if (w.type == LING32_TYPE_F32 || w.type == LING32_TYPE_F16 ||
      w.type == LING32_TYPE_BF16) {
    return CheckKernel(
        ling32_gemv_float(w.type, w.ptr, x, y, m, k, n, stream), op, error);
  }
  return CheckKernel(
      ling32_gemv(w.type, w.ptr, x, y, m, k, n, scratch, stream), op, error);
}

bool LaunchGrouped(const DeviceTensor& w, const float* x, float* y,
                   std::uint32_t m, std::uint32_t k, std::uint32_t groups,
                   std::uint32_t n, std::uint64_t x_tok, std::uint64_t x_grp,
                   std::uint64_t y_tok, std::uint64_t y_grp, hipStream_t stream,
                   const char* op, std::string* error) {
  if (w.type == LING32_TYPE_Q8_0) {
    return CheckKernel(
        ling32_gemv_q8_0_grouped(w.ptr, x, y, m, k, groups, n, x_tok, x_grp,
                                 y_tok, y_grp, stream),
        op, error);
  }
  if (w.type == LING32_TYPE_Q4_0) {
    return CheckKernel(
        ling32_gemv_q4_0_grouped(w.ptr, x, y, m, k, groups, n, x_tok, x_grp,
                                 y_tok, y_grp, stream),
        op, error);
  }
  if (error) *error = std::string("ling32air: unsupported grouped type in ") + op;
  return false;
}

}  // namespace

Session::~Session() {
  if (stream_ != nullptr) {
    (void)hipStreamSynchronize(stream_);
    (void)hipStreamDestroy(stream_);
  }
  for (void* p : owned_allocs_) {
    if (p != nullptr) (void)hipFree(p);
  }
}

std::unique_ptr<Session> Session::Create(const Model& model,
                                         std::uint32_t max_context,
                                         std::string* error) {
  const auto& cfg = model.config();
  if (max_context == 0 || max_context > cfg.context_length) {
    max_context = cfg.context_length;
  }

  std::unique_ptr<Session> s(new Session(model, max_context));
  const hipError_t serr =
      hipStreamCreateWithFlags(&s->stream_, hipStreamNonBlocking);
  if (serr != hipSuccess) {
    if (error) {
      *error = std::string("ling32air: hipStreamCreateWithFlags failed: ") +
               hipGetErrorString(serr);
    }
    return nullptr;
  }

  // Persistent state: 7 MLA FP16 KV caches + 35 KDA recurrent/conv states.
  s->mla_kv_.resize(cfg.n_mla_layers, nullptr);
  const std::size_t mla_elems =
      static_cast<std::size_t>(max_context) * cfg.mla_dk;
  for (std::uint32_t i = 0; i < cfg.n_mla_layers; ++i) {
    if (!AllocBuf(&s->mla_kv_[i], mla_elems, &s->owned_allocs_, &s->state_bytes_,
                  error)) {
      return nullptr;
    }
  }

  s->kda_state_.resize(cfg.n_kda_layers, nullptr);
  s->kda_conv_q_.resize(cfg.n_kda_layers, nullptr);
  s->kda_conv_k_.resize(cfg.n_kda_layers, nullptr);
  s->kda_conv_v_.resize(cfg.n_kda_layers, nullptr);
  const std::size_t kda_state_elems =
      static_cast<std::size_t>(cfg.n_head) * cfg.kda_head_dim *
      cfg.kda_head_dim;
  const std::size_t kda_conv_elems =
      static_cast<std::size_t>(cfg.kda_d_inner) * (cfg.ssm_d_conv - 1);
  for (std::uint32_t i = 0; i < cfg.n_kda_layers; ++i) {
    if (!AllocBuf(&s->kda_state_[i], kda_state_elems, &s->owned_allocs_,
                  &s->state_bytes_, error) ||
        !AllocBuf(&s->kda_conv_q_[i], kda_conv_elems, &s->owned_allocs_,
                  &s->state_bytes_, error) ||
        !AllocBuf(&s->kda_conv_k_[i], kda_conv_elems, &s->owned_allocs_,
                  &s->state_bytes_, error) ||
        !AllocBuf(&s->kda_conv_v_[i], kda_conv_elems, &s->owned_allocs_,
                  &s->state_bytes_, error)) {
      return nullptr;
    }
  }

  // Scratch buffers for chunks up to kChunkMax = 16 tokens.
  const std::size_t q_dim = std::max<std::size_t>(
      cfg.kda_d_inner, static_cast<std::size_t>(cfg.n_head) * cfg.qk_head_dim);
  const std::size_t ffn_dim =
      std::max<std::size_t>(cfg.d_ff, cfg.d_ff_shexp);
  const std::size_t max_slots =
      static_cast<std::size_t>(kChunkMax) * cfg.n_expert_used;
  s->mla_work_floats_ = ling32_mla_attention_work(kChunkMax, cfg.n_head);

  std::uint8_t* gemv_raw = nullptr;
  if (!AllocBuf(&s->d_tokens_, kChunkMax, &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_pos_, kChunkMax, &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_hidden_, kChunkMax * cfg.d_model, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_norm_, kChunkMax * cfg.d_model, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_q_, kChunkMax * q_dim, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_k_, kChunkMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_v_, kChunkMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_q_conv_, kChunkMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_k_conv_, kChunkMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_v_conv_, kChunkMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_f_a_, kChunkMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_g_a_, kChunkMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_beta_, kChunkMax * cfg.n_head, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_attn_out_, kChunkMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_kva_, kChunkMax * cfg.mla_dk, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_q_abs_, kChunkMax * cfg.n_head * cfg.mla_dk,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_mla_ctx_, kChunkMax * cfg.n_head * cfg.kv_lora_rank,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_mla_work_, s->mla_work_floats_, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_ffn_mid_, kChunkMax * ffn_dim, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_router_logits_, kChunkMax * cfg.n_expert,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_expert_ids_, max_slots, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_expert_w_, max_slots, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_exp_gate_, max_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_up_, max_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_mid_, max_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_out_, max_slots * cfg.d_model, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_moe_sum_, kChunkMax * cfg.d_model, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_logits_, cfg.n_vocab, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&gemv_raw, ling32_gemv_scratch_bytes(), &s->owned_allocs_,
                nullptr, error)) {
    return nullptr;
  }
  s->d_gemv_scratch_ = gemv_raw;

  // Split-K GEMV counters must start zeroed.
  if (hipMemsetAsync(s->d_gemv_scratch_, 0, ling32_gemv_scratch_bytes(),
                     s->stream_) != hipSuccess) {
    if (error) *error = "ling32air: failed to zero gemv scratch";
    return nullptr;
  }

  if (!s->Reset(error)) return nullptr;
  return s;
}

bool Session::Reset(std::string* error) {
  const auto& cfg = model_.config();
  const std::size_t kda_state_bytes =
      static_cast<std::size_t>(cfg.n_head) * cfg.kda_head_dim *
      cfg.kda_head_dim * sizeof(float);
  const std::size_t kda_conv_bytes =
      static_cast<std::size_t>(cfg.kda_d_inner) * (cfg.ssm_d_conv - 1) *
      sizeof(float);

  for (std::uint32_t i = 0; i < cfg.n_kda_layers; ++i) {
    if (hipMemsetAsync(kda_state_[i], 0, kda_state_bytes, stream_) !=
            hipSuccess ||
        hipMemsetAsync(kda_conv_q_[i], 0, kda_conv_bytes, stream_) !=
            hipSuccess ||
        hipMemsetAsync(kda_conv_k_[i], 0, kda_conv_bytes, stream_) !=
            hipSuccess ||
        hipMemsetAsync(kda_conv_v_[i], 0, kda_conv_bytes, stream_) !=
            hipSuccess) {
      if (error) *error = "ling32air: failed to reset KDA states";
      return false;
    }
  }
  position_ = 0;
  history_.clear();
  last_logits_.clear();
  return true;
}

std::int32_t* Session::BeginRestore(std::uint32_t n) {
  history_.assign(n, 0);
  position_ = n;
  last_logits_.assign(model_.config().n_vocab, 0.0f);
  return history_.data();
}

bool Session::Prompt(std::span<const std::int32_t> tokens, std::string* error) {
  return Evaluate(tokens, &last_logits_, error);
}

bool Session::Step(std::int32_t token, std::string* error) {
  const std::int32_t arr[1] = {token};
  return Evaluate(std::span<const std::int32_t>(arr, 1), &last_logits_, error);
}

bool Session::Evaluate(std::span<const std::int32_t> tokens,
                       std::vector<float>* logits_out, std::string* error) {
  if (tokens.empty()) return true;
  if (position_ + tokens.size() > max_context_) {
    if (error) {
      *error = "ling32air: context limit exceeded (" +
               std::to_string(position_ + tokens.size()) + " > " +
               std::to_string(max_context_) + ")";
    }
    return false;
  }

  if (write_hook_ != nullptr) {
    write_hook_(write_hook_data_, position_,
                position_ + static_cast<std::uint32_t>(tokens.size()));
  }

  std::size_t offset = 0;
  while (offset < tokens.size()) {
    const std::size_t chunk =
        std::min<std::size_t>(kChunkMax, tokens.size() - offset);
    const bool is_last = (offset + chunk == tokens.size());
    if (!EvalChunk(tokens.subspan(offset, chunk),
                   position_ + static_cast<std::uint32_t>(offset),
                   is_last && logits_out != nullptr, logits_out, error)) {
      return false;
    }
    offset += chunk;
  }
  history_.insert(history_.end(), tokens.begin(), tokens.end());
  position_ += static_cast<std::uint32_t>(tokens.size());
  if (logits_out != nullptr && logits_out != &last_logits_) {
    last_logits_ = *logits_out;
  }
  return true;
}

bool Session::Step(std::int32_t token, std::vector<float>* logits_out,
                   std::int32_t* argmax_out, std::string* error) {
  std::vector<float> local_logits;
  std::vector<float>* target = logits_out ? logits_out : &local_logits;
  const std::int32_t arr[1] = {token};
  if (!Evaluate(std::span<const std::int32_t>(arr, 1), target, error)) {
    return false;
  }
  if (argmax_out != nullptr) {
    std::int32_t best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < target->size(); ++i) {
      if ((*target)[i] > best_val) {
        best_val = (*target)[i];
        best_id = static_cast<std::int32_t>(i);
      }
    }
    *argmax_out = best_id;
  }
  return true;
}

bool Session::EvalChunk(std::span<const std::int32_t> tokens,
                        std::uint32_t pos_start, bool compute_last_logits,
                        std::vector<float>* logits_out, std::string* error) {
  const auto& cfg = model_.config();
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());

  std::int32_t host_pos[kChunkMax];
  for (std::uint32_t i = 0; i < n; ++i) {
    host_pos[i] = static_cast<std::int32_t>(pos_start + i);
  }

  if (hipMemcpyAsync(d_tokens_, tokens.data(), n * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_) != hipSuccess ||
      hipMemcpyAsync(d_pos_, host_pos, n * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_) != hipSuccess) {
    if (error) *error = "ling32air: failed to copy chunk tokens/positions";
    return false;
  }

  if (model_.tok_embd().type != LING32_TYPE_Q8_0) {
    if (error) *error = "ling32air: token_embd.weight must be Q8_0";
    return false;
  }
  if (!CheckKernel(ling32_embed_q8_0(model_.tok_embd().ptr, d_tokens_, n,
                                     cfg.d_model, d_hidden_, stream_),
                   "embed_q8_0", error)) {
    return false;
  }

  const float mla_scale =
      1.0f / std::sqrt(static_cast<float>(cfg.qk_head_dim));
  const std::uint32_t n_slots = n * cfg.n_expert_used;
  const std::uint32_t max_cols = std::min<std::uint32_t>(n, kChunkMax);

  for (std::uint32_t il = 0; il < cfg.n_layer; ++il) {
    const auto& L = model_.layers()[il];

    // 1. Pre-attention RMSNorm
    if (!CheckKernel(
            ling32_rms_norm(d_hidden_, static_cast<const float*>(L.attn_norm.ptr),
                            d_norm_, n, cfg.d_model, cfg.d_model,
                            cfg.rms_norm_eps, stream_),
            "attn_norm", error)) {
      return false;
    }

    // 2. Hybrid attention: KDA (35 layers) or Gated MLA (7 layers)
    if (L.is_kda) {
      const std::uint32_t kidx = L.state_index;
      if (L.wq.type == L.wk.type && L.wq.type != LING32_TYPE_F32 &&
          L.wq.type != LING32_TYPE_F16 && L.wq.type != LING32_TYPE_BF16) {
        if (!CheckKernel(
                ling32_gemv_pair(L.wq.type, L.wq.ptr, d_q_, cfg.kda_d_inner,
                                 L.wk.ptr, d_k_, cfg.kda_d_inner, d_norm_,
                                 cfg.d_model, n, d_gemv_scratch_, stream_),
                "kda_qk", error)) {
          return false;
        }
      } else {
        if (!LaunchDense(L.wq, d_norm_, d_q_, cfg.kda_d_inner, cfg.d_model, n,
                         d_gemv_scratch_, stream_, "kda_q", error) ||
            !LaunchDense(L.wk, d_norm_, d_k_, cfg.kda_d_inner, cfg.d_model, n,
                         d_gemv_scratch_, stream_, "kda_k", error)) {
          return false;
        }
      }
      if (!LaunchDense(L.wv, d_norm_, d_v_, cfg.kda_d_inner, cfg.d_model, n,
                       d_gemv_scratch_, stream_, "kda_v", error)) {
        return false;
      }

      if (!CheckKernel(
              ling32_kda_conv1d_silu(
                  d_q_, static_cast<const float*>(L.ssm_conv1d_q.ptr),
                  kda_conv_q_[kidx], d_q_conv_, n, cfg.kda_d_inner, stream_),
              "kda_conv_q", error) ||
          !CheckKernel(
              ling32_kda_conv1d_silu(
                  d_k_, static_cast<const float*>(L.ssm_conv1d_k.ptr),
                  kda_conv_k_[kidx], d_k_conv_, n, cfg.kda_d_inner, stream_),
              "kda_conv_k", error) ||
          !CheckKernel(
              ling32_kda_conv1d_silu(
                  d_v_, static_cast<const float*>(L.ssm_conv1d_v.ptr),
                  kda_conv_v_[kidx], d_v_conv_, n, cfg.kda_d_inner, stream_),
              "kda_conv_v", error)) {
        return false;
      }

      if (L.ssm_f_a.type == L.ssm_g_a.type &&
          L.ssm_f_a.type != LING32_TYPE_F32 &&
          L.ssm_f_a.type != LING32_TYPE_F16 &&
          L.ssm_f_a.type != LING32_TYPE_BF16) {
        if (!CheckKernel(
                ling32_gemv_pair(L.ssm_f_a.type, L.ssm_f_a.ptr, d_f_a_,
                                 cfg.kda_d_inner, L.ssm_g_a.ptr, d_g_a_,
                                 cfg.kda_d_inner, d_norm_, cfg.d_model, n,
                                 d_gemv_scratch_, stream_),
                "kda_fg", error)) {
          return false;
        }
      } else {
        if (!LaunchDense(L.ssm_f_a, d_norm_, d_f_a_, cfg.kda_d_inner,
                         cfg.d_model, n, d_gemv_scratch_, stream_, "kda_f_a",
                         error) ||
            !LaunchDense(L.ssm_g_a, d_norm_, d_g_a_, cfg.kda_d_inner,
                         cfg.d_model, n, d_gemv_scratch_, stream_, "kda_g_a",
                         error)) {
          return false;
        }
      }

      if (!LaunchDense(L.ssm_beta, d_norm_, d_beta_, cfg.n_head, cfg.d_model, n,
                       d_gemv_scratch_, stream_, "kda_beta", error)) {
        return false;
      }

      if (!CheckKernel(
              ling32_kda_recurrence(
                  d_q_conv_, d_k_conv_, d_v_conv_, d_f_a_,
                  static_cast<const float*>(L.ssm_dt_b.ptr),
                  static_cast<const float*>(L.ssm_a.ptr), d_beta_, d_g_a_,
                  static_cast<const float*>(L.ssm_norm.ptr), kda_state_[kidx],
                  d_attn_out_, n, cfg.n_head, cfg.kda_gate_lower_bound,
                  cfg.rms_norm_eps, stream_),
              "kda_recurrence", error)) {
        return false;
      }

      if (!CheckKernel(
              ling32_gemv_add(L.wo.type, L.wo.ptr, d_attn_out_, d_hidden_,
                              d_hidden_, cfg.d_model, cfg.kda_d_inner, n,
                              d_gemv_scratch_, stream_),
              "kda_wo_add", error)) {
        return false;
      }
    } else {
      const std::uint32_t midx = L.state_index;
      const std::uint32_t q_total = cfg.n_head * cfg.qk_head_dim;  // 6144
      if (L.wq.type == L.wkv_a_mqa.type && L.wq.type != LING32_TYPE_F32 &&
          L.wq.type != LING32_TYPE_F16 && L.wq.type != LING32_TYPE_BF16) {
        if (!CheckKernel(
                ling32_gemv_pair(L.wq.type, L.wq.ptr, d_q_, q_total,
                                 L.wkv_a_mqa.ptr, d_kva_, cfg.mla_dk, d_norm_,
                                 cfg.d_model, n, d_gemv_scratch_, stream_),
                "mla_q_kva", error)) {
          return false;
        }
      } else {
        if (!LaunchDense(L.wq, d_norm_, d_q_, q_total, cfg.d_model, n,
                         d_gemv_scratch_, stream_, "mla_q", error) ||
            !LaunchDense(L.wkv_a_mqa, d_norm_, d_kva_, cfg.mla_dk, cfg.d_model,
                         n, d_gemv_scratch_, stream_, "mla_kva", error)) {
          return false;
        }
      }

      if (!CheckKernel(
              ling32_mla_kv_prep_store(
                  d_kva_, static_cast<const float*>(L.attn_kv_a_norm.ptr),
                  mla_kv_[midx], max_context_, d_pos_, nullptr, n,
                  cfg.kv_lora_rank, cfg.qk_rope_head_dim, cfg.rope_freq_base,
                  cfg.rms_norm_eps, stream_),
              "mla_kv_prep_store", error)) {
        return false;
      }

      if (!LaunchGrouped(L.wk_b, d_q_, d_q_abs_, cfg.kv_lora_rank,
                         cfg.qk_nope_head_dim, cfg.n_head, n, q_total,
                         cfg.qk_head_dim,
                         static_cast<std::uint64_t>(cfg.n_head) * cfg.mla_dk,
                         cfg.mla_dk, stream_, "mla_wk_b", error)) {
        return false;
      }

      if (!CheckKernel(
              ling32_mrope_neox(
                  d_q_, d_pos_, nullptr, n, cfg.n_head, q_total,
                  cfg.qk_head_dim, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim,
                  cfg.rope_freq_base, d_q_abs_ + cfg.kv_lora_rank,
                  static_cast<std::uint64_t>(cfg.n_head) * cfg.mla_dk,
                  cfg.mla_dk, stream_),
              "mla_q_mrope", error)) {
        return false;
      }

      if (!CheckKernel(
              ling32_mla_attention(d_q_abs_, mla_kv_[midx], max_context_,
                                   d_pos_, mla_scale, d_mla_ctx_, n, cfg.n_head,
                                   cfg.mla_dk, cfg.kv_lora_rank, d_mla_work_,
                                   mla_work_floats_, stream_),
              "mla_attention", error)) {
        return false;
      }

      if (!LaunchGrouped(
              L.wv_b, d_mla_ctx_, d_attn_out_, cfg.v_head_dim, cfg.kv_lora_rank,
              cfg.n_head, n,
              static_cast<std::uint64_t>(cfg.n_head) * cfg.kv_lora_rank,
              cfg.kv_lora_rank,
              static_cast<std::uint64_t>(cfg.n_head) * cfg.v_head_dim,
              cfg.v_head_dim, stream_, "mla_wv_b", error)) {
        return false;
      }

      // Head-wise sigmoid output gate from pre-attention normalized input.
      if (!LaunchDense(L.attn_gate, d_norm_, d_beta_, cfg.n_head, cfg.d_model,
                       n, d_gemv_scratch_, stream_, "mla_attn_gate", error) ||
          !CheckKernel(ling32_head_gate_mul(d_attn_out_, d_beta_, n, cfg.n_head,
                                            cfg.v_head_dim, stream_),
                       "mla_head_gate_mul", error)) {
        return false;
      }

      if (!CheckKernel(
              ling32_gemv_add(L.wo.type, L.wo.ptr, d_attn_out_, d_hidden_,
                              d_hidden_, cfg.d_model,
                              cfg.n_head * cfg.v_head_dim, n, d_gemv_scratch_,
                              stream_),
              "mla_wo_add", error)) {
        return false;
      }
    }

    // 3. Pre-FFN RMSNorm
    if (!CheckKernel(
            ling32_rms_norm(d_hidden_, static_cast<const float*>(L.ffn_norm.ptr),
                            d_norm_, n, cfg.d_model, cfg.d_model,
                            cfg.rms_norm_eps, stream_),
            "ffn_norm", error)) {
      return false;
    }

    // 4. Dense FFN (layers 0..1) or Grouped Top-K MoE + Shared Expert (2..41)
    if (L.is_dense_ffn) {
      if (L.ffn_gate.type == L.ffn_up.type) {
        if (!CheckKernel(
                ling32_gemv_swiglu(L.ffn_gate.type, L.ffn_gate.ptr,
                                   L.ffn_up.ptr, d_norm_, d_ffn_mid_, cfg.d_ff,
                                   cfg.d_model, 0.0f, n, d_gemv_scratch_,
                                   stream_),
                "dense_ffn_swiglu", error)) {
          return false;
        }
      } else {
        if (!LaunchDense(L.ffn_gate, d_norm_, d_q_, cfg.d_ff, cfg.d_model, n,
                         d_gemv_scratch_, stream_, "dense_ffn_gate", error) ||
            !LaunchDense(L.ffn_up, d_norm_, d_ffn_mid_, cfg.d_ff, cfg.d_model,
                         n, d_gemv_scratch_, stream_, "dense_ffn_up", error) ||
            !CheckKernel(ling32_swiglu_clamp(d_q_, d_ffn_mid_, nullptr,
                                             d_ffn_mid_, n, cfg.d_ff, 0.0f,
                                             stream_),
                         "dense_ffn_act", error)) {
          return false;
        }
      }
      if (!CheckKernel(
              ling32_gemv_add(L.ffn_down.type, L.ffn_down.ptr, d_ffn_mid_,
                              d_hidden_, d_hidden_, cfg.d_model, cfg.d_ff, n,
                              d_gemv_scratch_, stream_),
              "dense_ffn_down", error)) {
        return false;
      }
    } else {
      if (!LaunchDense(L.ffn_gate_inp, d_norm_, d_router_logits_, cfg.n_expert,
                       cfg.d_model, n, d_gemv_scratch_, stream_, "moe_router",
                       error) ||
          !CheckKernel(
              ling32_route_grouped(
                  d_router_logits_,
                  static_cast<const float*>(L.exp_probs_b.ptr), d_expert_ids_,
                  d_expert_w_, n, cfg.n_expert, cfg.n_group, cfg.topk_group,
                  cfg.n_expert_used, cfg.expert_weights_norm ? 1 : 0,
                  cfg.expert_weights_scale, stream_),
              "route_grouped", error)) {
        return false;
      }

      if (L.ffn_gate_exps.type == L.ffn_up_exps.type) {
        if (!CheckKernel(
                ling32_gemv_experts(
                    L.ffn_gate_exps.type, L.ffn_gate_exps.ptr,
                    L.ffn_up_exps.ptr, L.exp_gate_bytes, d_norm_,
                    cfg.n_expert_used, d_expert_ids_, d_expert_w_, L.clamp_exp,
                    d_exp_mid_, cfg.d_ff_exp, cfg.d_model, n_slots, max_cols,
                    stream_),
                "moe_exps_swiglu", error)) {
          return false;
        }
      } else {
        if (!CheckKernel(
                ling32_gemv_experts(L.ffn_gate_exps.type, L.ffn_gate_exps.ptr,
                                    nullptr, L.exp_gate_bytes, d_norm_,
                                    cfg.n_expert_used, d_expert_ids_, nullptr,
                                    0.0f, d_exp_gate_, cfg.d_ff_exp,
                                    cfg.d_model, n_slots, max_cols, stream_),
                "moe_exps_gate", error) ||
            !CheckKernel(
                ling32_gemv_experts(L.ffn_up_exps.type, L.ffn_up_exps.ptr,
                                    nullptr, L.exp_up_bytes, d_norm_,
                                    cfg.n_expert_used, d_expert_ids_, nullptr,
                                    0.0f, d_exp_up_, cfg.d_ff_exp, cfg.d_model,
                                    n_slots, max_cols, stream_),
                "moe_exps_up", error) ||
            !CheckKernel(
                ling32_swiglu_clamp(d_exp_gate_, d_exp_up_, d_expert_w_,
                                    d_exp_mid_, n_slots, cfg.d_ff_exp,
                                    L.clamp_exp, stream_),
                "moe_exps_clamp", error)) {
          return false;
        }
      }

      if (!CheckKernel(
              ling32_gemv_experts(L.ffn_down_exps.type, L.ffn_down_exps.ptr,
                                  nullptr, L.exp_down_bytes, d_exp_mid_, 1,
                                  d_expert_ids_, nullptr, 0.0f, d_exp_out_,
                                  cfg.d_model, cfg.d_ff_exp, n_slots, max_cols,
                                  stream_),
              "moe_exps_down", error) ||
          !CheckKernel(ling32_sum_slots(d_exp_out_, d_moe_sum_, n,
                                        cfg.n_expert_used, cfg.d_model,
                                        stream_),
                       "moe_sum_slots", error)) {
        return false;
      }

      // Shared expert + accumulate into d_moe_sum_
      if (L.ffn_gate_shexp.type == L.ffn_up_shexp.type) {
        if (!CheckKernel(
                ling32_gemv_swiglu(L.ffn_gate_shexp.type, L.ffn_gate_shexp.ptr,
                                   L.ffn_up_shexp.ptr, d_norm_, d_ffn_mid_,
                                   cfg.d_ff_shexp, cfg.d_model, L.clamp_shexp,
                                   n, d_gemv_scratch_, stream_),
                "shexp_swiglu", error)) {
          return false;
        }
      } else {
        if (!LaunchDense(L.ffn_gate_shexp, d_norm_, d_exp_gate_, cfg.d_ff_shexp,
                         cfg.d_model, n, d_gemv_scratch_, stream_,
                         "shexp_gate", error) ||
            !LaunchDense(L.ffn_up_shexp, d_norm_, d_exp_up_, cfg.d_ff_shexp,
                         cfg.d_model, n, d_gemv_scratch_, stream_, "shexp_up",
                         error) ||
            !CheckKernel(ling32_swiglu_clamp(d_exp_gate_, d_exp_up_, nullptr,
                                             d_ffn_mid_, n, cfg.d_ff_shexp,
                                             L.clamp_shexp, stream_),
                         "shexp_act", error)) {
          return false;
        }
      }

      if (!CheckKernel(
              ling32_gemv_add(L.ffn_down_shexp.type, L.ffn_down_shexp.ptr,
                              d_ffn_mid_, d_moe_sum_, d_moe_sum_, cfg.d_model,
                              cfg.d_ff_shexp, n, d_gemv_scratch_, stream_),
              "shexp_down_add", error) ||
          !CheckKernel(
              ling32_add(d_hidden_, d_moe_sum_, d_hidden_,
                         static_cast<std::uint64_t>(n) * cfg.d_model, stream_),
              "moe_residual_add", error)) {
        return false;
      }
    }
  }

  if (compute_last_logits) {
    const float* last_h = d_hidden_ + static_cast<std::size_t>(n - 1) * cfg.d_model;
    if (!CheckKernel(
            ling32_rms_norm(last_h,
                            static_cast<const float*>(model_.output_norm().ptr),
                            d_norm_, 1, cfg.d_model, cfg.d_model,
                            cfg.rms_norm_eps, stream_),
            "output_norm", error) ||
        !LaunchDense(model_.output(), d_norm_, d_logits_, cfg.n_vocab,
                     cfg.d_model, 1, d_gemv_scratch_, stream_, "lm_head",
                     error)) {
      return false;
    }

    logits_out->resize(cfg.n_vocab);
    if (hipMemcpyAsync(logits_out->data(), d_logits_,
                       cfg.n_vocab * sizeof(float), hipMemcpyDeviceToHost,
                       stream_) != hipSuccess ||
        hipStreamSynchronize(stream_) != hipSuccess) {
      if (error) *error = "ling32air: failed to copy logits to host";
      return false;
    }
  }

  return true;
}

}  // namespace gufo::models::ling32_air
