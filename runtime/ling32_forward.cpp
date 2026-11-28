#include "runtime/ling32_runtime.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <limits>
#include <string>
#include <vector>

#include "kernels/rocm/ling32_kernels.h"

namespace gufo::models::ling32_air {
namespace {

constexpr std::uint32_t kDecodeMax = LING32_GEMV_MAX_TOKENS;  // 16
constexpr std::uint32_t kPrefillMax = 512;
constexpr std::uint32_t kMlaAttnSlice = 32;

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

bool IsFloatType(int type) noexcept {
  return type == LING32_TYPE_F32 || type == LING32_TYPE_F16 ||
         type == LING32_TYPE_BF16;
}

bool LaunchProj(const DeviceTensor& w, const float* x_f32,
                const std::uint16_t* x_h, float* y, std::uint32_t m,
                std::uint32_t k, std::uint32_t n, void* scratch,
                hipStream_t stream, const char* op, std::string* error) {
  if (n > kDecodeMax) {
    if (w.type == LING32_TYPE_F32) {
      return CheckKernel(
          ling32_sgemm_nt(x_f32, static_cast<const float*>(w.ptr), y, n, m, k,
                          stream),
          op, error);
    }
    if (!IsFloatType(w.type) && k % 256 == 0 && m % 16 == 0) {
      return CheckKernel(
          ling32_f16_dense(w.type, w.ptr,
                           x_h ? static_cast<const void*>(x_h)
                               : static_cast<const void*>(x_f32),
                           y, m, n, k, 1, x_h ? LING32_F16_X_HALF : 0u, stream),
          op, error);
    }
    // Fallback: slice into kDecodeMax chunks.
    for (std::uint32_t off = 0; off < n; off += kDecodeMax) {
      const std::uint32_t sn = std::min(kDecodeMax, n - off);
      if (!LaunchProj(w, x_f32 + static_cast<std::size_t>(off) * k, nullptr,
                      y + static_cast<std::size_t>(off) * m, m, k, sn, scratch,
                      stream, op, error)) {
        return false;
      }
    }
    return true;
  }

  if (IsFloatType(w.type)) {
    return CheckKernel(
        ling32_gemv_float(w.type, w.ptr, x_f32, y, m, k, n, stream), op, error);
  }
  return CheckKernel(
      ling32_gemv(w.type, w.ptr, x_f32, y, m, k, n, scratch, stream), op,
      error);
}

bool LaunchProjAdd(const DeviceTensor& w, const float* x_f32,
                   const std::uint16_t* x_h, const float* add, float* y,
                   std::uint32_t m, std::uint32_t k, std::uint32_t n,
                   void* scratch, hipStream_t stream, const char* op,
                   std::string* error) {
  if (n > kDecodeMax && !IsFloatType(w.type) && k % 256 == 0 && m % 16 == 0) {
    return CheckKernel(
        ling32_f16_dense_add(w.type, w.ptr,
                             x_h ? static_cast<const void*>(x_h)
                                 : static_cast<const void*>(x_f32),
                             add, y, m, n, k, x_h ? LING32_F16_X_HALF : 0u,
                             stream),
        op, error);
  }
  return CheckKernel(
      ling32_gemv_add(w.type, w.ptr, x_f32, add, y, m, k, n, scratch, stream),
      op, error);
}

bool LaunchProjPair(const DeviceTensor& w1, float* y1, std::uint32_t m1,
                    const DeviceTensor& w2, float* y2, std::uint32_t m2,
                    const float* x_f32, const std::uint16_t* x_h,
                    std::uint32_t k, std::uint32_t n, void* scratch,
                    hipStream_t stream, const char* op, std::string* error) {
  if (w1.type == w2.type && !IsFloatType(w1.type) && k % 256 == 0) {
    if (n > kDecodeMax && m1 % 16 == 0 && m2 % 16 == 0) {
      return CheckKernel(
          ling32_f16_dense_pair(w1.type, w1.ptr, y1, m1, w2.ptr, y2, m2,
                                x_h ? static_cast<const void*>(x_h)
                                    : static_cast<const void*>(x_f32),
                                n, k, x_h ? LING32_F16_X_HALF : 0u, stream),
          op, error);
    }
    if (n <= kDecodeMax) {
      return CheckKernel(
          ling32_gemv_pair(w1.type, w1.ptr, y1, m1, w2.ptr, y2, m2, x_f32, k, n,
                           scratch, stream),
          op, error);
    }
  }
  return LaunchProj(w1, x_f32, x_h, y1, m1, k, n, scratch, stream, op, error) &&
         LaunchProj(w2, x_f32, x_h, y2, m2, k, n, scratch, stream, op, error);
}

bool LaunchGrouped(const DeviceTensor& w, const float* x, float* y,
                   std::uint32_t m, std::uint32_t k, std::uint32_t groups,
                   std::uint32_t n, std::uint64_t x_tok, std::uint64_t x_grp,
                   std::uint64_t y_tok, std::uint64_t y_grp, hipStream_t stream,
                   const char* op, std::string* error) {
  // For contiguous grouped matrices with k%256==0 & m%16==0 & n>16 (wv_b),
  // use FP16 WMMA grouped dense directly!
  if (n > kDecodeMax && !IsFloatType(w.type) && k % 256 == 0 && m % 16 == 0 &&
      x_grp == k && x_tok == static_cast<std::uint64_t>(groups) * k &&
      y_grp == m && y_tok == static_cast<std::uint64_t>(groups) * m) {
    return CheckKernel(
        ling32_f16_dense(w.type, w.ptr, x, y, m, n, k, groups, 0u, stream), op,
        error);
  }
  // Slice into kDecodeMax chunks when n > kDecodeMax (e.g. wk_b with k=128).
  for (std::uint32_t off = 0; off < n; off += kDecodeMax) {
    const std::uint32_t sn = std::min(kDecodeMax, n - off);
    const float* xs = x + static_cast<std::uint64_t>(off) * x_tok;
    float* ys = y + static_cast<std::uint64_t>(off) * y_tok;
    if (w.type == LING32_TYPE_Q8_0) {
      if (!CheckKernel(ling32_gemv_q8_0_grouped(w.ptr, xs, ys, m, k, groups, sn,
                                                x_tok, x_grp, y_tok, y_grp,
                                                stream),
                       op, error)) {
        return false;
      }
    } else if (w.type == LING32_TYPE_Q4_0) {
      if (!CheckKernel(ling32_gemv_q4_0_grouped(w.ptr, xs, ys, m, k, groups, sn,
                                                x_tok, x_grp, y_tok, y_grp,
                                                stream),
                       op, error)) {
        return false;
      }
    } else {
      if (error)
        *error = std::string("ling32air: unsupported grouped type in ") + op;
      return false;
    }
  }
  return true;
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

  // Scratch buffers for chunks up to kPrefillMax = 256 tokens.
  const std::size_t q_dim = std::max<std::size_t>(
      cfg.kda_d_inner, static_cast<std::size_t>(cfg.n_head) * cfg.qk_head_dim);
  const std::size_t ffn_dim =
      std::max<std::size_t>(cfg.d_ff, cfg.d_ff_shexp);
  const std::size_t max_slots =
      static_cast<std::size_t>(kPrefillMax) * cfg.n_expert_used;
  const std::size_t max_tiles = max_slots + cfg.n_expert;
  s->mla_work_floats_ = ling32_mla_attention_work(kMlaAttnSlice, cfg.n_head);

  s->h_expert_ids_.resize(max_slots);
  s->h_routed_rows_.resize(max_slots);
  s->h_routed_bounds_.resize(cfg.n_expert + 1);
  s->h_routed_tiles_.resize(max_tiles);

  std::uint8_t* gemv_raw = nullptr;
  if (!AllocBuf(&s->d_tokens_, kPrefillMax, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_pos_, kPrefillMax, &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_hidden_, kPrefillMax * cfg.d_model, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_norm_, kPrefillMax * cfg.d_model, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_norm_h_, kPrefillMax * cfg.d_model, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_q_, kPrefillMax * q_dim, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_k_, kPrefillMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_v_, kPrefillMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_q_conv_, kPrefillMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_k_conv_, kPrefillMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_v_conv_, kPrefillMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_f_a_, kPrefillMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_g_a_, kPrefillMax * cfg.kda_d_inner, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_beta_, kPrefillMax * cfg.n_head, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_attn_out_, kPrefillMax * cfg.kda_d_inner,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_kva_, kPrefillMax * cfg.mla_dk, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_q_abs_, kPrefillMax * cfg.n_head * cfg.mla_dk,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_mla_ctx_, kPrefillMax * cfg.n_head * cfg.kv_lora_rank,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_mla_work_, s->mla_work_floats_, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_ffn_mid_, kPrefillMax * ffn_dim, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_ffn_mid_h_, kPrefillMax * ffn_dim, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_router_logits_, kPrefillMax * cfg.n_expert,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_expert_ids_, max_slots, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_expert_w_, max_slots, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_routed_rows_, max_slots, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_routed_bounds_, cfg.n_expert + 1, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_routed_tiles_, max_tiles, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_exp_gate_, max_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_up_, max_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_mid_, max_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_mid_h_, max_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_out_, max_slots * cfg.d_model, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_moe_sum_, kPrefillMax * cfg.d_model, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_logits_, cfg.n_vocab, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&gemv_raw, ling32_gemv_scratch_bytes(), &s->owned_allocs_,
                nullptr, error)) {
    return nullptr;
  }
  s->d_gemv_scratch_ = gemv_raw;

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
        std::min<std::size_t>(kPrefillMax, tokens.size() - offset);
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
  const bool batched = (n > kDecodeMax);

  std::int32_t host_pos[kPrefillMax];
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
  const std::uint32_t max_cols = std::min<std::uint32_t>(n, kDecodeMax);
  const std::uint64_t norm_elems = static_cast<std::uint64_t>(n) * cfg.d_model;

  for (std::uint32_t il = 0; il < cfg.n_layer; ++il) {
    const auto& L = model_.layers()[il];

    // 1. Pre-attention RMSNorm (+ FP16 cast once when batched)
    if (!CheckKernel(
            ling32_rms_norm(d_hidden_, static_cast<const float*>(L.attn_norm.ptr),
                            d_norm_, n, cfg.d_model, cfg.d_model,
                            cfg.rms_norm_eps, stream_),
            "attn_norm", error)) {
      return false;
    }
    const std::uint16_t* norm_h = nullptr;
    if (batched) {
      if (!CheckKernel(
              ling32_cast_f32_to_f16(d_norm_, d_norm_h_, norm_elems, stream_),
              "cast_attn_norm", error)) {
        return false;
      }
      norm_h = d_norm_h_;
    }

    // 2. Hybrid attention: KDA (35 layers) or Gated MLA (7 layers)
    if (L.is_kda) {
      const std::uint32_t kidx = L.state_index;
      if (!LaunchProjPair(L.wq, d_q_, cfg.kda_d_inner, L.wk, d_k_,
                          cfg.kda_d_inner, d_norm_, norm_h, cfg.d_model, n,
                          d_gemv_scratch_, stream_, "kda_qk", error) ||
          !LaunchProj(L.wv, d_norm_, norm_h, d_v_, cfg.kda_d_inner, cfg.d_model,
                      n, d_gemv_scratch_, stream_, "kda_v", error)) {
        return false;
      }

      if (!CheckKernel(
              ling32_kda_conv1d_silu_qkv(
                  d_q_, d_k_, d_v_,
                  static_cast<const float*>(L.ssm_conv1d_q.ptr),
                  static_cast<const float*>(L.ssm_conv1d_k.ptr),
                  static_cast<const float*>(L.ssm_conv1d_v.ptr),
                  kda_conv_q_[kidx], kda_conv_k_[kidx], kda_conv_v_[kidx],
                  d_q_conv_, d_k_conv_, d_v_conv_, n, cfg.kda_d_inner, stream_),
              "kda_conv_qkv", error)) {
        return false;
      }

      if (!LaunchProjPair(L.ssm_f_a, d_f_a_, cfg.kda_d_inner, L.ssm_g_a, d_g_a_,
                          cfg.kda_d_inner, d_norm_, norm_h, cfg.d_model, n,
                          d_gemv_scratch_, stream_, "kda_fg", error) ||
          !LaunchProj(L.ssm_beta, d_norm_, norm_h, d_beta_, cfg.n_head,
                      cfg.d_model, n, d_gemv_scratch_, stream_, "kda_beta",
                      error)) {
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

      if (!LaunchProjAdd(L.wo, d_attn_out_, nullptr, d_hidden_, d_hidden_,
                         cfg.d_model, cfg.kda_d_inner, n, d_gemv_scratch_,
                         stream_, "kda_wo_add", error)) {
        return false;
      }
    } else {
      const std::uint32_t midx = L.state_index;
      const std::uint32_t q_total = cfg.n_head * cfg.qk_head_dim;  // 6144
      if (!LaunchProjPair(L.wq, d_q_, q_total, L.wkv_a_mqa, d_kva_, cfg.mla_dk,
                          d_norm_, norm_h, cfg.d_model, n, d_gemv_scratch_,
                          stream_, "mla_q_kva", error)) {
        return false;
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

      for (std::uint32_t off = 0; off < n; off += kMlaAttnSlice) {
        const std::uint32_t sn = std::min(kMlaAttnSlice, n - off);
        if (!CheckKernel(
                ling32_mla_attention(
                    d_q_abs_ + static_cast<std::size_t>(off) * cfg.n_head *
                                   cfg.mla_dk,
                    mla_kv_[midx], max_context_, d_pos_ + off, mla_scale,
                    d_mla_ctx_ + static_cast<std::size_t>(off) * cfg.n_head *
                                     cfg.kv_lora_rank,
                    sn, cfg.n_head, cfg.mla_dk, cfg.kv_lora_rank, d_mla_work_,
                    mla_work_floats_, stream_),
                "mla_attention", error)) {
          return false;
        }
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

      if (!LaunchProj(L.attn_gate, d_norm_, norm_h, d_beta_, cfg.n_head,
                      cfg.d_model, n, d_gemv_scratch_, stream_, "mla_attn_gate",
                      error) ||
          !CheckKernel(ling32_head_gate_mul(d_attn_out_, d_beta_, n, cfg.n_head,
                                            cfg.v_head_dim, stream_),
                       "mla_head_gate_mul", error)) {
        return false;
      }

      if (!LaunchProjAdd(L.wo, d_attn_out_, nullptr, d_hidden_, d_hidden_,
                         cfg.d_model, cfg.n_head * cfg.v_head_dim, n,
                         d_gemv_scratch_, stream_, "mla_wo_add", error)) {
        return false;
      }
    }

    // 3. Pre-FFN RMSNorm (+ FP16 cast once when batched)
    if (!CheckKernel(
            ling32_rms_norm(d_hidden_, static_cast<const float*>(L.ffn_norm.ptr),
                            d_norm_, n, cfg.d_model, cfg.d_model,
                            cfg.rms_norm_eps, stream_),
            "ffn_norm", error)) {
      return false;
    }
    norm_h = nullptr;
    if (batched) {
      if (!CheckKernel(
              ling32_cast_f32_to_f16(d_norm_, d_norm_h_, norm_elems, stream_),
              "cast_ffn_norm", error)) {
        return false;
      }
      norm_h = d_norm_h_;
    }

    // 4. Dense FFN (layers 0..1) or Grouped Top-K MoE + Shared Expert (2..41)
    if (L.is_dense_ffn) {
      if (batched) {
        if (!LaunchProjPair(L.ffn_gate, d_q_, cfg.d_ff, L.ffn_up, d_ffn_mid_,
                            cfg.d_ff, d_norm_, norm_h, cfg.d_model, n,
                            d_gemv_scratch_, stream_, "dense_ffn_gu", error) ||
            !CheckKernel(ling32_swiglu_clamp_f16(d_q_, d_ffn_mid_, nullptr,
                                                 d_ffn_mid_h_, n, cfg.d_ff,
                                                 0.0f, stream_),
                         "dense_ffn_act_f16", error) ||
            !LaunchProjAdd(L.ffn_down, nullptr, d_ffn_mid_h_, d_hidden_,
                           d_hidden_, cfg.d_model, cfg.d_ff, n, d_gemv_scratch_,
                           stream_, "dense_ffn_down", error)) {
          return false;
        }
      } else {
        if (L.ffn_gate.type == L.ffn_up.type) {
          if (!CheckKernel(
                  ling32_gemv_swiglu(L.ffn_gate.type, L.ffn_gate.ptr,
                                     L.ffn_up.ptr, d_norm_, d_ffn_mid_,
                                     cfg.d_ff, cfg.d_model, 0.0f, n,
                                     d_gemv_scratch_, stream_),
                  "dense_ffn_swiglu", error)) {
            return false;
          }
        } else {
          if (!LaunchProj(L.ffn_gate, d_norm_, nullptr, d_q_, cfg.d_ff,
                          cfg.d_model, n, d_gemv_scratch_, stream_,
                          "dense_ffn_gate", error) ||
              !LaunchProj(L.ffn_up, d_norm_, nullptr, d_ffn_mid_, cfg.d_ff,
                          cfg.d_model, n, d_gemv_scratch_, stream_,
                          "dense_ffn_up", error) ||
              !CheckKernel(ling32_swiglu_clamp(d_q_, d_ffn_mid_, nullptr,
                                               d_ffn_mid_, n, cfg.d_ff, 0.0f,
                                               stream_),
                           "dense_ffn_act", error)) {
            return false;
          }
        }
        if (!LaunchProjAdd(L.ffn_down, d_ffn_mid_, nullptr, d_hidden_,
                           d_hidden_, cfg.d_model, cfg.d_ff, n, d_gemv_scratch_,
                           stream_, "dense_ffn_down", error)) {
          return false;
        }
      }
    } else {
      if (!LaunchProj(L.ffn_gate_inp, d_norm_, norm_h, d_router_logits_,
                      cfg.n_expert, cfg.d_model, n, d_gemv_scratch_, stream_,
                      "moe_router", error) ||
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

      if (batched) {
        // Bucket slots per expert on host and execute active experts on WMMA.
        if (hipMemcpyAsync(h_expert_ids_.data(), d_expert_ids_,
                           n_slots * sizeof(std::int32_t),
                           hipMemcpyDeviceToHost, stream_) != hipSuccess ||
            hipStreamSynchronize(stream_) != hipSuccess) {
          if (error) *error = "ling32air: failed to copy router ids";
          return false;
        }
        const std::uint32_t n_tiles = ling32_f16_routed_plan(
            h_expert_ids_.data(), n_slots, cfg.n_expert, h_routed_rows_.data(),
            h_routed_bounds_.data(), h_routed_tiles_.data());
        if (hipMemcpyAsync(d_routed_rows_, h_routed_rows_.data(),
                           n_slots * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, stream_) != hipSuccess ||
            hipMemcpyAsync(d_routed_bounds_, h_routed_bounds_.data(),
                           (cfg.n_expert + 1) * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, stream_) != hipSuccess ||
            hipMemcpyAsync(d_routed_tiles_, h_routed_tiles_.data(),
                           n_tiles * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, stream_) != hipSuccess) {
          if (error) *error = "ling32air: failed to upload routed plan";
          return false;
        }

        if (L.ffn_gate_exps.type == L.ffn_up_exps.type) {
          if (!CheckKernel(
                  ling32_f16_routed(
                      L.ffn_gate_exps.type, L.ffn_gate_exps.ptr,
                      L.ffn_up_exps.ptr, L.exp_gate_bytes, d_norm_h_,
                      cfg.n_expert_used, d_routed_rows_, d_routed_bounds_,
                      d_routed_tiles_, n_tiles, d_expert_w_, L.clamp_exp,
                      d_exp_mid_h_, cfg.d_ff_exp, cfg.d_model, stream_),
                  "moe_f16_routed_gu", error)) {
            return false;
          }
        } else {
          if (!CheckKernel(
                  ling32_f16_routed(
                      L.ffn_gate_exps.type, L.ffn_gate_exps.ptr, nullptr,
                      L.exp_gate_bytes, d_norm_h_, cfg.n_expert_used,
                      d_routed_rows_, d_routed_bounds_, d_routed_tiles_,
                      n_tiles, nullptr, 0.0f, d_exp_gate_, cfg.d_ff_exp,
                      cfg.d_model, stream_),
                  "moe_f16_routed_g", error) ||
              !CheckKernel(
                  ling32_f16_routed(
                      L.ffn_up_exps.type, L.ffn_up_exps.ptr, nullptr,
                      L.exp_up_bytes, d_norm_h_, cfg.n_expert_used,
                      d_routed_rows_, d_routed_bounds_, d_routed_tiles_,
                      n_tiles, nullptr, 0.0f, d_exp_up_, cfg.d_ff_exp,
                      cfg.d_model, stream_),
                  "moe_f16_routed_u", error) ||
              !CheckKernel(
                  ling32_swiglu_clamp_f16(d_exp_gate_, d_exp_up_, d_expert_w_,
                                          d_exp_mid_h_, n_slots, cfg.d_ff_exp,
                                          L.clamp_exp, stream_),
                  "moe_f16_clamp", error)) {
            return false;
          }
        }

        if (!CheckKernel(
                ling32_f16_routed(L.ffn_down_exps.type, L.ffn_down_exps.ptr,
                                  nullptr, L.exp_down_bytes, d_exp_mid_h_, 1,
                                  d_routed_rows_, d_routed_bounds_,
                                  d_routed_tiles_, n_tiles, nullptr, 0.0f,
                                  d_exp_out_, cfg.d_model, cfg.d_ff_exp,
                                  stream_),
                "moe_f16_routed_down", error) ||
            !CheckKernel(ling32_sum_slots_add(d_exp_out_, d_hidden_, n,
                                              cfg.n_expert_used, cfg.d_model,
                                              stream_),
                         "moe_sum_slots_add", error)) {
          return false;
        }

        // Batched shared expert
        if (!LaunchProjPair(L.ffn_gate_shexp, d_q_, cfg.d_ff_shexp,
                            L.ffn_up_shexp, d_ffn_mid_, cfg.d_ff_shexp, d_norm_,
                            norm_h, cfg.d_model, n, d_gemv_scratch_, stream_,
                            "shexp_gu", error) ||
            !CheckKernel(ling32_swiglu_clamp_f16(d_q_, d_ffn_mid_, nullptr,
                                                 d_ffn_mid_h_, n,
                                                 cfg.d_ff_shexp, L.clamp_shexp,
                                                 stream_),
                         "shexp_act_f16", error) ||
            !LaunchProjAdd(L.ffn_down_shexp, nullptr, d_ffn_mid_h_, d_hidden_,
                           d_hidden_, cfg.d_model, cfg.d_ff_shexp, n,
                           d_gemv_scratch_, stream_, "shexp_down_add", error)) {
          return false;
        }
      } else {
        // Exact FP32 decode MoE path (n <= 16)
        if (L.ffn_gate_exps.type == L.ffn_up_exps.type) {
          if (!CheckKernel(
                  ling32_gemv_experts(
                      L.ffn_gate_exps.type, L.ffn_gate_exps.ptr,
                      L.ffn_up_exps.ptr, L.exp_gate_bytes, d_norm_,
                      cfg.n_expert_used, d_expert_ids_, d_expert_w_,
                      L.clamp_exp, d_exp_mid_, cfg.d_ff_exp, cfg.d_model,
                      n_slots, max_cols, stream_),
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
                                      0.0f, d_exp_up_, cfg.d_ff_exp,
                                      cfg.d_model, n_slots, max_cols, stream_),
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
                                    cfg.d_model, cfg.d_ff_exp, n_slots,
                                    max_cols, stream_),
                "moe_exps_down", error) ||
            !CheckKernel(ling32_sum_slots_add(d_exp_out_, d_hidden_, n,
                                              cfg.n_expert_used, cfg.d_model,
                                              stream_),
                         "moe_sum_slots_add", error)) {
          return false;
        }

        if (L.ffn_gate_shexp.type == L.ffn_up_shexp.type) {
          if (!CheckKernel(
                  ling32_gemv_swiglu(L.ffn_gate_shexp.type,
                                     L.ffn_gate_shexp.ptr, L.ffn_up_shexp.ptr,
                                     d_norm_, d_ffn_mid_, cfg.d_ff_shexp,
                                     cfg.d_model, L.clamp_shexp, n,
                                     d_gemv_scratch_, stream_),
                  "shexp_swiglu", error)) {
            return false;
          }
        } else {
          if (!LaunchProj(L.ffn_gate_shexp, d_norm_, nullptr, d_exp_gate_,
                          cfg.d_ff_shexp, cfg.d_model, n, d_gemv_scratch_,
                          stream_, "shexp_gate", error) ||
              !LaunchProj(L.ffn_up_shexp, d_norm_, nullptr, d_exp_up_,
                          cfg.d_ff_shexp, cfg.d_model, n, d_gemv_scratch_,
                          stream_, "shexp_up", error) ||
              !CheckKernel(ling32_swiglu_clamp(d_exp_gate_, d_exp_up_, nullptr,
                                               d_ffn_mid_, n, cfg.d_ff_shexp,
                                               L.clamp_shexp, stream_),
                           "shexp_act", error)) {
            return false;
          }
        }

        if (!LaunchProjAdd(L.ffn_down_shexp, d_ffn_mid_, nullptr, d_hidden_,
                           d_hidden_, cfg.d_model, cfg.d_ff_shexp, n,
                           d_gemv_scratch_, stream_, "shexp_down_add", error)) {
          return false;
        }
      }
    }
  }

  if (compute_last_logits) {
    const float* last_h =
        d_hidden_ + static_cast<std::size_t>(n - 1) * cfg.d_model;
    if (!CheckKernel(
            ling32_rms_norm(last_h,
                            static_cast<const float*>(model_.output_norm().ptr),
                            d_norm_, 1, cfg.d_model, cfg.d_model,
                            cfg.rms_norm_eps, stream_),
            "output_norm", error) ||
        !LaunchProj(model_.output(), d_norm_, nullptr, d_logits_, cfg.n_vocab,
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
