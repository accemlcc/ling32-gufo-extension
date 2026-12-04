#include "runtime/ling32_runtime.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <limits>
#include <string>
#include <vector>

#include "kernels/rocm/ling32_kernels.h"

namespace gufo::models::ling32_air {
namespace {

constexpr std::uint32_t kDecodeMax = LING32_GEMV_MAX_TOKENS;  // 16
constexpr std::uint32_t kPrefillMax = Session::kPrefillMax;
constexpr std::uint32_t kMlaPrefillStripKv = 4096;
constexpr std::uint32_t kMtpSubChunk = 512;
constexpr std::uint32_t kMlaAttnSlice = 32;
constexpr std::uint32_t kMlaAbsorbedPrefillMax = 48;
constexpr std::uint32_t kMlaAbsorbedWmmaMinKv = 512;
constexpr std::uint32_t kDefaultDraftVocabCap = 32768;
constexpr float kDraftVocabMissDisable = 0.08f;
constexpr float kDraftVocabMissEnable = 0.05f;

bool MtpKvOnlyEnabled() noexcept {
  static const bool enabled = [] {
    const char* e = std::getenv("LING32_MTP_KV_ONLY");
    return e == nullptr || e[0] != '0';
  }();
  return enabled;
}

std::uint32_t DraftVocabCapConfig(std::uint32_t n_vocab) noexcept {
  const char* e = std::getenv("LING32_DRAFT_VOCAB");
  if (e == nullptr || e[0] == '\0') {
    return std::min<std::uint32_t>(kDefaultDraftVocabCap, n_vocab);
  }
  const int v = std::atoi(e);
  if (v <= 0) return 0;
  return std::min<std::uint32_t>(std::max<std::uint32_t>(v, 256u), n_vocab);
}

std::uint64_t RowBytesForType(int type, std::uint32_t k) noexcept {
  switch (type) {
    case LING32_TYPE_Q4_0:
      return (k % 32u == 0) ? (static_cast<std::uint64_t>(k) / 32u) * 18u : 0;
    case LING32_TYPE_Q8_0:
      return (k % 32u == 0) ? (static_cast<std::uint64_t>(k) / 32u) * 34u : 0;
    case LING32_TYPE_Q4_K:
      return (k % 256u == 0) ? (static_cast<std::uint64_t>(k) / 256u) * 144u
                             : 0;
    case LING32_TYPE_Q5_K:
      return (k % 256u == 0) ? (static_cast<std::uint64_t>(k) / 256u) * 176u
                             : 0;
    case LING32_TYPE_Q6_K:
      return (k % 256u == 0) ? (static_cast<std::uint64_t>(k) / 256u) * 210u
                             : 0;
    case LING32_TYPE_F16:
    case LING32_TYPE_BF16:
      return static_cast<std::uint64_t>(k) * 2u;
    case LING32_TYPE_F32:
      return static_cast<std::uint64_t>(k) * 4u;
    default:
      return 0;
  }
}

bool IsAsciiOrLatinToken(std::string_view s) noexcept {
  if (s.empty()) return false;
  std::size_t i = 0;
  while (i < s.size()) {
    const auto b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80u) {
      ++i;
      continue;
    }
    if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
      const auto b1 = static_cast<unsigned char>(s[i + 1]);
      if ((b1 & 0xC0u) != 0x80u) return false;
      const std::uint32_t cp =
          ((static_cast<std::uint32_t>(b0 & 0x1Fu) << 6) | (b1 & 0x3Fu));
      if (cp < 0x80u || cp >= 0x0250u) return false;
      i += 2;
      continue;
    }
    if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
      const auto b1 = static_cast<unsigned char>(s[i + 1]);
      const auto b2 = static_cast<unsigned char>(s[i + 2]);
      if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
      const std::uint32_t cp =
          ((static_cast<std::uint32_t>(b0 & 0x0Fu) << 12) |
           (static_cast<std::uint32_t>(b1 & 0x3Fu) << 6) | (b2 & 0x3Fu));
      if (!((cp >= 0x2010u && cp <= 0x2027u) || cp == 0x20ACu)) return false;
      i += 3;
      continue;
    }
    return false;
  }
  return true;
}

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
                hipblasHandle_t blas, hipStream_t stream, const char* op,
                std::string* error) {
  if (n > kDecodeMax) {
    if (w.type == LING32_TYPE_F32) {
      if (blas != nullptr) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        if (hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                         static_cast<int>(m), static_cast<int>(n),
                         static_cast<int>(k), &alpha,
                         static_cast<const float*>(w.ptr), static_cast<int>(k),
                         x_f32, static_cast<int>(k), &beta, y,
                         static_cast<int>(m)) != HIPBLAS_STATUS_SUCCESS) {
          if (error) {
            *error = std::string("ling32air: hipblasSgemm failed in ") + op;
          }
          return false;
        }
        return true;
      }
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
    for (std::uint32_t off = 0; off < n; off += kDecodeMax) {
      const std::uint32_t sn = std::min(kDecodeMax, n - off);
      if (!LaunchProj(w, x_f32 + static_cast<std::size_t>(off) * k, nullptr,
                      y + static_cast<std::size_t>(off) * m, m, k, sn, scratch,
                      blas, stream, op, error)) {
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
                    hipblasHandle_t blas, hipStream_t stream, const char* op,
                    std::string* error) {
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
  return LaunchProj(w1, x_f32, x_h, y1, m1, k, n, scratch, blas, stream, op,
                    error) &&
         LaunchProj(w2, x_f32, x_h, y2, m2, k, n, scratch, blas, stream, op,
                    error);
}

bool LaunchGrouped(const DeviceTensor& w, const float* x, float* y,
                   std::uint32_t m, std::uint32_t k, std::uint32_t groups,
                   std::uint32_t n, std::uint64_t x_tok, std::uint64_t x_grp,
                   std::uint64_t y_tok, std::uint64_t y_grp, hipStream_t stream,
                   const char* op, std::string* error) {
  if (n > kDecodeMax && !IsFloatType(w.type) && k % 256 == 0 && m % 16 == 0 &&
      x_grp == k && x_tok == static_cast<std::uint64_t>(groups) * k &&
      y_grp == m && y_tok == static_cast<std::uint64_t>(groups) * m) {
    return CheckKernel(
        ling32_f16_dense(w.type, w.ptr, x, y, m, n, k, groups, 0u, stream), op,
        error);
  }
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
  if (blas_ != nullptr) {
    (void)hipblasDestroy(static_cast<hipblasHandle_t>(blas_));
  }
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
                                         std::string* error, bool enable_mtp) {
  const auto& cfg = model.config();
  if (max_context == 0 || max_context > cfg.context_length) {
    max_context = cfg.context_length;
  }

  std::unique_ptr<Session> s(new Session(model, max_context));
  s->enable_mtp_ = enable_mtp && model.has_mtp();
  const hipError_t serr =
      hipStreamCreateWithFlags(&s->stream_, hipStreamNonBlocking);
  if (serr != hipSuccess) {
    if (error) {
      *error = std::string("ling32air: hipStreamCreateWithFlags failed: ") +
               hipGetErrorString(serr);
    }
    return nullptr;
  }
  hipblasHandle_t blas = nullptr;
  if (hipblasCreate(&blas) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(blas, s->stream_) != HIPBLAS_STATUS_SUCCESS) {
    if (blas) (void)hipblasDestroy(blas);
    if (error) *error = "ling32air: hipblasCreate failed";
    return nullptr;
  }
  s->blas_ = blas;

  // Persistent state: 7 MLA FP16 KV caches + optional MTP FP16 KV cache + 35 KDA.
  s->mla_kv_.resize(cfg.n_mla_layers, nullptr);
  const std::size_t mla_elems =
      static_cast<std::size_t>(max_context) * cfg.mla_dk;
  for (std::uint32_t i = 0; i < cfg.n_mla_layers; ++i) {
    if (!AllocBuf(&s->mla_kv_[i], mla_elems, &s->owned_allocs_, &s->state_bytes_,
                  error)) {
      return nullptr;
    }
  }
  if (s->enable_mtp_) {
    if (!AllocBuf(&s->mtp_kv_, mla_elems, &s->owned_allocs_, &s->state_bytes_,
                  error) ||
        !AllocBuf(&s->d_pending_h_, cfg.d_model, &s->owned_allocs_,
                  &s->state_bytes_, error)) {
      return nullptr;
    }
  }

  s->kda_state_.resize(cfg.n_kda_layers, nullptr);
  s->kda_conv_q_.resize(cfg.n_kda_layers, nullptr);
  s->kda_conv_k_.resize(cfg.n_kda_layers, nullptr);
  s->kda_conv_v_.resize(cfg.n_kda_layers, nullptr);
  s->kda_state_snaps_.resize(cfg.n_kda_layers, nullptr);
  s->kda_conv_q_snaps_.resize(cfg.n_kda_layers, nullptr);
  s->kda_conv_k_snaps_.resize(cfg.n_kda_layers, nullptr);
  s->kda_conv_v_snaps_.resize(cfg.n_kda_layers, nullptr);

  const std::size_t kda_state_elems =
      static_cast<std::size_t>(cfg.n_head) * cfg.kda_head_dim *
      cfg.kda_head_dim;
  const std::size_t kda_conv_elems =
      static_cast<std::size_t>(cfg.kda_d_inner) * (cfg.ssm_d_conv - 1);
  const std::size_t n_snaps = kVerifyMax - 1;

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
    if (!AllocBuf(&s->kda_state_snaps_[i], n_snaps * kda_state_elems,
                  &s->owned_allocs_, nullptr, error) ||
        !AllocBuf(&s->kda_conv_q_snaps_[i], n_snaps * kda_conv_elems,
                  &s->owned_allocs_, nullptr, error) ||
        !AllocBuf(&s->kda_conv_k_snaps_[i], n_snaps * kda_conv_elems,
                  &s->owned_allocs_, nullptr, error) ||
        !AllocBuf(&s->kda_conv_v_snaps_[i], n_snaps * kda_conv_elems,
                  &s->owned_allocs_, nullptr, error)) {
      return nullptr;
    }
  }

  // Scratch buffers for chunks up to kPrefillMax = 4096 tokens.
  const std::size_t q_dim = std::max<std::size_t>(
      {cfg.kda_d_inner, static_cast<std::size_t>(cfg.n_head) * cfg.qk_head_dim,
       2u * static_cast<std::size_t>(cfg.d_model)});
  const std::size_t ffn_dim =
      std::max<std::size_t>({cfg.d_ff, cfg.d_ff_shexp,
                             2u * static_cast<std::size_t>(cfg.d_model),
                             static_cast<std::size_t>(cfg.n_head) *
                                 cfg.v_head_dim});
  const std::size_t max_slots =
      static_cast<std::size_t>(kPrefillMax) * cfg.n_expert_used;
  const std::size_t max_tiles = max_slots / 16u + cfg.n_expert + 16u;
  const std::size_t dec_slots =
      static_cast<std::size_t>(kDecodeMax) * cfg.n_expert_used;
  bool any_split_exps = false;
  for (const auto& L : model.layers()) {
    if (!L.is_dense_ffn && L.ffn_gate_exps.type != L.ffn_up_exps.type) {
      any_split_exps = true;
    }
  }
  const std::size_t split_slots = any_split_exps ? max_slots : dec_slots;
  const bool mtp_flash = s->enable_mtp_ &&
                         model.mtp_layer().wk_b_f16.ptr != nullptr &&
                         model.mtp_layer().wv_b_f16.ptr != nullptr;
  const std::size_t absorbed_n = std::max<std::size_t>(
      kMlaAbsorbedPrefillMax,
      (s->enable_mtp_ && !mtp_flash) ? kMtpSubChunk : kDecodeMax);
  s->mla_work_floats_ = ling32_mla_attention_work(kMlaAttnSlice, cfg.n_head);

  s->h_pos_.resize(kPrefillMax);
  s->h_rope_t_.resize(kPrefillMax);
  s->h_rope_hw_.resize(2u * kPrefillMax);

  const std::size_t h_nextn_n = s->enable_mtp_ ? kPrefillMax : kVerifyMax;
  std::uint8_t* gemv_raw = nullptr;
  if (!AllocBuf(&s->d_tokens_, kPrefillMax, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_pos_, kPrefillMax, &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_rope_t_, kPrefillMax, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_rope_hw_, 2u * kPrefillMax, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_hidden_,
                static_cast<std::size_t>(kPrefillMax) * cfg.d_model,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_h_nextn_, h_nextn_n * cfg.d_model, &s->owned_allocs_,
                nullptr, error) ||
      (s->enable_mtp_ &&
       (!AllocBuf(&s->d_h_shift_,
                  static_cast<std::size_t>(kPrefillMax) * cfg.d_model,
                  &s->owned_allocs_, nullptr, error) ||
        !AllocBuf(&s->d_mtp_h_tmp_, cfg.d_model, &s->owned_allocs_, nullptr,
                  error))) ||
      !AllocBuf(&s->d_argmax_, kVerifyMax, &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_top1_pair_, 1, &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_verify_logits_,
                static_cast<std::size_t>(kVerifyMax) * cfg.n_vocab,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_norm_,
                static_cast<std::size_t>(kPrefillMax) * cfg.d_model,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_norm_h_,
                static_cast<std::size_t>(kPrefillMax) * cfg.d_model,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_q_, static_cast<std::size_t>(kPrefillMax) * q_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_k_,
                static_cast<std::size_t>(kPrefillMax) * cfg.kda_d_inner,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_v_,
                static_cast<std::size_t>(kPrefillMax) * cfg.kda_d_inner,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_f_a_,
                static_cast<std::size_t>(kPrefillMax) * cfg.kda_d_inner,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_g_a_,
                static_cast<std::size_t>(kPrefillMax) * cfg.kda_d_inner,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_beta_,
                static_cast<std::size_t>(kPrefillMax) * cfg.n_head,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_attn_out_,
                static_cast<std::size_t>(kPrefillMax) * cfg.kda_d_inner,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_kva_, static_cast<std::size_t>(kPrefillMax) * cfg.mla_dk,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_q_abs_, absorbed_n * cfg.n_head * cfg.mla_dk,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_mla_ctx_, absorbed_n * cfg.n_head * cfg.kv_lora_rank,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_mla_work_, s->mla_work_floats_, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_mla_q16_,
                static_cast<std::size_t>(kPrefillMax) * cfg.n_head *
                    cfg.qk_head_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_mla_kn16_,
                static_cast<std::size_t>(kMlaPrefillStripKv) * cfg.n_head *
                    cfg.qk_nope_head_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_mla_k16_,
                static_cast<std::size_t>(kMlaPrefillStripKv) * cfg.n_head *
                    cfg.qk_head_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_mla_v16_,
                static_cast<std::size_t>(kMlaPrefillStripKv) * cfg.n_head *
                    cfg.v_head_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_mla_m_,
                static_cast<std::size_t>(kPrefillMax) * cfg.n_head,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_mla_l_,
                static_cast<std::size_t>(kPrefillMax) * cfg.n_head,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_ffn_mid_,
                static_cast<std::size_t>(kPrefillMax) * ffn_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_ffn_mid_h_,
                static_cast<std::size_t>(kPrefillMax) * ffn_dim,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_router_logits_,
                static_cast<std::size_t>(kPrefillMax) * cfg.n_expert,
                &s->owned_allocs_, nullptr, error) ||
      !AllocBuf(&s->d_expert_ids_, max_slots, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_expert_w_, max_slots, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_routed_rows_, max_slots, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_routed_bounds_, cfg.n_expert + 1, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_routed_cursors_, cfg.n_expert, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_routed_tiles_, max_tiles, &s->owned_allocs_, nullptr,
                error) ||
      !AllocBuf(&s->d_exp_gate_, split_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_up_, split_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_mid_, dec_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_mid_h_, max_slots * cfg.d_ff_exp, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_out_, dec_slots * cfg.d_model, &s->owned_allocs_,
                nullptr, error) ||
      !AllocBuf(&s->d_exp_out_h_, max_slots * cfg.d_model, &s->owned_allocs_,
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

  if (s->enable_mtp_) {
    if (!s->InitDraftVocab(error)) return nullptr;
  }

  if (!s->Reset(error)) return nullptr;
  return s;
}

bool Session::InitDraftVocab(std::string* error) {
  const auto& cfg = model_.config();
  const std::uint32_t cap = DraftVocabCapConfig(cfg.n_vocab);
  if (cap == 0 || cap >= cfg.n_vocab) return true;
  const std::uint64_t row_bytes =
      RowBytesForType(model_.output().type, cfg.d_model);
  if (row_bytes == 0 ||
      row_bytes * static_cast<std::uint64_t>(cfg.n_vocab) !=
          model_.output().bytes) {
    return true;
  }
  if (!AllocBuf(&d_sv_w_, static_cast<std::size_t>(cap) * row_bytes,
                &owned_allocs_, nullptr, error) ||
      !AllocBuf(&d_sv_pairs_, static_cast<std::size_t>(cap) * 2u,
                &owned_allocs_, nullptr, error)) {
    return false;
  }

  sv_cap_ = cap;
  sv_row_bytes_ = row_bytes;
  sv_slot_.assign(cfg.n_vocab, -1);
  sv_ids_.reserve(cap);
  sv_dirty_.assign(cap, 0);
  sv_dirty_slots_.reserve(cap);
  sv_pairs_host_.reserve(static_cast<std::size_t>(cap) * 2u);
  sv_on_ = true;

  // Build a model-derived seed list (3/4 of cap) directly from the GGUF BPE
  // vocabulary in merge-rank order: all specials + single-byte tokens first,
  // then the lowest-ID (highest pretraining frequency) ASCII/Latin tokens.
  const std::uint32_t seed_limit = (cap * 3u) / 4u;
  const auto& tok = model_.tokenizer();
  const std::uint32_t tok_n =
      std::min<std::uint32_t>(cfg.n_vocab, static_cast<std::uint32_t>(tok.size()));
  std::vector<std::int32_t> seed;
  seed.reserve(seed_limit);
  for (std::uint32_t id = 0; id < tok_n && seed.size() < seed_limit; ++id) {
    const auto sid = static_cast<std::int32_t>(id);
    if (tok.IsSpecial(sid) || tok.Decode(sid).size() == 1u) {
      seed.push_back(sid);
    }
  }
  for (std::uint32_t id = 0; id < tok_n && seed.size() < seed_limit; ++id) {
    const auto sid = static_cast<std::int32_t>(id);
    if (tok.IsSpecial(sid)) continue;
    const std::string piece = tok.Decode(sid);
    if (piece.size() == 1u) continue;
    if (IsAsciiOrLatinToken(piece)) {
      seed.push_back(sid);
    }
  }
  AddDraftVocabTokens(seed, /*generated=*/false);
  sv_seed_count_ = static_cast<std::uint32_t>(sv_ids_.size());
  return true;
}

void Session::AddDraftVocabTokens(std::span<const std::int32_t> tokens,
                                  bool generated) {
  if (!sv_on_ || tokens.empty()) return;
  const auto n_vocab = static_cast<std::int32_t>(model_.config().n_vocab);
  if (!generated && sv_seed_count_ > 0 && tokens.size() > 16384u) {
    tokens = tokens.last(16384u);
  }
  const std::size_t tail_start = tokens.size() > 64u ? tokens.size() - 64u : 0u;
  std::uint32_t tail_seen = 0;
  std::uint32_t tail_miss = 0;
  for (std::size_t idx = 0; idx < tokens.size(); ++idx) {
    const std::int32_t id = tokens[idx];
    if (id < 0 || id >= n_vocab) continue;
    const bool have = (sv_slot_[static_cast<std::size_t>(id)] >= 0);
    if (generated) {
      sv_miss_ema_ = 0.88f * sv_miss_ema_ + (have ? 0.0f : 0.12f);
    } else if (sv_seed_count_ > 0 && idx >= tail_start) {
      ++tail_seen;
      if (!have) ++tail_miss;
    }
    if (have) continue;
    std::uint32_t slot = 0;
    if (sv_ids_.size() < sv_cap_) {
      slot = static_cast<std::uint32_t>(sv_ids_.size());
      sv_ids_.push_back(id);
    } else {
      const std::uint32_t dyn = sv_cap_ - sv_seed_count_;
      if (dyn == 0) continue;
      slot = sv_seed_count_ + sv_ring_;
      sv_ring_ = (sv_ring_ + 1u) % dyn;
      const std::int32_t evicted = sv_ids_[slot];
      sv_slot_[static_cast<std::size_t>(evicted)] = -1;
      sv_ids_[slot] = id;
    }
    sv_slot_[static_cast<std::size_t>(id)] = static_cast<std::int32_t>(slot);
    if (sv_dirty_[slot] == 0) {
      sv_dirty_[slot] = 1;
      sv_dirty_slots_.push_back(static_cast<std::int32_t>(slot));
    }
  }
  if (!generated && tail_seen >= 16u) {
    const float tail_rate =
        static_cast<float>(tail_miss) / static_cast<float>(tail_seen);
    if (tail_rate > 0.12f) {
      sv_miss_ema_ = std::max(sv_miss_ema_, tail_rate);
    }
  }
}

bool Session::FlushDraftVocab(std::string* error) {
  if (!sv_on_ || sv_dirty_slots_.empty()) return true;
  const std::uint32_t n_pairs =
      static_cast<std::uint32_t>(sv_dirty_slots_.size());
  sv_pairs_host_.resize(static_cast<std::size_t>(n_pairs) * 2u);
  for (std::uint32_t i = 0; i < n_pairs; ++i) {
    const std::int32_t slot = sv_dirty_slots_[i];
    sv_pairs_host_[2u * i] = slot;
    sv_pairs_host_[2u * i + 1u] = sv_ids_[static_cast<std::size_t>(slot)];
    sv_dirty_[static_cast<std::size_t>(slot)] = 0;
  }
  sv_dirty_slots_.clear();
  if (hipMemcpyAsync(d_sv_pairs_, sv_pairs_host_.data(),
                     sv_pairs_host_.size() * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_) != hipSuccess) {
    if (error) *error = "ling32air: failed to copy draft vocab pairs";
    return false;
  }
  return CheckKernel(
      ling32_gather_rows(model_.output().ptr, d_sv_w_, d_sv_pairs_, n_pairs,
                         sv_row_bytes_, stream_),
      "draft_vocab_gather", error);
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
  if (d_pending_h_ != nullptr) {
    if (hipMemsetAsync(d_pending_h_, 0, cfg.d_model * sizeof(float), stream_) !=
        hipSuccess) {
      if (error) *error = "ling32air: failed to zero pending_h";
      return false;
    }
  }
  position_ = 0;
  rope_offset_ = 0;
  history_.clear();
  last_logits_.clear();
  verify_tokens_.clear();
  pass_logits_.clear();
  mtp_anchor_cached_ = false;
  mtp_anchor_tok_ = -1;
  sv_miss_ema_ = 0.0f;
  sv_active_ = true;
  sv_synced_history_ = 0;
  return true;
}

std::int32_t* Session::BeginRestore(std::uint32_t n) {
  history_.assign(n, 0);
  position_ = n;
  rope_offset_ = 0;
  last_logits_.assign(model_.config().n_vocab, 0.0f);
  verify_tokens_.clear();
  pass_logits_.clear();
  mtp_anchor_cached_ = false;
  mtp_anchor_tok_ = -1;
  sv_miss_ema_ = 0.0f;
  sv_active_ = true;
  sv_synced_history_ = 0;
  return history_.data();
}

bool Session::InjectImageEmbeddings(float* d_dst, std::uint32_t pos_start,
                                    std::uint32_t n, std::string* error) {
  if (!images_ || n == 0) return true;
  const auto spans = images_->Spans();
  const std::uint32_t chunk_end = pos_start + n;
  const std::size_t row_bytes =
      static_cast<std::size_t>(model_.config().d_model) * sizeof(float);
  for (std::size_t i = 0; i < spans.size(); ++i) {
    const ImageSpan& s = spans[i];
    const std::uint32_t ov_begin = std::max(pos_start, s.first);
    const std::uint32_t ov_end = std::min(chunk_end, s.End());
    if (ov_begin >= ov_end) continue;
    const float* emb = images_->Embeddings(i, error);
    if (!emb) return false;
    const std::size_t src_row = ov_begin - s.first;
    const std::size_t dst_row = ov_begin - pos_start;
    const std::size_t rows = ov_end - ov_begin;
    if (hipMemcpyAsync(d_dst + dst_row * model_.config().d_model,
                       emb + src_row * model_.config().d_model,
                       rows * row_bytes, hipMemcpyDeviceToDevice, stream_) !=
        hipSuccess) {
      if (error) *error = "ling32air: failed to inject image embeddings";
      return false;
    }
  }
  return true;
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
                   is_last && logits_out != nullptr, logits_out,
                   /*save_kda_snaps=*/false, /*compute_all_logits=*/false,
                   error)) {
      return false;
    }
    offset += chunk;
  }
  history_.insert(history_.end(), tokens.begin(), tokens.end());
  position_ += static_cast<std::uint32_t>(tokens.size());
  mtp_anchor_cached_ = false;
  mtp_anchor_tok_ = -1;
  if (sv_on_) {
    AddDraftVocabTokens(tokens, /*generated=*/tokens.size() == 1u);
    sv_synced_history_ = history_.size();
  }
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

bool Session::RunMtpLayer(std::span<const std::int32_t> tokens,
                          const float* d_h_in, std::uint32_t pos_start,
                          const std::int32_t* d_rope_t,
                          const std::int32_t* d_rope_hw, bool inject_images,
                          bool want_argmax, float* d_h_out,
                          std::int32_t* argmax_out, float* prob_out,
                          bool use_short_vocab, std::string* error) {
  if (!enable_mtp_ || tokens.empty()) return true;
  const auto& cfg = model_.config();
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  const std::uint32_t total_kv = pos_start + n;
  const auto& M = model_.mtp_layer();
  const bool kv_only = MtpKvOnlyEnabled() && (d_h_out == nullptr) && !want_argmax;
  const bool batched = (n > kDecodeMax);
  const bool use_flash_mla =
      batched && M.wk_b_f16.ptr != nullptr && M.wv_b_f16.ptr != nullptr &&
      (n > kMlaAbsorbedPrefillMax || total_kv <= 4u * n);
  if (!kv_only && !use_flash_mla && n > kMtpSubChunk) {
    for (std::uint32_t off = 0; off < n; off += kMtpSubChunk) {
      const std::uint32_t sn = std::min(kMtpSubChunk, n - off);
      const bool is_last = (off + sn == n);
      if (!RunMtpLayer(
              tokens.subspan(off, sn),
              d_h_in + static_cast<std::size_t>(off) * cfg.d_model,
              pos_start + off, d_rope_t ? d_rope_t + off : nullptr,
              d_rope_hw ? d_rope_hw + 2u * off : nullptr, inject_images,
              is_last && want_argmax, is_last ? d_h_out : nullptr,
              is_last ? argmax_out : nullptr, is_last ? prob_out : nullptr,
              use_short_vocab, error)) {
        return false;
      }
    }
    return true;
  }

  auto blas = static_cast<hipblasHandle_t>(blas_);

  for (std::uint32_t i = 0; i < n; ++i) {
    h_pos_[i] = static_cast<std::int32_t>(pos_start + i);
    h_rope_t_[i] = static_cast<std::int32_t>(pos_start + i) + rope_offset_;
  }
  if (hipMemcpyAsync(d_tokens_, tokens.data(), n * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_) != hipSuccess ||
      hipMemcpyAsync(d_pos_, h_pos_.data(), n * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_) != hipSuccess) {
    if (error) *error = "ling32air: failed to copy MTP tokens/positions";
    return false;
  }
  const std::int32_t* rope_t_ptr = d_rope_t;
  if (rope_t_ptr == nullptr && rope_offset_ != 0) {
    if (hipMemcpyAsync(d_rope_t_, h_rope_t_.data(), n * sizeof(std::int32_t),
                       hipMemcpyHostToDevice, stream_) != hipSuccess) {
      if (error) *error = "ling32air: failed to copy MTP rope_t";
      return false;
    }
    rope_t_ptr = d_rope_t_;
  }
  const std::int32_t* q_rope_t = rope_t_ptr ? rope_t_ptr : d_pos_;

  // 1. Embed tokens (+ optional image embeddings) -> d_norm_, fuse RMSNorm into
  // d_q_ (sized [kPrefillMax][>=2*d_model], unused until Step 2).
  if (!CheckKernel(ling32_embed_q8_0(model_.tok_embd().ptr, d_tokens_, n,
                                     cfg.d_model, d_norm_, stream_),
                   "mtp_embed", error) ||
      (inject_images &&
       !InjectImageEmbeddings(d_norm_, pos_start, n, error)) ||
      !CheckKernel(
          ling32_rms_norm_concat2(
              d_norm_, static_cast<const float*>(M.nextn_enorm.ptr), d_h_in,
              static_cast<const float*>(M.nextn_hnorm.ptr), d_q_, n,
              cfg.d_model, cfg.rms_norm_eps, stream_),
          "mtp_eh_norm", error)) {
    return false;
  }
  const std::uint16_t* eh_h = nullptr;
  if (batched) {
    if (!CheckKernel(
            ling32_cast_f32_to_f16(
                d_q_, d_ffn_mid_h_,
                static_cast<std::uint64_t>(n) * 2u * cfg.d_model, stream_),
            "mtp_cast_eh", error)) {
      return false;
    }
    eh_h = d_ffn_mid_h_;
  }
  if (!LaunchProj(M.nextn_eh_proj, d_q_, eh_h, d_hidden_, cfg.d_model,
                  2u * cfg.d_model, n, d_gemv_scratch_, blas, stream_,
                  "mtp_eh_proj", error)) {
    return false;
  }

  // 2. MTP MLA attention block (blk.42)
  const float mla_scale =
      1.0f / std::sqrt(static_cast<float>(cfg.qk_head_dim));
  const std::uint32_t q_total = cfg.n_head * cfg.qk_head_dim;
  const std::uint64_t norm_elems = static_cast<std::uint64_t>(n) * cfg.d_model;

  if (!CheckKernel(
          ling32_rms_norm(d_hidden_, static_cast<const float*>(M.attn_norm.ptr),
                          d_norm_, n, cfg.d_model, cfg.d_model,
                          cfg.rms_norm_eps, stream_),
          "mtp_attn_norm", error)) {
    return false;
  }
  const std::uint16_t* norm_h = nullptr;
  if (batched) {
    if (!CheckKernel(
            ling32_cast_f32_to_f16(d_norm_, d_norm_h_, norm_elems, stream_),
            "mtp_cast_attn_norm", error)) {
      return false;
    }
    norm_h = d_norm_h_;
  }

  if (kv_only) {
    // Prefill and accepted-token MTP catch-up only need blk.42's latent KV
    // rows: blk.42 is an MLA layer with no recurrent state, and neither its
    // attention output nor its MoE FFN is read when d_h_out == nullptr &&
    // !want_argmax. Bit-identical to a full pass for mtp_kv_.
    if (!LaunchProj(M.wkv_a_mqa, d_norm_, norm_h, d_kva_, cfg.mla_dk,
                    cfg.d_model, n, d_gemv_scratch_, blas, stream_,
                    "mtp_kva_only", error) ||
        !CheckKernel(
            ling32_mla_kv_prep_store(
                d_kva_, static_cast<const float*>(M.attn_kv_a_norm.ptr),
                mtp_kv_, max_context_, d_pos_, rope_t_ptr, d_rope_hw, n,
                cfg.kv_lora_rank, cfg.qk_rope_head_dim, cfg.rope_freq_base,
                cfg.rms_norm_eps, stream_),
            "mtp_kv_prep", error)) {
      return false;
    }
    return true;
  }

  if (!LaunchProjPair(M.wq, d_q_, q_total, M.wkv_a_mqa, d_kva_, cfg.mla_dk,
                      d_norm_, norm_h, cfg.d_model, n, d_gemv_scratch_, blas,
                      stream_, "mtp_q_kva", error) ||
      !CheckKernel(
          ling32_mla_kv_prep_store(
              d_kva_, static_cast<const float*>(M.attn_kv_a_norm.ptr), mtp_kv_,
              max_context_, d_pos_, rope_t_ptr, d_rope_hw, n, cfg.kv_lora_rank,
              cfg.qk_rope_head_dim, cfg.rope_freq_base, cfg.rms_norm_eps,
              stream_),
          "mtp_kv_prep", error)) {
    return false;
  }

  if (use_flash_mla) {
    // Non-absorbed causal FP16 WMMA Flash-MLA over 4096-row KV strips.
    if (!CheckKernel(
            ling32_mrope_neox(d_q_, q_rope_t, d_rope_hw, n, cfg.n_head, q_total,
                              cfg.qk_head_dim, cfg.qk_nope_head_dim,
                              cfg.qk_rope_head_dim, cfg.rope_freq_base, nullptr,
                              0, 0, stream_),
            "mtp_q_mrope_inplace", error) ||
        !CheckKernel(
            ling32_cast_f32_to_f16(d_q_, d_mla_q16_,
                                   static_cast<std::uint64_t>(n) * q_total,
                                   stream_),
            "mtp_cast_q16", error)) {
      return false;
    }

    const float one = 1.0f;
    const float zero = 0.0f;
    const int kv_out_dim =
        static_cast<int>(cfg.n_head * cfg.qk_nope_head_dim);  // 4096
    const int kv_in_dim = static_cast<int>(cfg.kv_lora_rank);  // 512
    const int cache_ld = static_cast<int>(cfg.mla_dk);         // 576
    for (std::uint32_t kv_start = 0; kv_start < total_kv;
         kv_start += kMlaPrefillStripKv) {
      const std::uint32_t kv_rows =
          std::min(kMlaPrefillStripKv, total_kv - kv_start);
      const std::uint16_t* kv_ptr =
          mtp_kv_ + static_cast<std::size_t>(kv_start) * cfg.mla_dk;
      if (hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, kv_out_dim,
                        static_cast<int>(kv_rows), kv_in_dim, &one,
                        M.wk_b_f16.ptr, HIP_R_16F, kv_in_dim, kv_ptr, HIP_R_16F,
                        cache_ld, &zero, d_mla_kn16_, HIP_R_16F, kv_out_dim,
                        HIPBLAS_COMPUTE_32F,
                        HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS ||
          hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, kv_out_dim,
                        static_cast<int>(kv_rows), kv_in_dim, &one,
                        M.wv_b_f16.ptr, HIP_R_16F, kv_in_dim, kv_ptr, HIP_R_16F,
                        cache_ld, &zero, d_mla_v16_, HIP_R_16F, kv_out_dim,
                        HIPBLAS_COMPUTE_32F,
                        HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
        if (error) *error = "ling32air: MTP Flash-MLA KV decompress failed";
        return false;
      }
      const int merge_in = (kv_start > 0) ? 1 : 0;
      const int normalize_out = (kv_start + kv_rows >= total_kv) ? 1 : 0;
      if (!CheckKernel(
              ling32_mla_pack_k16(d_mla_kn16_, mtp_kv_, kv_start, kv_rows,
                                  d_mla_k16_, stream_),
              "mtp_pack_k16", error) ||
          !CheckKernel(
              ling32_mla_prefill_wmma(d_mla_q16_, d_mla_k16_, d_mla_v16_,
                                      d_attn_out_, d_mla_m_, d_mla_l_, n,
                                      pos_start, kv_start, kv_rows, mla_scale,
                                      merge_in, normalize_out, stream_),
              "mtp_mla_prefill_wmma", error)) {
        return false;
      }
    }
  } else {
    if (!LaunchGrouped(M.wk_b, d_q_, d_q_abs_, cfg.kv_lora_rank,
                       cfg.qk_nope_head_dim, cfg.n_head, n, q_total,
                       cfg.qk_head_dim,
                       static_cast<std::uint64_t>(cfg.n_head) * cfg.mla_dk,
                       cfg.mla_dk, stream_, "mtp_wk_b", error) ||
        !CheckKernel(
            ling32_mrope_neox(
                d_q_, q_rope_t, d_rope_hw, n, cfg.n_head, q_total,
                cfg.qk_head_dim, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim,
                cfg.rope_freq_base, d_q_abs_ + cfg.kv_lora_rank,
                static_cast<std::uint64_t>(cfg.n_head) * cfg.mla_dk, cfg.mla_dk,
                stream_),
            "mtp_q_mrope", error)) {
      return false;
    }

    const bool use_absorbed_wmma =
        cfg.n_head == 32u && cfg.mla_dk == 576u && cfg.kv_lora_rank == 512u &&
        total_kv >= kMlaAbsorbedWmmaMinKv &&
        static_cast<std::size_t>(n) * cfg.n_head * cfg.mla_dk <=
            static_cast<std::size_t>(kPrefillMax) * cfg.n_head *
                cfg.qk_head_dim &&
        ling32_mla_attention_wmma_work(n, total_kv) <= mla_work_floats_;
    if (use_absorbed_wmma) {
      if (!CheckKernel(
              ling32_cast_f32_to_f16(
                  d_q_abs_, d_mla_q16_,
                  static_cast<std::uint64_t>(n) * cfg.n_head * cfg.mla_dk,
                  stream_),
              "mtp_cast_q_abs16", error) ||
          !CheckKernel(
              ling32_mla_attention_wmma(
                  d_mla_q16_, mtp_kv_, max_context_, d_pos_, total_kv,
                  mla_scale, d_mla_ctx_, n, cfg.n_head, cfg.mla_dk,
                  cfg.kv_lora_rank, d_mla_work_, mla_work_floats_, stream_),
              "mtp_mla_attention_wmma", error)) {
        return false;
      }
    } else {
      for (std::uint32_t off = 0; off < n; off += kMlaAttnSlice) {
        const std::uint32_t sn = std::min(kMlaAttnSlice, n - off);
        if (!CheckKernel(
                ling32_mla_attention(
                    d_q_abs_ + static_cast<std::size_t>(off) * cfg.n_head *
                                   cfg.mla_dk,
                    mtp_kv_, max_context_, d_pos_ + off, mla_scale,
                    d_mla_ctx_ + static_cast<std::size_t>(off) * cfg.n_head *
                                     cfg.kv_lora_rank,
                    sn, cfg.n_head, cfg.mla_dk, cfg.kv_lora_rank, d_mla_work_,
                    mla_work_floats_, stream_),
                "mtp_mla_attention", error)) {
          return false;
        }
      }
    }

    if (!LaunchGrouped(
            M.wv_b, d_mla_ctx_, d_attn_out_, cfg.v_head_dim, cfg.kv_lora_rank,
            cfg.n_head, n,
            static_cast<std::uint64_t>(cfg.n_head) * cfg.kv_lora_rank,
            cfg.kv_lora_rank,
            static_cast<std::uint64_t>(cfg.n_head) * cfg.v_head_dim,
            cfg.v_head_dim, stream_, "mtp_wv_b", error)) {
      return false;
    }
  }

  if (!LaunchProj(M.attn_gate, d_norm_, norm_h, d_beta_, cfg.n_head,
                  cfg.d_model, n, d_gemv_scratch_, blas, stream_,
                  "mtp_attn_gate", error) ||
      !CheckKernel(ling32_head_gate_mul(d_attn_out_, d_beta_, n, cfg.n_head,
                                        cfg.v_head_dim, stream_),
                   "mtp_head_gate_mul", error)) {
    return false;
  }

  if (batched) {
    if (!CheckKernel(
            ling32_cast_f32_to_f16(
                d_attn_out_, d_ffn_mid_h_,
                static_cast<std::uint64_t>(n) * cfg.n_head * cfg.v_head_dim,
                stream_),
            "mtp_cast_attn_out", error) ||
        !LaunchProjAdd(M.wo, d_attn_out_, d_ffn_mid_h_, d_hidden_, d_hidden_,
                       cfg.d_model, cfg.n_head * cfg.v_head_dim, n,
                       d_gemv_scratch_, stream_, "mtp_wo_add", error)) {
      return false;
    }
  } else {
    if (!LaunchProjAdd(M.wo, d_attn_out_, nullptr, d_hidden_, d_hidden_,
                       cfg.d_model, cfg.n_head * cfg.v_head_dim, n,
                       d_gemv_scratch_, stream_, "mtp_wo_add", error)) {
      return false;
    }
  }

  // 3. MTP MoE + Shared expert block
  if (!CheckKernel(
          ling32_rms_norm(d_hidden_, static_cast<const float*>(M.ffn_norm.ptr),
                          d_norm_, n, cfg.d_model, cfg.d_model,
                          cfg.rms_norm_eps, stream_),
          "mtp_ffn_norm", error)) {
    return false;
  }
  norm_h = nullptr;
  if (batched) {
    if (!CheckKernel(
            ling32_cast_f32_to_f16(d_norm_, d_norm_h_, norm_elems, stream_),
            "mtp_cast_ffn_norm", error)) {
      return false;
    }
    norm_h = d_norm_h_;
  }

  const std::uint32_t n_slots = n * cfg.n_expert_used;
  const std::uint32_t max_cols = std::min<std::uint32_t>(n, kDecodeMax);
  if (!LaunchProj(M.ffn_gate_inp, d_norm_, norm_h, d_router_logits_,
                  cfg.n_expert, cfg.d_model, n, d_gemv_scratch_, blas, stream_,
                  "mtp_router", error) ||
      !CheckKernel(
          ling32_route_grouped(
              d_router_logits_, static_cast<const float*>(M.exp_probs_b.ptr),
              d_expert_ids_, d_expert_w_, n, cfg.n_expert, cfg.n_group,
              cfg.topk_group, cfg.n_expert_used,
              cfg.expert_weights_norm ? 1 : 0, cfg.expert_weights_scale,
              stream_),
          "mtp_route_grouped", error)) {
    return false;
  }

  if (batched) {
    const std::uint32_t n_tiles = (n_slots / 128u) + cfg.n_expert;
    if (!CheckKernel(
            ling32_f16_routed_plan_gpu(d_expert_ids_, n_slots, cfg.n_expert,
                                       d_routed_rows_, d_routed_bounds_,
                                       d_routed_tiles_, n_tiles,
                                       d_routed_cursors_, stream_),
            "mtp_routed_plan_gpu", error)) {
      return false;
    }
    if (!CheckKernel(
            ling32_f16_routed(M.ffn_gate_exps.type, M.ffn_gate_exps.ptr,
                              M.ffn_up_exps.ptr, M.exp_gate_bytes, d_norm_h_,
                              cfg.n_expert_used, d_routed_rows_,
                              d_routed_bounds_, d_routed_tiles_, n_tiles,
                              d_expert_w_, M.clamp_exp, d_exp_mid_h_,
                              cfg.d_ff_exp, cfg.d_model, stream_),
            "mtp_f16_routed_gu", error) ||
        !CheckKernel(
            ling32_f16_routed_f16(M.ffn_down_exps.type, M.ffn_down_exps.ptr,
                                  M.exp_down_bytes, d_exp_mid_h_, 1,
                                  d_routed_rows_, d_routed_bounds_,
                                  d_routed_tiles_, n_tiles, d_exp_out_h_,
                                  cfg.d_model, cfg.d_ff_exp, stream_),
            "mtp_f16_routed_down", error) ||
        !CheckKernel(ling32_sum_slots_add_f16(d_exp_out_h_, d_hidden_, n,
                                              cfg.n_expert_used, cfg.d_model,
                                              stream_),
                     "mtp_sum_slots_add", error) ||
        !LaunchProjPair(M.ffn_gate_shexp, d_q_, cfg.d_ff_shexp, M.ffn_up_shexp,
                        d_ffn_mid_, cfg.d_ff_shexp, d_norm_, norm_h,
                        cfg.d_model, n, d_gemv_scratch_, blas, stream_,
                        "mtp_shexp_gu", error) ||
        !CheckKernel(ling32_swiglu_clamp_f16(d_q_, d_ffn_mid_, nullptr,
                                             d_ffn_mid_h_, n, cfg.d_ff_shexp,
                                             M.clamp_shexp, stream_),
                     "mtp_shexp_act", error) ||
        !LaunchProjAdd(M.ffn_down_shexp, nullptr, d_ffn_mid_h_, d_hidden_,
                       d_hidden_, cfg.d_model, cfg.d_ff_shexp, n,
                       d_gemv_scratch_, stream_, "mtp_shexp_down", error)) {
      return false;
    }
  } else {
    if (!CheckKernel(
            ling32_gemv_experts(M.ffn_gate_exps.type, M.ffn_gate_exps.ptr,
                                M.ffn_up_exps.ptr, M.exp_gate_bytes, d_norm_,
                                cfg.n_expert_used, d_expert_ids_, d_expert_w_,
                                M.clamp_exp, d_exp_mid_, cfg.d_ff_exp,
                                cfg.d_model, n_slots, max_cols, stream_),
            "mtp_exps_swiglu", error) ||
        !CheckKernel(
            ling32_gemv_experts(M.ffn_down_exps.type, M.ffn_down_exps.ptr,
                                nullptr, M.exp_down_bytes, d_exp_mid_, 1,
                                d_expert_ids_, nullptr, 0.0f, d_exp_out_,
                                cfg.d_model, cfg.d_ff_exp, n_slots, max_cols,
                                stream_),
            "mtp_exps_down", error) ||
        !CheckKernel(ling32_sum_slots_add(d_exp_out_, d_hidden_, n,
                                          cfg.n_expert_used, cfg.d_model,
                                          stream_),
                     "mtp_sum_slots_add", error) ||
        !CheckKernel(
            ling32_gemv_swiglu(M.ffn_gate_shexp.type, M.ffn_gate_shexp.ptr,
                               M.ffn_up_shexp.ptr, d_norm_, d_ffn_mid_,
                               cfg.d_ff_shexp, cfg.d_model, M.clamp_shexp, n,
                               d_gemv_scratch_, stream_),
            "mtp_shexp_swiglu", error) ||
        !LaunchProjAdd(M.ffn_down_shexp, d_ffn_mid_, nullptr, d_hidden_,
                       d_hidden_, cfg.d_model, cfg.d_ff_shexp, n,
                       d_gemv_scratch_, stream_, "mtp_shexp_down", error)) {
      return false;
    }
  }

  // 4. Final MTP layer_output_norm + optional LM head + GPU argmax
  if (d_h_out != nullptr || want_argmax) {
    float* h_dst = d_h_out ? d_h_out : d_norm_;
    const float* last_h =
        d_hidden_ + static_cast<std::size_t>(n - 1) * cfg.d_model;
    if (!CheckKernel(
            ling32_rms_norm(
                last_h, static_cast<const float*>(M.layer_output_norm.ptr),
                h_dst, 1, cfg.d_model, cfg.d_model, cfg.rms_norm_eps, stream_),
            "mtp_layer_out_norm", error)) {
      return false;
    }
    if (want_argmax) {
      const bool sv_active = use_short_vocab && sv_on_ && !sv_ids_.empty();
      const DeviceTensor head_w =
          sv_active
              ? DeviceTensor{d_sv_w_, model_.output().type,
                             static_cast<std::size_t>(sv_ids_.size()) *
                                 sv_row_bytes_}
              : model_.output();
      const std::uint32_t head_n =
          sv_active ? static_cast<std::uint32_t>(sv_ids_.size()) : cfg.n_vocab;
      if (!LaunchProj(head_w, h_dst, nullptr, d_logits_, head_n, cfg.d_model, 1,
                      d_gemv_scratch_, blas, stream_, "mtp_lm_head", error) ||
          !CheckKernel(
              ling32_top1_prob(
                  d_logits_, head_n, reinterpret_cast<std::int32_t*>(d_top1_pair_),
                  reinterpret_cast<float*>(
                      reinterpret_cast<std::uint8_t*>(d_top1_pair_) +
                      offsetof(Top1Pair, prob)),
                  stream_),
              "mtp_top1_prob", error)) {
        return false;
      }
      Top1Pair pair{0, 0.0f};
      if (hipMemcpyAsync(&pair, d_top1_pair_, sizeof(Top1Pair),
                         hipMemcpyDeviceToHost, stream_) != hipSuccess ||
          hipStreamSynchronize(stream_) != hipSuccess) {
        if (error) *error = "ling32air: failed to read MTP top1";
        return false;
      }
      std::int32_t id = pair.id;
      if (sv_active) {
        if (id >= 0 && static_cast<std::size_t>(id) < sv_ids_.size()) {
          id = sv_ids_[static_cast<std::size_t>(id)];
        } else {
          id = 0;
        }
      }
      if (argmax_out) *argmax_out = id;
      if (prob_out) *prob_out = pair.prob;
    }
  }
  return true;
}

bool Session::DraftMtp(std::int32_t anchor, std::uint32_t max_drafts,
                       std::vector<std::int32_t>* out_drafts,
                       std::string* error, float conf_floor, float first_floor,
                       std::vector<float>* out_confs) {
  out_drafts->clear();
  if (out_confs) out_confs->clear();
  if (!enable_mtp_ || max_drafts == 0 || position_ == 0) return true;
  const std::uint32_t room =
      position_ + 1 < max_context_ ? max_context_ - position_ - 1 : 0;
  const std::uint32_t count =
      std::min<std::uint32_t>({max_drafts, room, kVerifyMax - 1});
  if (count == 0) return true;

  bool use_short_vocab = false;
  if (sv_on_) {
    if (sv_synced_history_ < history_.size()) {
      AddDraftVocabTokens(
          std::span<const std::int32_t>(history_).subspan(sv_synced_history_),
          /*generated=*/false);
      sv_synced_history_ = history_.size();
    }
    const std::int32_t anchor_arr[1] = {anchor};
    AddDraftVocabTokens(std::span<const std::int32_t>(anchor_arr, 1),
                        /*generated=*/true);
    if (sv_active_ && sv_miss_ema_ >= kDraftVocabMissDisable) {
      sv_active_ = false;
    } else if (!sv_active_ && sv_miss_ema_ < kDraftVocabMissEnable) {
      sv_active_ = true;
    }
    use_short_vocab = sv_active_ && !sv_ids_.empty();
    if (use_short_vocab) {
      if (!FlushDraftVocab(error)) return false;
    }
  }

  const std::int32_t eos = model_.tokenizer().eos();
  std::int32_t cur_tok = anchor;
  const float* cur_h = d_pending_h_;
  float cum_prob = 1.0f;

  for (std::uint32_t step = 0; step < count; ++step) {
    std::int32_t draft_tok = 0;
    float draft_prob = 1.0f;
    const std::int32_t one[1] = {cur_tok};
    const bool need_h_out = (step + 1u < count);
    if (!RunMtpLayer(std::span<const std::int32_t>(one, 1), cur_h,
                     position_ + step, nullptr, nullptr,
                     /*inject_images=*/false, /*want_argmax=*/true,
                     need_h_out ? d_mtp_h_tmp_ : nullptr, &draft_tok,
                     &draft_prob, use_short_vocab, error)) {
      return false;
    }
    if (step == 0) {
      mtp_anchor_cached_ = true;
      mtp_anchor_tok_ = anchor;
      if (first_floor > 0.0f && draft_prob < first_floor) break;
    }
    out_drafts->push_back(draft_tok);
    if (out_confs) out_confs->push_back(draft_prob);
    if (draft_tok == eos) break;
    cum_prob *= draft_prob;
    if (conf_floor > 0.0f) {
      // Depth-aware confidence gate:
      // - Allow chaining draft 1 (K=2) unless draft 0 is genuinely uncertain
      //   (< 0.5 * conf_floor, e.g. < 0.35 for conf_floor = 0.70).
      // - Require high cumulative confidence (>= 0.80 * conf_floor, e.g. >= 0.56)
      //   before chaining draft 2+ (K >= 3) where W >= 4 verify costs more.
      const float step_thr =
          (step == 0) ? (0.50f * conf_floor) : (0.80f * conf_floor);
      const float metric = (step == 0) ? draft_prob : cum_prob;
      if (metric < step_thr) break;
    }
    cur_tok = draft_tok;
    cur_h = d_mtp_h_tmp_;
  }
  return true;
}

bool Session::VerifyTokens(std::span<const std::int32_t> tokens,
                           std::string* error) {
  if (tokens.empty() || tokens.size() > kVerifyMax) {
    if (error) *error = "ling32air: VerifyTokens count out of range";
    return false;
  }
  if (position_ + tokens.size() > max_context_) {
    if (error) *error = "ling32air: context limit exceeded in VerifyTokens";
    return false;
  }
  if (write_hook_ != nullptr) {
    write_hook_(write_hook_data_, position_,
                position_ + static_cast<std::uint32_t>(tokens.size()));
  }

  verify_tokens_.assign(tokens.begin(), tokens.end());
  if (!EvalChunk(tokens, position_, /*compute_last_logits=*/false, nullptr,
                 /*save_kda_snaps=*/tokens.size() > 1,
                 /*compute_all_logits=*/true, error)) {
    verify_tokens_.clear();
    return false;
  }
  return true;
}

std::span<const float> Session::PassLogits(std::uint32_t index) const {
  const std::size_t nv = model_.config().n_vocab;
  return std::span<const float>(
      pass_logits_.data() + static_cast<std::size_t>(index) * nv, nv);
}

bool Session::Keep(std::uint32_t kept, std::string* error) {
  const auto& cfg = model_.config();
  const std::uint32_t total = static_cast<std::uint32_t>(verify_tokens_.size());
  if (kept == 0 || kept > total) {
    if (error) *error = "ling32air: invalid Keep(kept) count";
    return false;
  }

  // 1. Restore KDA recurrent + conv states from snapshot `kept - 1` if needed.
  if (kept < total) {
    const std::size_t snap_idx = kept - 1;
    const std::size_t kda_state_elems =
        static_cast<std::size_t>(cfg.n_head) * cfg.kda_head_dim *
        cfg.kda_head_dim;
    const std::size_t kda_conv_elems =
        static_cast<std::size_t>(cfg.kda_d_inner) * (cfg.ssm_d_conv - 1);
    for (std::uint32_t i = 0; i < cfg.n_kda_layers; ++i) {
      if (hipMemcpyAsync(kda_state_[i],
                         kda_state_snaps_[i] + snap_idx * kda_state_elems,
                         kda_state_elems * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_) != hipSuccess ||
          hipMemcpyAsync(kda_conv_q_[i],
                         kda_conv_q_snaps_[i] + snap_idx * kda_conv_elems,
                         kda_conv_elems * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_) != hipSuccess ||
          hipMemcpyAsync(kda_conv_k_[i],
                         kda_conv_k_snaps_[i] + snap_idx * kda_conv_elems,
                         kda_conv_elems * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_) != hipSuccess ||
          hipMemcpyAsync(kda_conv_v_[i],
                         kda_conv_v_snaps_[i] + snap_idx * kda_conv_elems,
                         kda_conv_elems * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
        if (error) *error = "ling32air: failed to restore KDA snapshots";
        return false;
      }
    }
  }

  // 2. Sync MTP KV cache for accepted tokens and update d_pending_h_.
  const bool anchor_already_exact =
      mtp_anchor_cached_ && mtp_anchor_tok_ == verify_tokens_[0];
  if (enable_mtp_) {
    const std::size_t row_bytes =
        static_cast<std::size_t>(cfg.d_model) * sizeof(float);
    if (anchor_already_exact) {
      // mtp_kv_[position_] was already populated during DraftMtp step 0 using
      // the exact trunk d_pending_h_. Only refresh accepted drafts [1..kept-1].
      if (kept > 1) {
        if (!RunMtpLayer(
                std::span<const std::int32_t>(verify_tokens_.data() + 1,
                                             kept - 1),
                d_h_nextn_, position_ + 1, nullptr, nullptr,
                /*inject_images=*/false, /*want_argmax=*/false, nullptr,
                nullptr, nullptr, /*use_short_vocab=*/false, error)) {
          return false;
        }
      }
    } else {
      if (hipMemcpyAsync(d_h_shift_, d_pending_h_, row_bytes,
                         hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
        if (error) *error = "ling32air: failed to stage pending_h";
        return false;
      }
      if (kept > 1) {
        if (hipMemcpyAsync(d_h_shift_ + cfg.d_model, d_h_nextn_,
                           static_cast<std::size_t>(kept - 1) * row_bytes,
                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
          if (error) *error = "ling32air: failed to stage trunk h_nextn";
          return false;
        }
      }
      if (!RunMtpLayer(
              std::span<const std::int32_t>(verify_tokens_.data(), kept),
              d_h_shift_, position_, nullptr, nullptr,
              /*inject_images=*/false, /*want_argmax=*/false, nullptr, nullptr,
              nullptr, /*use_short_vocab=*/false, error)) {
        return false;
      }
    }
    if (hipMemcpyAsync(
            d_pending_h_,
            d_h_nextn_ + static_cast<std::size_t>(kept - 1) * cfg.d_model,
            row_bytes, hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
      if (error) *error = "ling32air: failed to update pending_h";
      return false;
    }
  }
  mtp_anchor_cached_ = false;
  mtp_anchor_tok_ = -1;

  // 3. Update host frontier logits, history, short-vocab ring, and position.
  const auto chosen = PassLogits(kept - 1);
  last_logits_.assign(chosen.begin(), chosen.end());
  history_.insert(history_.end(), verify_tokens_.begin(),
                  verify_tokens_.begin() + kept);
  if (sv_on_) {
    // verify_tokens_[0] (anchor) was already observed in DraftMtp when drafted;
    // observe any accepted drafts [1..kept-1] (or all kept if lookup-drafted).
    if (anchor_already_exact) {
      if (kept > 1u) {
        AddDraftVocabTokens(
            std::span<const std::int32_t>(verify_tokens_.data() + 1, kept - 1),
            /*generated=*/true);
      }
    } else {
      AddDraftVocabTokens(
          std::span<const std::int32_t>(verify_tokens_.data(), kept),
          /*generated=*/true);
    }
    sv_synced_history_ = history_.size();
  }
  position_ += kept;
  verify_tokens_.clear();
  return true;
}

bool Session::EvalChunk(std::span<const std::int32_t> tokens,
                        std::uint32_t pos_start, bool compute_last_logits,
                        std::vector<float>* logits_out, bool save_kda_snaps,
                        bool compute_all_logits, std::string* error) {
  const auto& cfg = model_.config();
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  const bool batched = (n > kDecodeMax);
  auto blas = static_cast<hipblasHandle_t>(blas_);
  const bool prof = batched && (std::getenv("LING32_PF_PROFILE") != nullptr);
  double ms_kda = 0.0, ms_kda_rec = 0.0, ms_mla = 0.0, ms_ffn = 0.0,
         ms_mtp = 0.0;
  const auto tic = [&]() {
    if (prof) (void)hipStreamSynchronize(stream_);
    return std::chrono::steady_clock::now();
  };
  const auto toc = [&](auto t0) {
    if (!prof) return 0.0;
    (void)hipStreamSynchronize(stream_);
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };
  const auto t_all0 = tic();

  std::int32_t cur_offset = rope_offset_;
  bool has_2d = false;
  bool need_rope_t = (cur_offset != 0);
  const auto spans = images_ ? images_->Spans() : std::span<const ImageSpan>{};

  for (std::uint32_t i = 0; i < n; ++i) {
    const std::uint32_t idx = pos_start + i;
    h_pos_[i] = static_cast<std::int32_t>(idx);
    const ImageSpan* hit = nullptr;
    for (const auto& s : spans) {
      if (idx >= s.first && idx < s.End()) {
        hit = &s;
        break;
      }
    }
    if (hit != nullptr) {
      const std::int32_t p0 =
          static_cast<std::int32_t>(hit->first) + cur_offset;
      const std::uint32_t local = idx - hit->first;
      const std::int32_t y = static_cast<std::int32_t>(local / hit->width);
      const std::int32_t x = static_cast<std::int32_t>(local % hit->width);
      h_rope_t_[i] = p0;
      h_rope_hw_[2 * i] = p0 + y;
      h_rope_hw_[2 * i + 1] = p0 + x;
      has_2d = true;
      need_rope_t = true;
      if (idx + 1 == hit->End()) {
        cur_offset += static_cast<std::int32_t>(hit->RopeSpan()) -
                      static_cast<std::int32_t>(hit->Rows());
      }
    } else {
      const std::int32_t p = static_cast<std::int32_t>(idx) + cur_offset;
      h_rope_t_[i] = p;
      h_rope_hw_[2 * i] = p;
      h_rope_hw_[2 * i + 1] = p;
      if (cur_offset != 0) need_rope_t = true;
    }
  }

  if (hipMemcpyAsync(d_tokens_, tokens.data(), n * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_) != hipSuccess ||
      hipMemcpyAsync(d_pos_, h_pos_.data(), n * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_) != hipSuccess) {
    if (error) *error = "ling32air: failed to copy chunk tokens/positions";
    return false;
  }
  const std::int32_t* rope_t_ptr = nullptr;
  const std::int32_t* rope_hw_ptr = nullptr;
  if (need_rope_t) {
    if (hipMemcpyAsync(d_rope_t_, h_rope_t_.data(), n * sizeof(std::int32_t),
                       hipMemcpyHostToDevice, stream_) != hipSuccess) {
      if (error) *error = "ling32air: failed to copy chunk rope_t";
      return false;
    }
    rope_t_ptr = d_rope_t_;
  }
  if (has_2d) {
    if (hipMemcpyAsync(d_rope_hw_, h_rope_hw_.data(),
                       2u * n * sizeof(std::int32_t), hipMemcpyHostToDevice,
                       stream_) != hipSuccess) {
      if (error) *error = "ling32air: failed to copy chunk rope_hw";
      return false;
    }
    rope_hw_ptr = d_rope_hw_;
  }
  const std::int32_t* q_rope_t = rope_t_ptr ? rope_t_ptr : d_pos_;

  if (model_.tok_embd().type != LING32_TYPE_Q8_0) {
    if (error) *error = "ling32air: token_embd.weight must be Q8_0";
    return false;
  }
  if (!CheckKernel(ling32_embed_q8_0(model_.tok_embd().ptr, d_tokens_, n,
                                     cfg.d_model, d_hidden_, stream_),
                   "embed_q8_0", error) ||
      (has_2d && !InjectImageEmbeddings(d_hidden_, pos_start, n, error))) {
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
    const auto t_att0 = tic();
    if (L.is_kda) {
      const std::uint32_t kidx = L.state_index;
      if (!LaunchProjPair(L.wq, d_q_, cfg.kda_d_inner, L.wk, d_k_,
                          cfg.kda_d_inner, d_norm_, norm_h, cfg.d_model, n,
                          d_gemv_scratch_, blas, stream_, "kda_qk", error) ||
          !LaunchProj(L.wv, d_norm_, norm_h, d_v_, cfg.kda_d_inner, cfg.d_model,
                      n, d_gemv_scratch_, blas, stream_, "kda_v", error)) {
        return false;
      }

      if (save_kda_snaps) {
        if (!CheckKernel(
                ling32_kda_conv1d_silu_qkv_snap(
                    d_q_, d_k_, d_v_,
                    static_cast<const float*>(L.ssm_conv1d_q.ptr),
                    static_cast<const float*>(L.ssm_conv1d_k.ptr),
                    static_cast<const float*>(L.ssm_conv1d_v.ptr),
                    kda_conv_q_[kidx], kda_conv_k_[kidx], kda_conv_v_[kidx],
                    kda_conv_q_snaps_[kidx], kda_conv_k_snaps_[kidx],
                    kda_conv_v_snaps_[kidx], d_q_, d_k_, d_v_, n,
                    cfg.kda_d_inner, stream_),
                "kda_conv_qkv_snap", error)) {
          return false;
        }
      } else {
        if (!CheckKernel(
                ling32_kda_conv1d_silu_qkv(
                    d_q_, d_k_, d_v_,
                    static_cast<const float*>(L.ssm_conv1d_q.ptr),
                    static_cast<const float*>(L.ssm_conv1d_k.ptr),
                    static_cast<const float*>(L.ssm_conv1d_v.ptr),
                    kda_conv_q_[kidx], kda_conv_k_[kidx], kda_conv_v_[kidx],
                    d_q_, d_k_, d_v_, n, cfg.kda_d_inner, stream_),
                "kda_conv_qkv", error)) {
          return false;
        }
      }

      if (!LaunchProjPair(L.ssm_f_a, d_f_a_, cfg.kda_d_inner, L.ssm_g_a, d_g_a_,
                          cfg.kda_d_inner, d_norm_, norm_h, cfg.d_model, n,
                          d_gemv_scratch_, blas, stream_, "kda_fg", error) ||
          !LaunchProj(L.ssm_beta, d_norm_, norm_h, d_beta_, cfg.n_head,
                      cfg.d_model, n, d_gemv_scratch_, blas, stream_,
                      "kda_beta", error)) {
        return false;
      }

      if (save_kda_snaps) {
        if (!CheckKernel(
                ling32_kda_recurrence_snap(
                    d_q_, d_k_, d_v_, d_f_a_,
                    static_cast<const float*>(L.ssm_dt_b.ptr),
                    static_cast<const float*>(L.ssm_a.ptr), d_beta_, d_g_a_,
                    static_cast<const float*>(L.ssm_norm.ptr), kda_state_[kidx],
                    kda_state_snaps_[kidx], d_attn_out_, n, cfg.n_head,
                    cfg.kda_gate_lower_bound, cfg.rms_norm_eps, stream_),
                "kda_recurrence_snap", error)) {
          return false;
        }
      } else {
        const auto t_rec0 = tic();
        if (!CheckKernel(
                ling32_kda_recurrence(
                    d_q_, d_k_, d_v_, d_f_a_,
                    static_cast<const float*>(L.ssm_dt_b.ptr),
                    static_cast<const float*>(L.ssm_a.ptr), d_beta_, d_g_a_,
                    static_cast<const float*>(L.ssm_norm.ptr), kda_state_[kidx],
                    d_attn_out_, n, cfg.n_head, cfg.kda_gate_lower_bound,
                    cfg.rms_norm_eps, stream_),
                "kda_recurrence", error)) {
          return false;
        }
        ms_kda_rec += toc(t_rec0);
      }

      if (batched) {
        if (!CheckKernel(ling32_cast_f32_to_f16(
                             d_attn_out_, d_ffn_mid_h_,
                             static_cast<std::uint64_t>(n) * cfg.kda_d_inner,
                             stream_),
                         "kda_cast_attn_out", error) ||
            !LaunchProjAdd(L.wo, nullptr, d_ffn_mid_h_, d_hidden_, d_hidden_,
                           cfg.d_model, cfg.kda_d_inner, n, d_gemv_scratch_,
                           stream_, "kda_wo_add", error)) {
          return false;
        }
      } else {
        if (!LaunchProjAdd(L.wo, d_attn_out_, nullptr, d_hidden_, d_hidden_,
                           cfg.d_model, cfg.kda_d_inner, n, d_gemv_scratch_,
                           stream_, "kda_wo_add", error)) {
          return false;
        }
      }
      ms_kda += toc(t_att0);
    } else {
      const std::uint32_t midx = L.state_index;
      const std::uint32_t q_total = cfg.n_head * cfg.qk_head_dim;  // 6144
      if (!LaunchProjPair(L.wq, d_q_, q_total, L.wkv_a_mqa, d_kva_, cfg.mla_dk,
                          d_norm_, norm_h, cfg.d_model, n, d_gemv_scratch_,
                          blas, stream_, "mla_q_kva", error)) {
        return false;
      }

      if (!CheckKernel(
              ling32_mla_kv_prep_store(
                  d_kva_, static_cast<const float*>(L.attn_kv_a_norm.ptr),
                  mla_kv_[midx], max_context_, d_pos_, rope_t_ptr, rope_hw_ptr,
                  n, cfg.kv_lora_rank, cfg.qk_rope_head_dim, cfg.rope_freq_base,
                  cfg.rms_norm_eps, stream_),
              "mla_kv_prep_store", error)) {
        return false;
      }

      const std::uint32_t total_kv = pos_start + n;
      const bool use_flash_mla =
          batched && L.wk_b_f16.ptr != nullptr && L.wv_b_f16.ptr != nullptr &&
          (n > kMlaAbsorbedPrefillMax || total_kv <= 4u * n);
      if (use_flash_mla) {
        // Non-absorbed causal FP16 WMMA Flash-MLA over 4096-row KV strips.
        if (!CheckKernel(
                ling32_mrope_neox(d_q_, q_rope_t, rope_hw_ptr, n, cfg.n_head,
                                  q_total, cfg.qk_head_dim,
                                  cfg.qk_nope_head_dim, cfg.qk_rope_head_dim,
                                  cfg.rope_freq_base, nullptr, 0, 0, stream_),
                "mla_q_mrope_inplace", error) ||
            !CheckKernel(
                ling32_cast_f32_to_f16(d_q_, d_mla_q16_,
                                       static_cast<std::uint64_t>(n) * q_total,
                                       stream_),
                "mla_cast_q16", error)) {
          return false;
        }

        const float one = 1.0f;
        const float zero = 0.0f;
        const int kv_out_dim =
            static_cast<int>(cfg.n_head * cfg.qk_nope_head_dim);  // 4096
        const int kv_in_dim = static_cast<int>(cfg.kv_lora_rank);  // 512
        const int cache_ld = static_cast<int>(cfg.mla_dk);         // 576
        for (std::uint32_t kv_start = 0; kv_start < total_kv;
             kv_start += kMlaPrefillStripKv) {
          const std::uint32_t kv_rows =
              std::min(kMlaPrefillStripKv, total_kv - kv_start);
          const std::uint16_t* kv_ptr =
              mla_kv_[midx] + static_cast<std::size_t>(kv_start) * cfg.mla_dk;
          if (hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, kv_out_dim,
                            static_cast<int>(kv_rows), kv_in_dim, &one,
                            L.wk_b_f16.ptr, HIP_R_16F, kv_in_dim, kv_ptr,
                            HIP_R_16F, cache_ld, &zero, d_mla_kn16_, HIP_R_16F,
                            kv_out_dim, HIPBLAS_COMPUTE_32F,
                            HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS ||
              hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, kv_out_dim,
                            static_cast<int>(kv_rows), kv_in_dim, &one,
                            L.wv_b_f16.ptr, HIP_R_16F, kv_in_dim, kv_ptr,
                            HIP_R_16F, cache_ld, &zero, d_mla_v16_, HIP_R_16F,
                            kv_out_dim, HIPBLAS_COMPUTE_32F,
                            HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
            if (error) *error = "ling32air: Flash-MLA KV decompress failed";
            return false;
          }
          const int merge_in = (kv_start > 0) ? 1 : 0;
          const int normalize_out =
              (kv_start + kv_rows >= total_kv) ? 1 : 0;
          if (!CheckKernel(
                  ling32_mla_pack_k16(d_mla_kn16_, mla_kv_[midx], kv_start,
                                      kv_rows, d_mla_k16_, stream_),
                  "mla_pack_k16", error) ||
              !CheckKernel(
                  ling32_mla_prefill_wmma(d_mla_q16_, d_mla_k16_, d_mla_v16_,
                                          d_attn_out_, d_mla_m_, d_mla_l_, n,
                                          pos_start, kv_start, kv_rows,
                                          mla_scale, merge_in, normalize_out,
                                          stream_),
                  "mla_prefill_wmma", error)) {
            return false;
          }
        }
      } else {
        if (!LaunchGrouped(L.wk_b, d_q_, d_q_abs_, cfg.kv_lora_rank,
                           cfg.qk_nope_head_dim, cfg.n_head, n, q_total,
                           cfg.qk_head_dim,
                           static_cast<std::uint64_t>(cfg.n_head) * cfg.mla_dk,
                           cfg.mla_dk, stream_, "mla_wk_b", error) ||
            !CheckKernel(
                ling32_mrope_neox(
                    d_q_, q_rope_t, rope_hw_ptr, n, cfg.n_head, q_total,
                    cfg.qk_head_dim, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim,
                    cfg.rope_freq_base, d_q_abs_ + cfg.kv_lora_rank,
                    static_cast<std::uint64_t>(cfg.n_head) * cfg.mla_dk,
                    cfg.mla_dk, stream_),
                "mla_q_mrope", error)) {
          return false;
        }

        const bool use_absorbed_wmma =
            cfg.n_head == 32u && cfg.mla_dk == 576u &&
            cfg.kv_lora_rank == 512u && total_kv >= kMlaAbsorbedWmmaMinKv &&
            static_cast<std::size_t>(n) * cfg.n_head * cfg.mla_dk <=
                static_cast<std::size_t>(kPrefillMax) * cfg.n_head *
                    cfg.qk_head_dim &&
            ling32_mla_attention_wmma_work(n, total_kv) <= mla_work_floats_;
        if (use_absorbed_wmma) {
          if (!CheckKernel(
                  ling32_cast_f32_to_f16(
                      d_q_abs_, d_mla_q16_,
                      static_cast<std::uint64_t>(n) * cfg.n_head * cfg.mla_dk,
                      stream_),
                  "mla_cast_q_abs16", error) ||
              !CheckKernel(
                  ling32_mla_attention_wmma(
                      d_mla_q16_, mla_kv_[midx], max_context_, d_pos_, total_kv,
                      mla_scale, d_mla_ctx_, n, cfg.n_head, cfg.mla_dk,
                      cfg.kv_lora_rank, d_mla_work_, mla_work_floats_, stream_),
                  "mla_attention_wmma", error)) {
            return false;
          }
        } else {
          for (std::uint32_t off = 0; off < n; off += kMlaAttnSlice) {
            const std::uint32_t sn = std::min(kMlaAttnSlice, n - off);
            if (!CheckKernel(
                    ling32_mla_attention(
                        d_q_abs_ + static_cast<std::size_t>(off) * cfg.n_head *
                                       cfg.mla_dk,
                        mla_kv_[midx], max_context_, d_pos_ + off, mla_scale,
                        d_mla_ctx_ + static_cast<std::size_t>(off) *
                                         cfg.n_head * cfg.kv_lora_rank,
                        sn, cfg.n_head, cfg.mla_dk, cfg.kv_lora_rank,
                        d_mla_work_, mla_work_floats_, stream_),
                    "mla_attention", error)) {
              return false;
            }
          }
        }

        if (!LaunchGrouped(
                L.wv_b, d_mla_ctx_, d_attn_out_, cfg.v_head_dim,
                cfg.kv_lora_rank, cfg.n_head, n,
                static_cast<std::uint64_t>(cfg.n_head) * cfg.kv_lora_rank,
                cfg.kv_lora_rank,
                static_cast<std::uint64_t>(cfg.n_head) * cfg.v_head_dim,
                cfg.v_head_dim, stream_, "mla_wv_b", error)) {
          return false;
        }
      }

      if (!LaunchProj(L.attn_gate, d_norm_, norm_h, d_beta_, cfg.n_head,
                      cfg.d_model, n, d_gemv_scratch_, blas, stream_,
                      "mla_attn_gate", error) ||
          !CheckKernel(ling32_head_gate_mul(d_attn_out_, d_beta_, n, cfg.n_head,
                                            cfg.v_head_dim, stream_),
                       "mla_head_gate_mul", error)) {
        return false;
      }

      if (batched) {
        if (!CheckKernel(
                ling32_cast_f32_to_f16(
                    d_attn_out_, d_ffn_mid_h_,
                    static_cast<std::uint64_t>(n) * cfg.n_head * cfg.v_head_dim,
                    stream_),
                "mla_cast_attn_out", error) ||
            !LaunchProjAdd(L.wo, nullptr, d_ffn_mid_h_, d_hidden_, d_hidden_,
                           cfg.d_model, cfg.n_head * cfg.v_head_dim, n,
                           d_gemv_scratch_, stream_, "mla_wo_add", error)) {
          return false;
        }
      } else {
        if (!LaunchProjAdd(L.wo, d_attn_out_, nullptr, d_hidden_, d_hidden_,
                           cfg.d_model, cfg.n_head * cfg.v_head_dim, n,
                           d_gemv_scratch_, stream_, "mla_wo_add", error)) {
          return false;
        }
      }
      ms_mla += toc(t_att0);
    }

    // 3. Pre-FFN RMSNorm (+ FP16 cast once when batched)
    const auto t_ffn0 = tic();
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
                            d_gemv_scratch_, blas, stream_, "dense_ffn_gu",
                            error) ||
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
                          cfg.d_model, n, d_gemv_scratch_, blas, stream_,
                          "dense_ffn_gate", error) ||
              !LaunchProj(L.ffn_up, d_norm_, nullptr, d_ffn_mid_, cfg.d_ff,
                          cfg.d_model, n, d_gemv_scratch_, blas, stream_,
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
                      cfg.n_expert, cfg.d_model, n, d_gemv_scratch_, blas,
                      stream_, "moe_router", error) ||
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
        const std::uint32_t n_tiles = (n_slots / 128u) + cfg.n_expert;
        if (!CheckKernel(
                ling32_f16_routed_plan_gpu(d_expert_ids_, n_slots, cfg.n_expert,
                                           d_routed_rows_, d_routed_bounds_,
                                           d_routed_tiles_, n_tiles,
                                           d_routed_cursors_, stream_),
                "moe_routed_plan_gpu", error)) {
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
                ling32_f16_routed_f16(L.ffn_down_exps.type, L.ffn_down_exps.ptr,
                                      L.exp_down_bytes, d_exp_mid_h_, 1,
                                      d_routed_rows_, d_routed_bounds_,
                                      d_routed_tiles_, n_tiles, d_exp_out_h_,
                                      cfg.d_model, cfg.d_ff_exp, stream_),
                "moe_f16_routed_down", error) ||
            !CheckKernel(ling32_sum_slots_add_f16(d_exp_out_h_, d_hidden_, n,
                                                  cfg.n_expert_used,
                                                  cfg.d_model, stream_),
                         "moe_sum_slots_add", error)) {
          return false;
        }

        if (!LaunchProjPair(L.ffn_gate_shexp, d_q_, cfg.d_ff_shexp,
                            L.ffn_up_shexp, d_ffn_mid_, cfg.d_ff_shexp, d_norm_,
                            norm_h, cfg.d_model, n, d_gemv_scratch_, blas,
                            stream_, "shexp_gu", error) ||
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
                          cfg.d_ff_shexp, cfg.d_model, n, d_gemv_scratch_, blas,
                          stream_, "shexp_gate", error) ||
              !LaunchProj(L.ffn_up_shexp, d_norm_, nullptr, d_exp_up_,
                          cfg.d_ff_shexp, cfg.d_model, n, d_gemv_scratch_, blas,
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
    ms_ffn += toc(t_ffn0);
  }

  // Compute post-output_norm hidden states for all tokens in chunk (used for
  // LM head AND MTP h_nextn when MTP is active).
  const bool need_all_h = enable_mtp_ || compute_all_logits;
  if (need_all_h) {
    if (!CheckKernel(
            ling32_rms_norm(d_hidden_,
                            static_cast<const float*>(model_.output_norm().ptr),
                            d_h_nextn_, n, cfg.d_model, cfg.d_model,
                            cfg.rms_norm_eps, stream_),
            "output_norm_all", error)) {
      return false;
    }
  }

  if (compute_all_logits) {
    if (!LaunchProj(model_.output(), d_h_nextn_, nullptr, d_verify_logits_,
                    cfg.n_vocab, cfg.d_model, n, d_gemv_scratch_, blas, stream_,
                    "verify_lm_head", error)) {
      return false;
    }
    const std::size_t tot = static_cast<std::size_t>(n) * cfg.n_vocab;
    pass_logits_.resize(tot);
    if (hipMemcpyAsync(pass_logits_.data(), d_verify_logits_,
                       tot * sizeof(float), hipMemcpyDeviceToHost, stream_) !=
            hipSuccess ||
        hipStreamSynchronize(stream_) != hipSuccess) {
      if (error) *error = "ling32air: failed to copy verify logits";
      return false;
    }
    return true;
  }

  // Normal Evaluate path: compute last token logits first (before MTP reuses
  // d_hidden_), then advance MTP KV cache and d_pending_h_ if enabled.
  if (compute_last_logits) {
    const float* last_norm = nullptr;
    if (need_all_h) {
      last_norm = d_h_nextn_ + static_cast<std::size_t>(n - 1) * cfg.d_model;
    } else {
      const float* last_h =
          d_hidden_ + static_cast<std::size_t>(n - 1) * cfg.d_model;
      if (!CheckKernel(
              ling32_rms_norm(
                  last_h, static_cast<const float*>(model_.output_norm().ptr),
                  d_norm_, 1, cfg.d_model, cfg.d_model, cfg.rms_norm_eps,
                  stream_),
              "output_norm", error)) {
        return false;
      }
      last_norm = d_norm_;
    }

    if (!LaunchProj(model_.output(), last_norm, nullptr, d_logits_, cfg.n_vocab,
                    cfg.d_model, 1, d_gemv_scratch_, blas, stream_, "lm_head",
                    error)) {
      return false;
    }

    logits_out->resize(cfg.n_vocab);
    if (hipMemcpyAsync(logits_out->data(), d_logits_,
                       cfg.n_vocab * sizeof(float), hipMemcpyDeviceToHost,
                       stream_) != hipSuccess) {
      if (error) *error = "ling32air: failed to copy logits to host";
      return false;
    }
  }

  // Advance MTP KV cache for this committed chunk and update d_pending_h_.
  if (enable_mtp_) {
    const auto t_mtp0 = tic();
    const std::size_t row_bytes =
        static_cast<std::size_t>(cfg.d_model) * sizeof(float);
    if (hipMemcpyAsync(d_h_shift_, d_pending_h_, row_bytes,
                       hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
      if (error) *error = "ling32air: failed to stage pending_h";
      return false;
    }
    if (n > 1) {
      if (hipMemcpyAsync(d_h_shift_ + cfg.d_model, d_h_nextn_,
                         static_cast<std::size_t>(n - 1) * row_bytes,
                         hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
        if (error) *error = "ling32air: failed to stage h_nextn";
        return false;
      }
    }
    if (!RunMtpLayer(tokens, d_h_shift_, pos_start, rope_t_ptr, rope_hw_ptr,
                     /*inject_images=*/has_2d, /*want_argmax=*/false, nullptr,
                     nullptr, nullptr, /*use_short_vocab=*/false, error)) {
      return false;
    }
    if (hipMemcpyAsync(
            d_pending_h_,
            d_h_nextn_ + static_cast<std::size_t>(n - 1) * cfg.d_model,
            row_bytes, hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
      if (error) *error = "ling32air: failed to save pending_h";
      return false;
    }
    ms_mtp += toc(t_mtp0);
  }

  rope_offset_ = cur_offset;

  if (prof) {
    const double ms_all = toc(t_all0);
    std::fprintf(stderr,
                 "[ling32_pf n=%u pos=%u] total=%.1f ms (%.0f tok/s) "
                 "kda=%.1f (rec=%.1f) mla=%.1f ffn=%.1f mtp=%.1f\n",
                 n, pos_start, ms_all,
                 ms_all > 0.0 ? (1000.0 * n / ms_all) : 0.0, ms_kda, ms_kda_rec,
                 ms_mla, ms_ffn, ms_mtp);
  }

  if (compute_last_logits) {
    if (hipStreamSynchronize(stream_) != hipSuccess) {
      if (error) *error = "ling32air: stream sync failed";
      return false;
    }
  }

  return true;
}

}  // namespace gufo::models::ling32_air
