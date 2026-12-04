#ifndef LING32AIR_RUNTIME_LING32_RUNTIME_HPP_
#define LING32AIR_RUNTIME_LING32_RUNTIME_HPP_

// Multi-shard GGUF HIP model loader and single-session autoregressive runtime
// for inclusionAI/Ling-3.2-air (bailingmoe3) on gfx1151.

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "runtime/tokenizer.hpp"

namespace gufo::models::ling32_air {

struct Config {
  std::uint32_t block_count = 43;
  std::uint32_t nextn_layers = 1;
  std::uint32_t n_layer = 42;  // trunk layers = block_count - nextn_layers
  std::uint32_t context_length = 262144;
  std::uint32_t d_model = 2560;
  std::uint32_t d_ff = 6144;
  std::uint32_t n_head = 32;
  std::uint32_t n_vocab = 157184;
  std::uint32_t leading_dense = 2;

  // KDA (linear recurrent attention)
  std::uint32_t kda_head_dim = 128;
  std::uint32_t kda_d_inner = 4096;  // n_head * kda_head_dim
  std::uint32_t ssm_d_conv = 4;
  float kda_gate_lower_bound = -5.0f;

  // MLA (latent attention)
  std::uint32_t kv_lora_rank = 512;
  std::uint32_t qk_rope_head_dim = 64;
  std::uint32_t qk_head_dim = 192;
  std::uint32_t qk_nope_head_dim = 128;
  std::uint32_t v_head_dim = 128;
  std::uint32_t mla_dk = 576;  // kv_lora_rank + qk_rope_head_dim
  float rope_freq_base = 6000000.0f;
  float rms_norm_eps = 1e-6f;

  // Grouped top-k MoE
  std::uint32_t n_expert = 512;
  std::uint32_t n_expert_used = 8;
  std::uint32_t n_group = 8;
  std::uint32_t topk_group = 4;
  std::uint32_t d_ff_exp = 768;
  std::uint32_t d_ff_shexp = 768;
  bool expert_weights_norm = true;
  float expert_weights_scale = 2.5f;

  // Per-layer hybrid structure & SwiGLU clamps (length = block_count)
  std::vector<bool> is_kda;
  std::vector<float> swiglu_clamp_exp;
  std::vector<float> swiglu_clamp_shexp;

  std::uint32_t n_kda_layers = 0;
  std::uint32_t n_mla_layers = 0;
};

struct DeviceTensor {
  void* ptr = nullptr;
  int type = -1;
  std::size_t bytes = 0;
};

struct LayerWeights {
  bool is_kda = false;
  bool is_dense_ffn = false;
  std::uint32_t state_index = 0;  // index into KDA or MLA state arrays
  float clamp_exp = 0.0f;
  float clamp_shexp = 0.0f;

  DeviceTensor attn_norm;

  // KDA weights
  DeviceTensor wq;
  DeviceTensor wk;
  DeviceTensor wv;
  DeviceTensor ssm_conv1d_q;
  DeviceTensor ssm_conv1d_k;
  DeviceTensor ssm_conv1d_v;
  DeviceTensor ssm_f_a;
  DeviceTensor ssm_g_a;
  DeviceTensor ssm_beta;
  DeviceTensor ssm_a;
  DeviceTensor ssm_dt_b;
  DeviceTensor ssm_norm;

  // MLA weights
  DeviceTensor wkv_a_mqa;
  DeviceTensor attn_kv_a_norm;
  DeviceTensor wk_b;
  DeviceTensor wv_b;
  DeviceTensor wk_b_f16;  // [32*128][512] F16 transposed per head for Flash-MLA
  DeviceTensor wv_b_f16;  // [32*128][512] F16 for Flash-MLA
  DeviceTensor attn_gate;

  // Shared attention output
  DeviceTensor wo;

  // FFN
  DeviceTensor ffn_norm;
  // Dense FFN (layers 0..leading_dense-1)
  DeviceTensor ffn_gate;
  DeviceTensor ffn_up;
  DeviceTensor ffn_down;

  // MoE FFN (layers leading_dense..n_layer-1 + MTP)
  DeviceTensor ffn_gate_inp;
  DeviceTensor exp_probs_b;
  DeviceTensor ffn_gate_exps;
  DeviceTensor ffn_up_exps;
  DeviceTensor ffn_down_exps;
  std::uint64_t exp_gate_bytes = 0;
  std::uint64_t exp_up_bytes = 0;
  std::uint64_t exp_down_bytes = 0;
  DeviceTensor ffn_gate_shexp;
  DeviceTensor ffn_up_shexp;
  DeviceTensor ffn_down_shexp;

  // MTP (nextn) extra weights for layer n_layer
  DeviceTensor nextn_eh_proj;
  DeviceTensor nextn_enorm;
  DeviceTensor nextn_hnorm;
  DeviceTensor layer_output_norm;
};

class Model {
 public:
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  static std::unique_ptr<Model> Load(const std::filesystem::path& gguf_path,
                                     std::string* error);

  [[nodiscard]] const Config& config() const noexcept { return config_; }
  [[nodiscard]] const Tokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] std::uint64_t weight_bytes() const noexcept {
    return weight_bytes_;
  }
  [[nodiscard]] bool has_mtp() const noexcept { return has_mtp_; }

  [[nodiscard]] const DeviceTensor& tok_embd() const noexcept {
    return tok_embd_;
  }
  [[nodiscard]] const DeviceTensor& output_norm() const noexcept {
    return output_norm_;
  }
  [[nodiscard]] const DeviceTensor& output() const noexcept { return output_; }
  [[nodiscard]] const std::vector<LayerWeights>& layers() const noexcept {
    return layers_;
  }
  [[nodiscard]] const LayerWeights& mtp_layer() const noexcept {
    return mtp_layer_;
  }

 private:
  Model() = default;

  Config config_;
  std::unique_ptr<Tokenizer> tokenizer_;
  DeviceTensor tok_embd_;
  DeviceTensor output_norm_;
  DeviceTensor output_;
  std::vector<LayerWeights> layers_;
  LayerWeights mtp_layer_;
  bool has_mtp_ = false;
  std::uint64_t weight_bytes_ = 0;
  std::vector<void*> owned_allocs_;
};

struct ImageSpan {
  std::uint32_t first = 0;   // first <|image_pad|> token index
  std::uint32_t height = 0;  // merged grid height (oh = px_h / 32)
  std::uint32_t width = 0;   // merged grid width  (ow = px_w / 32)
  [[nodiscard]] std::uint32_t Rows() const noexcept { return height * width; }
  [[nodiscard]] std::uint32_t End() const noexcept { return first + Rows(); }
  [[nodiscard]] std::uint32_t RopeSpan() const noexcept {
    return height > width ? height : width;
  }
};

class ImageInputs {
 public:
  virtual ~ImageInputs() = default;
  [[nodiscard]] virtual std::span<const ImageSpan> Spans() const = 0;
  /// Device FP32 embeddings [span.Rows()][d_model] for image `index`.
  [[nodiscard]] virtual const float* Embeddings(std::size_t index,
                                                std::string* error) = 0;
};

class Session {
 public:
  static constexpr std::uint32_t kPrefillMax = 4096;
  static constexpr std::uint32_t kVerifyMax = 8;

  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  static std::unique_ptr<Session> Create(const Model& model,
                                         std::uint32_t max_context,
                                         std::string* error,
                                         bool enable_mtp = true);

  bool Reset(std::string* error);

  /// Evaluate `tokens` sequentially starting at position `position_`, updating
  /// MLA KV caches, KDA recurrent/conv states, and MTP KV cache in place.
  /// If `logits_out` is non-null, writes the last token's `n_vocab` logits.
  bool Evaluate(std::span<const std::int32_t> tokens,
                std::vector<float>* logits_out, std::string* error);

  /// Evaluate `tokens`, storing the last token's logits in `LastLogits()`.
  bool Prompt(std::span<const std::int32_t> tokens, std::string* error);

  /// Convenience single-token decode step returning greedy argmax token and
  /// optionally filling `logits_out`.
  bool Step(std::int32_t token, std::vector<float>* logits_out,
            std::int32_t* argmax_out, std::string* error);

  /// Single-token decode step updating `LastLogits()`.
  bool Step(std::int32_t token, std::string* error);

  /// Chain up to `max_drafts` speculative tokens from native MTP (`blk.42`)
  /// starting with `anchor` at `position_`. Leaves committed state untouched.
  /// Optional `conf_floor` stops chaining further drafts after a draft whose
  /// softmax probability falls below `conf_floor`; optional `first_floor`
  /// aborts drafting entirely when draft 0's probability falls below it.
  bool DraftMtp(std::int32_t anchor, std::uint32_t max_drafts,
                std::vector<std::int32_t>* out_drafts, std::string* error,
                float conf_floor = 0.0f, float first_floor = 0.0f,
                std::vector<float>* out_confs = nullptr);

  /// Run a multi-token verify pass (1..kVerifyMax tokens) with KDA snapshots
  /// and compute all `n` target logit rows (`PassLogits(0..n-1)`). Call
  /// `Keep(kept)` afterward to commit the accepted prefix.
  bool VerifyTokens(std::span<const std::int32_t> tokens, std::string* error);

  /// Target logits after token `index` of the pending `VerifyTokens` pass.
  [[nodiscard]] std::span<const float> PassLogits(std::uint32_t index) const;

  /// Commit the first `kept` tokens (1..n) of the pending `VerifyTokens` pass,
  /// restoring KDA snapshots if `kept < n` and syncing MTP KV state.
  bool Keep(std::uint32_t kept, std::string* error);

  /// Hook invoked before overwriting KV rows `[first, end)`.
  using WriteHook = void (*)(void*, std::uint32_t first, std::uint32_t end);
  void SetWriteHook(WriteHook fn, void* data) noexcept {
    write_hook_ = fn;
    write_hook_data_ = data;
  }

  /// Attach multimodal image inputs for upcoming prefill chunks.
  void SetImages(std::shared_ptr<ImageInputs> images) {
    images_ = std::move(images);
  }

  /// Current M-RoPE offset (`rope_pos - kv_pos`) for text tokens.
  [[nodiscard]] std::int32_t rope_offset() const noexcept {
    return rope_offset_;
  }
  void SetRopeOffset(std::int32_t offset) noexcept { rope_offset_ = offset; }

  /// Prepare the session to receive a restored state of `n` tokens.
  std::int32_t* BeginRestore(std::uint32_t n);

  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  [[nodiscard]] bool mtp_enabled() const noexcept { return enable_mtp_; }
  [[nodiscard]] std::uint32_t max_context() const noexcept {
    return max_context_;
  }
  [[nodiscard]] std::uint64_t state_bytes() const noexcept {
    return state_bytes_;
  }
  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }
  [[nodiscard]] const std::vector<std::int32_t>& History() const noexcept {
    return history_;
  }
  [[nodiscard]] std::vector<float>& LastLogits() noexcept {
    return last_logits_;
  }
  [[nodiscard]] const std::vector<float>& LastLogits() const noexcept {
    return last_logits_;
  }
  [[nodiscard]] void* MlaKvRows(std::uint32_t mla_index) const {
    return mla_kv_.at(mla_index);
  }
  [[nodiscard]] void* MtpKvRows() const noexcept { return mtp_kv_; }
  [[nodiscard]] void* PendingH() const noexcept { return d_pending_h_; }
  [[nodiscard]] void* KdaState(std::uint32_t kda_index) const {
    return kda_state_.at(kda_index);
  }
  [[nodiscard]] void* KdaConvQ(std::uint32_t kda_index) const {
    return kda_conv_q_.at(kda_index);
  }
  [[nodiscard]] void* KdaConvK(std::uint32_t kda_index) const {
    return kda_conv_k_.at(kda_index);
  }
  [[nodiscard]] void* KdaConvV(std::uint32_t kda_index) const {
    return kda_conv_v_.at(kda_index);
  }

 private:
  explicit Session(const Model& model, std::uint32_t max_context)
      : model_(model), max_context_(max_context) {}

  bool EvalChunk(std::span<const std::int32_t> tokens, std::uint32_t pos_start,
                 bool compute_last_logits, std::vector<float>* logits_out,
                 bool save_kda_snaps, bool compute_all_logits,
                 std::string* error);

  bool RunMtpLayer(std::span<const std::int32_t> tokens, const float* d_h_in,
                   std::uint32_t pos_start, const std::int32_t* d_rope_t,
                   const std::int32_t* d_rope_hw, bool inject_images,
                   bool want_argmax, float* d_h_out, std::int32_t* argmax_out,
                   float* prob_out, bool use_short_vocab, std::string* error);

  bool InitDraftVocab(std::string* error);
  void AddDraftVocabTokens(std::span<const std::int32_t> tokens,
                           bool generated);
  bool FlushDraftVocab(std::string* error);

  struct Top1Pair {
    std::int32_t id;
    float prob;
  };

  const Model& model_;
  std::uint32_t max_context_ = 0;
  bool enable_mtp_ = false;
  std::uint32_t position_ = 0;
  std::int32_t rope_offset_ = 0;
  std::uint64_t state_bytes_ = 0;
  hipStream_t stream_ = nullptr;
  void* blas_ = nullptr;
  WriteHook write_hook_ = nullptr;
  void* write_hook_data_ = nullptr;
  std::shared_ptr<ImageInputs> images_;
  std::vector<std::int32_t> history_;
  std::vector<float> last_logits_;

  // Pending verify pass state
  std::vector<std::int32_t> verify_tokens_;
  std::vector<float> pass_logits_;  // [verify_n * n_vocab]
  bool mtp_anchor_cached_ = false;
  std::int32_t mtp_anchor_tok_ = -1;

  // Persistent session state on device
  // 7 MLA layers: [max_context][576] binary16
  std::vector<std::uint16_t*> mla_kv_;
  // 1 MTP layer (blk.42): [max_context][576] binary16
  std::uint16_t* mtp_kv_ = nullptr;
  float* d_pending_h_ = nullptr;  // [2560] post-output_norm h at position_-1
  // 35 KDA layers: recurrent state [32][128][128] FP32
  std::vector<float*> kda_state_;
  // 35 KDA layers: Q, K, V conv states [4096][3] FP32 each
  std::vector<float*> kda_conv_q_;
  std::vector<float*> kda_conv_k_;
  std::vector<float*> kda_conv_v_;

  // KDA verify snapshots (kVerifyMax - 1 per KDA layer, allocated if MTP/verify)
  std::vector<float*> kda_state_snaps_;
  std::vector<float*> kda_conv_q_snaps_;
  std::vector<float*> kda_conv_k_snaps_;
  std::vector<float*> kda_conv_v_snaps_;

  // MTP & Verify scratch buffers
  float* d_h_nextn_ = nullptr;      // [kPrefillMax][2560]
  float* d_h_shift_ = nullptr;      // [kPrefillMax][2560]
  float* d_mtp_h_tmp_ = nullptr;    // [2560]
  std::int32_t* d_argmax_ = nullptr;  // [kVerifyMax]
  Top1Pair* d_top1_pair_ = nullptr;   // [1] {id, prob} for DraftMtp
  float* d_verify_logits_ = nullptr;  // [kVerifyMax][n_vocab]

  // Short-vocabulary MTP draft head (seed + dynamic conversation ring,
  // automatic fallback to full LM head when miss rate >= 15%).
  bool sv_on_ = false;
  bool sv_active_ = true;
  std::uint32_t sv_cap_ = 0;
  std::uint32_t sv_seed_count_ = 0;
  std::uint32_t sv_ring_ = 0;
  std::uint64_t sv_row_bytes_ = 0;
  float sv_miss_ema_ = 0.0f;
  std::size_t sv_synced_history_ = 0;
  std::vector<std::int32_t> sv_slot_;
  std::vector<std::int32_t> sv_ids_;
  std::vector<std::uint8_t> sv_dirty_;
  std::vector<std::int32_t> sv_dirty_slots_;
  std::vector<std::int32_t> sv_pairs_host_;
  std::uint8_t* d_sv_w_ = nullptr;
  std::int32_t* d_sv_pairs_ = nullptr;

  bool InjectImageEmbeddings(float* d_dst, std::uint32_t pos_start,
                             std::uint32_t n, std::string* error);

  // Reusable per-chunk scratch (sized for kPrefillMax = 4096 tokens)
  std::vector<std::int32_t> h_pos_;
  std::vector<std::int32_t> h_rope_t_;
  std::vector<std::int32_t> h_rope_hw_;
  std::int32_t* d_tokens_ = nullptr;
  std::int32_t* d_pos_ = nullptr;
  std::int32_t* d_rope_t_ = nullptr;
  std::int32_t* d_rope_hw_ = nullptr;
  float* d_hidden_ = nullptr;
  float* d_norm_ = nullptr;
  std::uint16_t* d_norm_h_ = nullptr;
  float* d_q_ = nullptr;
  float* d_k_ = nullptr;
  float* d_v_ = nullptr;
  float* d_f_a_ = nullptr;
  float* d_g_a_ = nullptr;
  float* d_beta_ = nullptr;
  float* d_attn_out_ = nullptr;
  float* d_kva_ = nullptr;
  float* d_q_abs_ = nullptr;       // decode-only [16][32][576]
  float* d_mla_ctx_ = nullptr;     // decode-only [16][32][512]
  float* d_mla_work_ = nullptr;    // split-K scratch
  std::uint64_t mla_work_floats_ = 0;
  // Non-absorbed WMMA Flash-MLA prefill scratch (4096-row KV strip)
  std::uint16_t* d_mla_q16_ = nullptr;   // [kPrefillMax][32][192]
  std::uint16_t* d_mla_kn16_ = nullptr;  // [kMlaStrip][32][128]
  std::uint16_t* d_mla_k16_ = nullptr;   // [kMlaStrip][32][192]
  std::uint16_t* d_mla_v16_ = nullptr;   // [kMlaStrip][32][128]
  float* d_mla_m_ = nullptr;             // [kPrefillMax][32]
  float* d_mla_l_ = nullptr;             // [kPrefillMax][32]
  float* d_ffn_mid_ = nullptr;
  std::uint16_t* d_ffn_mid_h_ = nullptr;
  float* d_router_logits_ = nullptr;
  std::int32_t* d_expert_ids_ = nullptr;
  float* d_expert_w_ = nullptr;
  std::int32_t* d_routed_rows_ = nullptr;
  std::int32_t* d_routed_bounds_ = nullptr;
  std::int32_t* d_routed_cursors_ = nullptr;
  std::int32_t* d_routed_tiles_ = nullptr;
  float* d_exp_gate_ = nullptr;
  float* d_exp_up_ = nullptr;
  float* d_exp_mid_ = nullptr;
  std::uint16_t* d_exp_mid_h_ = nullptr;
  float* d_exp_out_ = nullptr;           // decode-only [16*8][2560]
  std::uint16_t* d_exp_out_h_ = nullptr; // prefill [kPrefillMax*8][2560] F16
  float* d_logits_ = nullptr;
  void* d_gemv_scratch_ = nullptr;

  std::vector<void*> owned_allocs_;
};

}  // namespace gufo::models::ling32_air

#endif  // LING32AIR_RUNTIME_LING32_RUNTIME_HPP_
