#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/text.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat_template.hpp"
#include "continuation_adapter.hpp"
#include "image_cache.hpp"
#include "prompt_lookup.hpp"
#include "runtime/ling32_runtime.hpp"
#include "runtime/ling32_vision.hpp"
#include "runtime/tokenizer.hpp"
#include "text_contract.hpp"
#include "vision_prompt.hpp"

namespace gufo::models::ling32_air {
namespace {

using namespace gufo::ext;

constexpr std::string_view kStateAbi = "ling32-air-gfx1151-state-v3";
// At 32K context, 7 MLA + 1 MTP layers take ~302 MiB + 78.6 MiB KDA.
constexpr std::uint32_t kDefaultContext = 32768;
constexpr std::size_t kBatchTransferStreams = 8;
constexpr std::uint32_t kDefaultMtpDrafts = 3;

struct MtpDraftPolicy {
  bool adaptive = true;
  std::uint32_t max_k_override = 0;
  float conf_floor = 0.70f;
  double lookup_pause_thr = 0.50;
  std::uint32_t lookup_pause_rounds = 32;
};

const MtpDraftPolicy& GetMtpDraftPolicy() noexcept {
  static const MtpDraftPolicy policy = [] {
    MtpDraftPolicy p;
    if (const char* e = std::getenv("LING32_DRAFT_POLICY")) {
      if (std::strcmp(e, "fixed") == 0 || std::strcmp(e, "stock") == 0) {
        p.adaptive = false;
        p.conf_floor = 0.0f;
        p.lookup_pause_rounds = 0;
      } else {
        int maxk = 0;
        float floor = p.conf_floor;
        const int parsed = std::sscanf(e, "%d,%f", &maxk, &floor);
        if (parsed >= 1 && maxk > 0) {
          p.max_k_override = static_cast<std::uint32_t>(maxk);
        }
        if (parsed >= 2 && floor >= 0.0f) {
          p.conf_floor = floor;
        }
      }
    }
    return p;
  }();
  return policy;
}

std::size_t CacheCeilingBytes() {
  return std::max(HostSnapshotCeilingBytes(), HostSnapshotBudgetBytes());
}

bool IsSha256Hex(std::string_view value) noexcept {
  return value.size() == 64 && std::ranges::all_of(value, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

std::vector<std::uint8_t> CompatibilityIdentity(
    std::string_view artifact_fingerprint, std::uint32_t max_context) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Ling-3.2-air disk cache requires an artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=ling32air\n"
           << "artifact_id=" << ext::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=bailingmoe2-byte-bpe-v1\n"
           << "chat_template=bailing-v3-v1\n"
           << "state_abi=" << kStateAbi << '\n'
           << "payload_layout=ling32-rocm-v2-f16-mla-mtp-f32-kda\n"
           << "numerics=ling32-v1\n"
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "prefill_policy=exact\n";
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

std::vector<std::uint8_t> ProcessIdentity(const void* model,
                                          std::uint32_t max_context) {
  std::ostringstream identity;
  identity << "schema=gufo-process-text-continuation-v1\n"
           << "model_instance=" << model << '\n'
           << "context_tokens=" << max_context << '\n';
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

class ImageSource final : public ImageInputs {
 public:
  ImageSource(std::shared_ptr<const ImagePrompt> prompt, VisionEncoder& encoder)
      : prompt_(std::move(prompt)),
        encoder_(&encoder),
        rows_(prompt_->images.size()) {
    for (const auto& image : prompt_->images) spans_.push_back(image.span);
  }

  [[nodiscard]] std::span<const ImageSpan> Spans() const override {
    return spans_;
  }

  [[nodiscard]] const float* Embeddings(std::size_t index,
                                        std::string* error) override {
    auto& rows = rows_.at(index);
    if (!rows) {
      const auto& image = prompt_->images[index];
      const core::Image& pixels = image.image->pixels;
      rows = encoder_->Encode(pixels.pixels.data(), pixels.width, pixels.height,
                              error);
      if (!rows) return nullptr;
      if (rows->rows() != image.span.Rows()) {
        rows.reset();
        if (error) {
          *error = "ling32 vision: encoder row count differs from prompt";
        }
        return nullptr;
      }
    }
    return rows->data();
  }

  [[nodiscard]] const ImagePrompt* prompt() const { return prompt_.get(); }

 private:
  std::shared_ptr<const ImagePrompt> prompt_;
  VisionEncoder* encoder_;
  std::vector<ImageSpan> spans_;
  std::vector<std::shared_ptr<const DeviceRows>> rows_;
};

class ImageContext final : public TextPromptContext {
 public:
  explicit ImageContext(std::shared_ptr<const ImagePrompt> image_prompt)
      : prompt(std::move(image_prompt)) {
    cache_identity = prompt->cache_identity;
    for (const auto& image : prompt->images) {
      const auto identity = prompt->IdentityForPrefix(image.span.first);
      cache_prefixes.push_back(
          {image.span.first, {identity.begin(), identity.end()}});
    }
  }

  [[nodiscard]] std::shared_ptr<const TextPromptContext> Realigned(
      std::span<const TextRunnerToken> tokens, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    auto moved =
        RealignImagePrompt(*prompt, tokens, common, seam, aligned_seam);
    if (!moved) return nullptr;
    return std::make_shared<ImageContext>(
        std::make_shared<const ImagePrompt>(std::move(*moved)));
  }

  [[nodiscard]] std::size_t PrefillStop(std::size_t position,
                                        bool up) const override {
    for (const auto& image : prompt->images) {
      if (position > image.span.first && position < image.span.End()) {
        return up ? image.span.End() : image.span.first;
      }
    }
    return position;
  }

  std::shared_ptr<const ImagePrompt> prompt;
};

class Ling32TextRunnerState final : public TextRunnerState {
 public:
  Ling32TextRunnerState(Session& session, cache::Adapter& adapter,
                        cache::Slot& slot)
      : session_(&session), adapter_(&adapter), slot_(&slot) {}

  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
    lookup_.Clear();
    ResetSpecState();
    set_images(nullptr);
  }

  void ResetSpecState() noexcept {
    mtp_streak_ = 0;
    lookup_ema_ = 0.6;
    lookup_pause_ = 0;
  }

  [[nodiscard]] std::uint32_t mtp_streak() const noexcept {
    return mtp_streak_;
  }
  void ObserveMtp(std::size_t proposed, std::size_t accepted) noexcept {
    if (proposed > 0 && accepted == proposed) {
      ++mtp_streak_;
    } else {
      mtp_streak_ = 0;
    }
  }

  [[nodiscard]] bool LookupPaused() noexcept {
    if (lookup_pause_ > 0) {
      --lookup_pause_;
      return true;
    }
    return false;
  }

  void ObserveLookup(std::size_t proposed, std::size_t accepted, double thr,
                     std::uint32_t pause_rounds) noexcept {
    if (pause_rounds == 0 || proposed == 0) return;
    lookup_ema_ =
        0.7 * lookup_ema_ + 0.3 * static_cast<double>(accepted) / proposed;
    if (lookup_ema_ < thr) {
      lookup_pause_ = pause_rounds;
      lookup_ema_ = 0.6;
    }
  }

  [[nodiscard]] Session& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }
  [[nodiscard]] lookup::PromptLookup<std::int32_t>& lookup() {
    return lookup_;
  }
  [[nodiscard]] const std::shared_ptr<ImageSource>& images() const {
    return images_;
  }
  void set_images(std::shared_ptr<ImageSource> images) {
    images_ = std::move(images);
    session_->SetImages(images_);
  }

 private:
  std::shared_ptr<ImageSource> images_;
  lookup::PromptLookup<std::int32_t> lookup_;
  Session* session_{nullptr};
  cache::Adapter* adapter_{nullptr};
  cache::Slot* slot_{nullptr};
  std::size_t position_{0};
  std::uint32_t mtp_streak_{0};
  double lookup_ema_{0.6};
  std::uint32_t lookup_pause_{0};
};

Ling32TextRunnerState& RequireState(TextRunnerState& state) {
  auto* s = dynamic_cast<Ling32TextRunnerState*>(&state);
  if (s == nullptr) {
    throw std::logic_error("text runner state is not Ling-3.2-air");
  }
  return *s;
}

const Ling32TextRunnerState& RequireState(const TextRunnerState& state) {
  return RequireState(const_cast<TextRunnerState&>(state));
}

std::vector<TextRunnerToken> RunnerTokens(
    std::span<const std::int32_t> tokens) {
  std::vector<TextRunnerToken> converted;
  converted.reserve(tokens.size());
  for (const std::int32_t t : tokens) {
    if (t < 0) {
      throw std::invalid_argument("Ling-3.2-air token ID must not be negative");
    }
    converted.push_back(static_cast<TextRunnerToken>(t));
  }
  return converted;
}

std::vector<std::int32_t> EngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken t : tokens) {
    if (t > static_cast<TextRunnerToken>(
                std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Ling-3.2-air token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(t));
  }
  return converted;
}

class Ling32TextRunner final : public HipTextModelRunner {
 public:
  Ling32TextRunner(std::shared_ptr<Model> model, std::string model_name,
                   std::uint32_t max_context, std::string artifact_fingerprint,
                   std::size_t sessions, bool use_mtp, std::uint32_t mtp_drafts,
                   std::shared_ptr<VisionEncoder> vision)
      : model_(std::move(model)),
        vision_(std::move(vision)),
        model_name_(std::move(model_name)),
        max_context_(max_context),
        sessions_(sessions),
        use_mtp_(use_mtp),
        mtp_drafts_(mtp_drafts),
        eos_id_(model_->tokenizer().eos()),
        eot_id_(model_->tokenizer().Find(Ling32Tokens::kEndOfText)) {
    component_identity_ =
        artifact_fingerprint.empty()
            ? ProcessIdentity(model_.get(), max_context_)
            : CompatibilityIdentity(artifact_fingerprint, max_context_);
  }

  [[nodiscard]] std::string ToolDialectId() const override {
    return std::string(kToolDialectId);
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {Ling32Tokens::kThinkOpen,
            Ling32Tokens::kThinkClose,
            {Ling32Tokens::kThinkClose}};
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    (void)ram;
    auto adapter = std::make_unique<ContinuationAdapter>(
        model_, max_context_, component_identity_, use_mtp_);
    return hip::CreateHipComponentCacheResources(
        std::move(adapter), ledger,
        {[] { return CacheCeilingBytes(); },
         [](std::string_view msg) { server::Logger::Warn("cache", msg); },
         [](std::string_view msg) { server::Logger::Info("cache", msg); },
         kBatchTransferStreams + sessions_});
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& ling = dynamic_cast<ContinuationAdapter&>(adapter);
    return std::make_unique<Ling32TextRunnerState>(ling.GetSession(slot),
                                                   adapter, slot);
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& ling = RequireState(state);
    if (ling.session().position() != position) {
      throw std::logic_error("Ling-3.2-air component state position differs");
    }
    ling.set_position(position);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_name_,
        .state_abi = std::string(kStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .supports_vision = vision_ != nullptr,
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                // Drafts (MTP, prompt lookup) only with --speculative mtp.
                .multi_token_decode = use_mtp_,
                .batched_multi_token_decode = false,
                .batched_multi_token_decode_max_width = 1,
                .prefix_reuse = true,
                .in_pass_checkpoint = false,
                .max_in_pass_checkpoints = 0,
            },
        .sampling_defaults = SamplingDefaults(),
        .scheduling = {.pass_tokens = Session::kPrefillMax,
                       .max_layer_groups = 1,
                       .max_yield_decode_width = 1},
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    return {
        .resident_weights_bytes = static_cast<std::size_t>(
            model_->weight_bytes() +
            (vision_ ? vision_->ResidentBytes() : 0)),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = std::nullopt,
        .temporary_scratch_bytes = std::nullopt,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = CacheCeilingBytes(),
        .requires_device_runtime_lock = true,
        .prompt_state_bytes_per_token = std::nullopt,
        .prompt_admission_budget_bytes = std::nullopt,
        .prompt_admission_available_bytes = {},
        .demand_mapped_state_bytes = std::nullopt,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        static_cast<std::uint32_t>(model_->config().n_vocab),
        [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              DecodeToken(static_cast<std::int32_t>(id)),
              IsStopToken(static_cast<std::int32_t>(id))};
        });
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return model_->config().n_vocab;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return RunnerTokens(model_->tokenizer().EncodeWithSpecials(text));
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    if (HasImages(request)) {
      return RunnerTokens(PrepareImages(request)->tokens);
    }
    std::vector<ContentSpan> spans;
    const std::string rendered = RenderChat(request, nullptr, &spans);
    auto tokens =
        RunnerTokens(model_->tokenizer().EncodeWithSpecials(rendered, spans));
    if (tokens.empty()) return std::nullopt;
    return tokens;
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    return RenderChat(request);
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    if (!request.messages.empty() &&
        request.messages.back().role == ext::ChatRole::kAssistant) {
      return ext::InitialOutputState::kAuto;
    }
    return request.reasoning.enabled.value_or(true)
               ? ext::InitialOutputState::kReasoning
               : ext::InitialOutputState::kContent;
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    if (HasImages(request)) {
      auto prompt = PrepareImages(request);
      TextPreparedPrompt prepared{RunnerTokens(prompt->tokens), nullptr};
      prepared.cache_prefix_tokens = prompt->stable_prefix_tokens;
      prepared.context = std::make_shared<ImageContext>(std::move(prompt));
      return prepared;
    }
    std::vector<ContentSpan> spans;
    std::size_t stable = 0;
    const std::string rendered = RenderChat(request, nullptr, &spans, &stable);
    auto tokens =
        RunnerTokens(model_->tokenizer().EncodeWithSpecials(rendered, spans));
    if (tokens.empty()) return std::nullopt;
    TextPreparedPrompt prepared{std::move(tokens), nullptr};
    prepared.cache_prefix_tokens = model_->tokenizer().TokensBefore(
        rendered, stable, prepared.tokens.size(), spans);
    return prepared;
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    if (HasImages(request)) {
      // Counting reports a prompt longer than the context too (generation
      // rejects it) and holds no prepared image beyond the bounded cache.
      RequireVision();
      return CountImagePromptTokens(model_->tokenizer(), request,
                                    &image_cache_);
    }
    return TextModelRunner::CountPromptTokens(request);
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& ling = RequireState(state);
    if (!context) {
      ling.set_images(nullptr);
      return;
    }
    const auto* image = dynamic_cast<const ImageContext*>(context.get());
    if (image == nullptr || !vision_) {
      throw std::invalid_argument("invalid Ling-3.2-air prompt context");
    }
    if (ling.images() && ling.images()->prompt() == image->prompt.get()) {
      return;
    }
    ling.set_images(std::make_shared<ImageSource>(image->prompt, *vision_));
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const std::int32_t t : EngineTokens(tokens)) text += DecodeToken(t);
    return text;
  }

  void PreparePrefixReuse(TextRunnerState& state,
                          std::span<const TextRunnerToken> prefix)
      const override {
    auto& ling = RequireState(state);
    if (ling.position() != prefix.size()) {
      throw std::logic_error(
          "Ling-3.2-air reused prefix does not match checkpoint");
    }
    ling.lookup().BeginRequest();
    ling.ResetSpecState();
  }

  [[nodiscard]] static std::size_t StepTokens(
      const Ling32TextRunnerState& ling, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) {
    // Cap each Prefill() call to one Session::kPrefillMax pass so Gufo's
    // scheduler observes progress, checks cancellation, and resets its stall
    // watchdog between 4096-token chunks on long uncached prefills.
    std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, Session::kPrefillMax});
    if (const auto& images = ling.images()) {
      for (const auto& span : images->Spans()) {
        const std::size_t end = offset + consumed;
        if (end > span.first && end < span.End()) {
          consumed = (span.first > offset ? span.first : span.End()) - offset;
        }
      }
    }
    return consumed;
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& ling = RequireState(state);
    if (offset != ling.position() || offset != ling.session().position()) {
      throw std::logic_error(
          "Ling-3.2-air prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("Ling-3.2-air prefill has no remaining input");
    }
    const std::size_t consumed =
        StepTokens(ling, prompt, offset, max_input_tokens);
    const auto tokens = EngineTokens(prompt.subspan(offset, consumed));
    ling.lookup().BeginRequest();
    ling.ResetSpecState();
    std::string error;
    if (!ling.session().Prompt(tokens, &error)) {
      throw std::runtime_error("Ling-3.2-air prefill failed: " + error);
    }
    ling.set_position(offset + consumed);
    return {.consumed_tokens = consumed,
            .decode_ready = (offset + consumed == prompt.size())};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& ling = RequireState(state);
    if (ling.position() >= max_context_) return Stop();
    return Select(ling, sampler);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& ling = RequireState(state);
    if (ling.position() >= max_context_) return Stop();
    return Select(ling, sampler);
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& ling = RequireState(state);
    const std::int32_t tok = EngineTokens(std::span(&token, 1)).front();
    std::string error;
    if (!ling.session().Step(tok, &error)) {
      throw std::runtime_error("Ling-3.2-air decode failed: " + error);
    }
    ling.set_position(ling.position() + 1);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& ling = RequireState(state);
    Session& session = ling.session();
    TextDecodeStep step;
    if (max_tokens == 0) return step;
    if (ling.position() >= max_context_) {
      step.stop = true;
      return step;
    }

    sampling::SamplerState work = sampler;
    TextDecodeSelection anchor = Select(ling, work);
    const std::size_t room = std::min<std::size_t>(
        {max_tokens - 1, max_context_ - ling.position() - 1,
         Session::kVerifyMax - 1});

    std::vector<std::int32_t> proposals;
    lookup::PromptLookup<std::int32_t>::Match copy{};
    const auto& policy = GetMtpDraftPolicy();
    if (!anchor.stop && room > 0 && use_mtp_) {
      if (!ling.LookupPaused()) {
        copy = Copy(ling, static_cast<std::int32_t>(anchor.token), work, room,
                    &proposals);
      }
      if (proposals.empty() && mtp_drafts_ > 0 && model_->has_mtp()) {
        std::string error;
        std::uint32_t target = mtp_drafts_;
        if (policy.adaptive) {
          const std::uint32_t max_k = std::min<std::uint32_t>(
              policy.max_k_override > 0 ? policy.max_k_override : mtp_drafts_,
              Session::kVerifyMax - 1);
          const std::uint32_t streak = ling.mtp_streak();
          if (streak >= 2u) {
            target = max_k;
          } else if (streak >= 1u) {
            target = std::min<std::uint32_t>(max_k, 3u);
          } else {
            target = std::min<std::uint32_t>(max_k, 2u);
          }
        }
        const std::uint32_t want =
            static_cast<std::uint32_t>(std::min<std::size_t>(target, room));
        if (!session.DraftMtp(static_cast<std::int32_t>(anchor.token), want,
                              &proposals, &error, policy.conf_floor)) {
          throw std::runtime_error("Ling-3.2-air MTP draft failed: " + error);
        }
      }
    }

    if (anchor.stop || proposals.empty()) {
      step.stop = anchor.stop;
      if (anchor.stop) {
        step.terminal_logprobs = std::move(anchor.logprobs);
      } else {
        const auto tok = static_cast<std::int32_t>(anchor.token);
        step.selections.push_back(std::move(anchor));
        std::string error;
        if (!session.Step(tok, &error)) {
          throw std::runtime_error("Ling-3.2-air decode failed: " + error);
        }
        ling.set_position(session.position());
      }
      sampler.CopyDrawStateFrom(work);
      return step;
    }

    const auto anchor_tok = static_cast<std::int32_t>(anchor.token);
    work.Accept(anchor.token);
    step.selections.push_back(std::move(anchor));

    std::vector<std::int32_t> verify_tokens;
    verify_tokens.reserve(1 + proposals.size());
    verify_tokens.push_back(anchor_tok);
    verify_tokens.insert(verify_tokens.end(), proposals.begin(),
                         proposals.end());

    std::string error;
    if (!session.VerifyTokens(verify_tokens, &error)) {
      throw std::runtime_error("Ling-3.2-air verify failed: " + error);
    }

    std::uint32_t kept = 1;
    for (std::uint32_t i = 0; i < proposals.size(); ++i) {
      const auto logits = session.PassLogits(i);
      const auto token = static_cast<std::int32_t>(work.Sample(logits));
      if (token != proposals[i]) {
        work.DeferSample(static_cast<sampling::TokenId>(token));
        break;
      }
      auto logprobs = sampling::CollectLogprobs(
          logits, static_cast<TextRunnerToken>(token),
          sampler.config().logprobs);
      if (ling.stop_at_eos() && IsStopToken(token)) {
        step.stop = true;
        step.terminal_logprobs = std::move(logprobs);
        break;
      }
      work.Accept(static_cast<sampling::TokenId>(token));
      ++kept;
      step.selections.push_back({.stop = false,
                                 .token = static_cast<TextRunnerToken>(token),
                                 .piece = DecodeToken(token),
                                 .logprobs = std::move(logprobs)});
    }

    if (!session.Keep(kept, &error)) {
      throw std::runtime_error("Ling-3.2-air Keep failed: " + error);
    }
    ling.set_position(session.position());
    if (copy.length != 0) {
      ling.lookup().Observe(copy.start, proposals.size(), kept - 1);
      ling.ObserveLookup(proposals.size(), kept - 1, policy.lookup_pause_thr,
                         policy.lookup_pause_rounds);
    } else {
      ling.ObserveMtp(proposals.size(), kept - 1);
    }
    sampler.CopyDrawStateFrom(work);
    step.draft_rounds = 1;
    step.draft_tokens = proposals.size();
    step.draft_accepted_tokens = kept - 1;
    return step;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireState(state).position();
  }

 private:
  [[nodiscard]] std::string DecodeToken(std::int32_t token) const {
    return model_->tokenizer().Decode(token);
  }

  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept {
    return token == eos_id_ || (eot_id_ >= 0 && token == eot_id_);
  }

  static TextDecodeSelection Stop() {
    TextDecodeSelection selection;
    selection.stop = true;
    return selection;
  }

  lookup::PromptLookup<std::int32_t>::Match Copy(
      Ling32TextRunnerState& ling, std::int32_t anchor,
      const sampling::SamplerState& sampler, std::size_t cap,
      std::vector<std::int32_t>* copies) const {
    using Lookup = lookup::PromptLookup<std::int32_t>;
    Lookup& lk = ling.lookup();
    const std::vector<std::int32_t>& committed = ling.session().History();
    if (!lk.Step(committed.size())) return {};
    const bool sampled = !sampler.config().can_use_unmodified_argmax();
    cap = std::min<std::size_t>(cap, Session::kVerifyMax - 1);
    lk.Extend(committed, sampled);
    std::size_t agreed = 0;
    const auto match = lk.Find(
        committed, std::span<const std::int32_t>(&anchor, 1),
        sampled ? Lookup::kSampledMinMatch : Lookup::kMinMatch, false, &agreed);
    if (match.length == 0) return {};
    while (copies->size() < std::min(cap, agreed)) {
      const std::int32_t token = committed[match.start + copies->size()];
      copies->push_back(token);
      if (IsStopToken(token)) break;
    }
    return copies->empty() ? Lookup::Match{} : match;
  }

  TextDecodeSelection Select(Ling32TextRunnerState& ling,
                             sampling::SamplerState& sampler) const {
    const auto& logits = ling.session().LastLogits();
    if (logits.size() != model_->config().n_vocab) {
      throw std::runtime_error("Ling-3.2-air token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    const bool stop = ling.stop_at_eos() && IsStopToken(token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : DecodeToken(token),
            .logprobs = sampling::CollectLogprobs(
                logits, static_cast<TextRunnerToken>(token),
                sampler.config().logprobs)};
  }

  [[nodiscard]] static bool HasImages(const ChatRequest& request) noexcept {
    return std::ranges::any_of(
        request.messages, [](const auto& m) { return !m.images.empty(); });
  }

  void RequireVision() const {
    if (!vision_) {
      throw std::invalid_argument(
          "Ling-3.2-air vision requires an mmproj GGUF (--mmproj)");
    }
  }

  [[nodiscard]] std::shared_ptr<const ImagePrompt> PrepareImages(
      const ChatRequest& request) const {
    RequireVision();
    return std::make_shared<ImagePrompt>(
        PrepareImagePrompt(model_->tokenizer(), request, vision_->Identity(),
                           max_context_, &image_cache_));
  }

  std::shared_ptr<Model> model_;
  std::shared_ptr<VisionEncoder> vision_;
  mutable ImageCache image_cache_;
  std::string model_name_;
  std::uint32_t max_context_;
  std::size_t sessions_;
  bool use_mtp_;
  std::uint32_t mtp_drafts_;
  std::int32_t eos_id_;
  std::int32_t eot_id_;
  cache::Identity component_identity_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateLing32TextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const auto set_error = [&](std::string msg) {
    if (error != nullptr) *error = std::move(msg);
  };
  if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled &&
      options.speculative.backend != ext::TextSpeculativeBackend::kMtp) {
    set_error(
        "Ling-3.2-air uses its embedded MTP layer (blk.42): pass "
        "--speculative mtp");
    return nullptr;
  }
  if (options.session_count == 0) {
    set_error("HTTP session count must be at least one");
    return nullptr;
  }

  std::int64_t mtp_drafts_opt = kDefaultMtpDrafts;
  if (const auto* val = ext::FindOption<std::int64_t>(
          options.provider_options, "--mtp-drafts")) {
    mtp_drafts_opt = *val;
  }
  if (mtp_drafts_opt < 1 ||
      mtp_drafts_opt >= static_cast<std::int64_t>(Session::kVerifyMax)) {
    set_error("--mtp-drafts must be 1 to 7");
    return nullptr;
  }

  std::shared_ptr<const core::GgufReader> reader = options.reader;
  if (!reader) {
    std::string load_error;
    auto owner = core::GgufReader::OpenFile(options.model_path, &load_error);
    if (!owner) {
      set_error("Failed to open GGUF: " + load_error);
      return nullptr;
    }
    reader = std::shared_ptr<const core::GgufReader>(std::move(owner));
  }

  std::string load_error;
  std::unique_ptr<Model> loaded = Model::Load(options.model_path, &load_error);
  if (!loaded) {
    set_error("Failed to load Ling-3.2-air: " + load_error);
    return nullptr;
  }
  std::shared_ptr<Model> model(std::move(loaded));

  const bool use_mtp =
      options.speculative.backend == ext::TextSpeculativeBackend::kMtp;
  if (use_mtp && !model->has_mtp()) {
    set_error(
        "Ling-3.2-air: --speculative mtp requested, but GGUF has no blk.42 "
        "MTP weights");
    return nullptr;
  }

  std::uint32_t max_context = options.max_context;
  if (max_context == 0) {
    max_context = std::min<std::uint32_t>(model->config().context_length,
                                          kDefaultContext);
  }
  if (max_context < 2 || max_context > model->config().context_length) {
    set_error("Ling-3.2-air context out of range");
    return nullptr;
  }

  // Vision sidecar: --mmproj, else a unique mmproj*.gguf beside the model.
  std::string vision_path = options.vision_model_path;
  if (vision_path.empty()) {
    std::error_code ec;
    std::vector<std::filesystem::path> found;
    const auto dir = std::filesystem::path(options.model_path).parent_path();
    for (const auto& entry :
         std::filesystem::directory_iterator(dir.empty() ? "." : dir, ec)) {
      const auto fname = entry.path().filename().string();
      if (fname.starts_with("mmproj") && entry.path().extension() == ".gguf") {
        found.push_back(entry.path());
      }
    }
    if (found.size() == 1) vision_path = found.front().string();
  }
  std::shared_ptr<VisionEncoder> vision;
  if (!vision_path.empty()) {
    std::unique_ptr<VisionEncoder> loaded_vision = VisionEncoder::Load(
        vision_path, model->config().d_model, nullptr, &load_error);
    if (!loaded_vision) {
      set_error("Failed to load Ling-3.2-air vision sidecar: " + load_error);
      return nullptr;
    }
    vision = std::move(loaded_vision);
    server::Logger::Info(
        "loader", "event=ling32air_vision_loaded resident_bytes=" +
                      std::to_string(vision->ResidentBytes()) +
                      " path=" + vision_path);
  }

  std::string model_fingerprint = options.disk_cache.model_artifact_fingerprint;
  try {
    if (!options.disk_cache.directory.empty() && model_fingerprint.empty()) {
      model_fingerprint = core::GgufIdentityHex(*reader);
    }
    const std::string name(
        reader->GetMetadataString("general.name").value_or("Ling 3.2 Air"));
    server::Logger::Info(
        "loader",
        "event=ling32air_loaded resident_bytes=" +
            std::to_string(model->weight_bytes()) +
            " context=" + std::to_string(max_context) +
            " mtp=" + (use_mtp ? "on" : "off") +
            " mtp_drafts=" + std::to_string(use_mtp ? mtp_drafts_opt : 0) +
            " vision=" + (vision ? "on" : "off"));
    return std::make_shared<Ling32TextRunner>(
        std::move(model), name, max_context, std::move(model_fingerprint),
        options.session_count, use_mtp,
        static_cast<std::uint32_t>(mtp_drafts_opt), std::move(vision));
  } catch (const std::exception& e) {
    set_error(std::string("Ling-3.2-air runner init failed: ") + e.what());
    return nullptr;
  }
}

}  // namespace gufo::models::ling32_air
