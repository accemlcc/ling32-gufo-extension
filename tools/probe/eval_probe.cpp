// End-to-end AR evaluation and oracle verification probe for Ling-3.2-air.
// Usage:
//   ling32_eval_probe <model.gguf> --oracle <oracle_baseline.json>
//   ling32_eval_probe <model.gguf> --prompt "The capital of France is" [--max-tokens 32]

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "runtime/ling32_runtime.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double SecondsSince(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::int32_t Argmax(const std::vector<float>& logits) {
  std::int32_t best = 0;
  float best_v = logits.empty() ? 0.0f : logits[0];
  for (std::size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > best_v) {
      best_v = logits[i];
      best = static_cast<std::int32_t>(i);
    }
  }
  return best;
}

int RunOracle(gufo::models::ling32_air::Model& model,
              const std::string& oracle_path, std::uint32_t mtp_drafts) {
  std::ifstream in(oracle_path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "Failed to open oracle file: %s\n",
                 oracle_path.c_str());
    return 1;
  }
  const std::string raw((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
  if (raw.empty()) {
    std::fprintf(stderr, "Empty oracle file: %s\n", oracle_path.c_str());
    return 1;
  }
  const auto doc = gufo::json::parse(raw);

  std::string err;
  std::uint32_t max_ctx = 4096;
  auto session = gufo::models::ling32_air::Session::Create(
      model, max_ctx, &err, mtp_drafts > 0);
  if (!session) {
    std::fprintf(stderr, "Session::Create failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("Session state allocated: %.1f MiB (max_ctx=%u, mtp_drafts=%u)\n",
              static_cast<double>(session->state_bytes()) / (1024.0 * 1024.0),
              max_ctx, mtp_drafts);

  const auto* prompts = doc.find("prompts");
  if (!prompts) {
    std::fprintf(stderr, "Oracle JSON missing 'prompts'\n");
    return 1;
  }
  int exact_matches = 0;
  int total = 0;
  std::vector<float> logits;

  for (const auto& item : prompts->items()) {
    ++total;
    const std::string name = item.member_str("name");
    const std::string oracle_reply = item.member_str("greedy_content");
    std::size_t max_tokens = 32;
    if (const auto* timings = item.find("timings")) {
      if (const auto* pn = timings->find("predicted_n")) {
        max_tokens = std::max<std::size_t>(pn->as_size(), 1);
      }
    }

    std::vector<std::int32_t> prompt_tokens;
    for (const auto& t : item.find("tokens")->items()) {
      prompt_tokens.push_back(static_cast<std::int32_t>(t.as_size()));
    }

    if (!session->Reset(&err)) {
      std::fprintf(stderr, "Session::Reset failed: %s\n", err.c_str());
      return 1;
    }

    const auto t_pp0 = Clock::now();
    if (!session->Evaluate(prompt_tokens, &logits, &err)) {
      std::fprintf(stderr, "Evaluate(%s) failed: %s\n", name.c_str(),
                   err.c_str());
      return 1;
    }
    const double pp_s = SecondsSince(t_pp0);
    std::int32_t next_tok = Argmax(logits);

    std::vector<std::int32_t> generated;
    generated.reserve(max_tokens);
    generated.push_back(next_tok);

    const std::int32_t eos = model.tokenizer().eos();
    std::size_t rounds = 0, drafted_tot = 0, accepted_tot = 0;
    const auto t_tg0 = Clock::now();
    if (mtp_drafts == 0 || !model.has_mtp()) {
      for (std::size_t step = 1; step < max_tokens; ++step) {
        if (next_tok == eos) break;
        if (!session->Step(next_tok, &logits, &next_tok, &err)) {
          std::fprintf(stderr, "Step(%s) failed: %s\n", name.c_str(),
                       err.c_str());
          return 1;
        }
        generated.push_back(next_tok);
      }
    } else {
      std::vector<std::int32_t> drafts;
      std::vector<std::int32_t> verify_buf;
      while (generated.size() < max_tokens && next_tok != eos) {
        ++rounds;
        const std::uint32_t room = static_cast<std::uint32_t>(
            std::min<std::size_t>(mtp_drafts, max_tokens - generated.size()));
        drafts.clear();
        if (room > 0) {
          if (!session->DraftMtp(next_tok, room, &drafts, &err)) {
            std::fprintf(stderr, "DraftMtp(%s) failed: %s\n", name.c_str(),
                         err.c_str());
            return 1;
          }
        }
        verify_buf.clear();
        verify_buf.push_back(next_tok);
        verify_buf.insert(verify_buf.end(), drafts.begin(), drafts.end());
        if (!session->VerifyTokens(verify_buf, &err)) {
          std::fprintf(stderr, "VerifyTokens(%s) failed: %s\n", name.c_str(),
                       err.c_str());
          return 1;
        }
        drafted_tot += drafts.size();
        std::uint32_t kept = 1;
        std::int32_t bonus_tok = eos;
        for (std::uint32_t i = 0; i < drafts.size(); ++i) {
          const auto row = session->PassLogits(i);
          std::int32_t best = 0;
          float bv = row[0];
          for (std::size_t j = 1; j < row.size(); ++j) {
            if (row[j] > bv) {
              bv = row[j];
              best = static_cast<std::int32_t>(j);
            }
          }
          if (best == drafts[i]) {
            ++kept;
            ++accepted_tot;
            generated.push_back(best);
            if (best == eos || generated.size() >= max_tokens) {
              bonus_tok = best;
              break;
            }
          } else {
            bonus_tok = best;
            generated.push_back(best);
            break;
          }
        }
        if (kept == verify_buf.size() && generated.size() < max_tokens &&
            generated.back() != eos) {
          const auto row = session->PassLogits(kept - 1);
          std::int32_t best = 0;
          float bv = row[0];
          for (std::size_t j = 1; j < row.size(); ++j) {
            if (row[j] > bv) {
              bv = row[j];
              best = static_cast<std::int32_t>(j);
            }
          }
          bonus_tok = best;
          generated.push_back(best);
        }
        if (!session->Keep(kept, &err)) {
          std::fprintf(stderr, "Keep(%s) failed: %s\n", name.c_str(),
                       err.c_str());
          return 1;
        }
        next_tok = bonus_tok;
      }
    }
    const double tg_s = SecondsSince(t_tg0);
    const std::size_t decode_steps =
        generated.size() > 1 ? generated.size() - 1 : 0;

    std::vector<std::int32_t> printable = generated;
    while (!printable.empty() && printable.back() == eos) printable.pop_back();
    const std::string reply = model.tokenizer().Decode(printable);

    const bool exact = (reply == oracle_reply);
    if (exact) ++exact_matches;

    std::printf(
        "\n[%s] %s | pp=%.1f tok/s (%zu tok in %.3fs) | tg=%.1f tok/s (%zu tok "
        "in %.3fs)",
        name.c_str(), exact ? "EXACT MATCH" : "DIFF",
        static_cast<double>(prompt_tokens.size()) / std::max(pp_s, 1e-6),
        prompt_tokens.size(), pp_s,
        decode_steps > 0 ? static_cast<double>(decode_steps) /
                               std::max(tg_s, 1e-6)
                         : 0.0,
        decode_steps, tg_s);
    if (rounds > 0) {
      std::printf(" | mtp=%zu/%zu (%.1f%%, %.2f tok/rnd)", accepted_tot,
                  drafted_tot,
                  drafted_tot ? 100.0 * accepted_tot / drafted_tot : 0.0,
                  static_cast<double>(decode_steps) / rounds);
    }
    std::printf("\n  gufo  : %s\n", reply.c_str());
    if (!exact) {
      std::printf("  oracle: %s\n", oracle_reply.c_str());
    }
  }

  std::printf("\nSummary: %d/%d exact oracle matches\n", exact_matches, total);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "Usage: %s <model.gguf> [--oracle <file>] [--prompt <text>] "
                 "[--max-tokens N]\n",
                 argv[0]);
    return 2;
  }

  const std::string model_path = argv[1];
  std::string oracle_path;
  std::string prompt;
  std::size_t max_tokens = 32;
  std::uint32_t mtp_drafts = 0;
  float conf_floor = 0.0f;
  bool adaptive = false;

  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--oracle" && i + 1 < argc) {
      oracle_path = argv[++i];
    } else if (arg == "--prompt" && i + 1 < argc) {
      prompt = argv[++i];
    } else if (arg == "--max-tokens" && i + 1 < argc) {
      max_tokens =
          static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (arg == "--mtp") {
      mtp_drafts = 3;
      if (i + 1 < argc && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '9') {
        mtp_drafts = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
      }
    } else if (arg == "--conf-floor" && i + 1 < argc) {
      conf_floor = std::strtof(argv[++i], nullptr);
    } else if (arg == "--adaptive") {
      adaptive = true;
      if (conf_floor == 0.0f) conf_floor = 0.70f;
    }
  }

  const auto t0 = Clock::now();
  std::string err;
  auto model = gufo::models::ling32_air::Model::Load(model_path, &err);
  if (!model) {
    std::fprintf(stderr, "Model::Load failed: %s\n", err.c_str());
    return 1;
  }
  const double load_s = SecondsSince(t0);
  std::printf(
      "Loaded Ling-3.2-air: %.2f GiB weights in %.2fs (layers=%u: %u KDA + %u "
      "MLA, mtp=%s)\n",
      static_cast<double>(model->weight_bytes()) / (1024.0 * 1024.0 * 1024.0),
      load_s, model->config().n_layer, model->config().n_kda_layers,
      model->config().n_mla_layers, model->has_mtp() ? "yes" : "no");

  if (!oracle_path.empty()) {
    return RunOracle(*model, oracle_path, mtp_drafts);
  }

  if (prompt.empty()) prompt = "The capital of France is";
  auto session = gufo::models::ling32_air::Session::Create(
      *model, 4096, &err, mtp_drafts > 0);
  if (!session) {
    std::fprintf(stderr, "Session::Create failed: %s\n", err.c_str());
    return 1;
  }
  const auto toks = model->tokenizer().EncodeWithSpecials(prompt);
  std::vector<float> logits;
  const auto t_pp0 = Clock::now();
  if (!session->Evaluate(toks, &logits, &err)) {
    std::fprintf(stderr, "Evaluate failed: %s\n", err.c_str());
    return 1;
  }
  const double pp_s = SecondsSince(t_pp0);
  std::int32_t next_tok = Argmax(logits);
  std::vector<std::int32_t> out = {next_tok};
  const std::int32_t eos = model->tokenizer().eos();
  std::size_t rounds = 0, drafted_tot = 0, accepted_tot = 0;
  std::uint32_t streak = 0;
  const auto t_tg0 = Clock::now();
  if (mtp_drafts == 0 || !model->has_mtp()) {
    for (std::size_t step = 1; step < max_tokens; ++step) {
      if (next_tok == eos) break;
      if (!session->Step(next_tok, &logits, &next_tok, &err)) {
        std::fprintf(stderr, "Step failed: %s\n", err.c_str());
        return 1;
      }
      out.push_back(next_tok);
    }
  } else {
    std::vector<std::int32_t> drafts;
    std::vector<std::int32_t> verify_buf;
    while (out.size() < max_tokens && next_tok != eos) {
      ++rounds;
      std::uint32_t target = mtp_drafts;
      if (adaptive) {
        if (streak >= 2u) {
          target = mtp_drafts;
        } else if (streak >= 1u) {
          target = std::min<std::uint32_t>(mtp_drafts, 3u);
        } else {
          target = std::min<std::uint32_t>(mtp_drafts, 2u);
        }
      }
      const std::uint32_t room = static_cast<std::uint32_t>(
          std::min<std::size_t>(target, max_tokens - out.size()));
      drafts.clear();
      if (room > 0) {
        if (!session->DraftMtp(next_tok, room, &drafts, &err, conf_floor)) {
          std::fprintf(stderr, "DraftMtp failed: %s\n", err.c_str());
          return 1;
        }
      }
      verify_buf.clear();
      verify_buf.push_back(next_tok);
      verify_buf.insert(verify_buf.end(), drafts.begin(), drafts.end());
      if (!session->VerifyTokens(verify_buf, &err)) {
        std::fprintf(stderr, "VerifyTokens failed: %s\n", err.c_str());
        return 1;
      }
      drafted_tot += drafts.size();
      std::uint32_t kept = 1;
      std::int32_t bonus_tok = eos;
      for (std::uint32_t i = 0; i < drafts.size(); ++i) {
        const auto row = session->PassLogits(i);
        std::int32_t best = 0;
        float bv = row[0];
        for (std::size_t j = 1; j < row.size(); ++j) {
          if (row[j] > bv) {
            bv = row[j];
            best = static_cast<std::int32_t>(j);
          }
        }
        if (best == drafts[i]) {
          ++kept;
          ++accepted_tot;
          out.push_back(best);
          if (best == eos || out.size() >= max_tokens) {
            bonus_tok = best;
            break;
          }
        } else {
          bonus_tok = best;
          out.push_back(best);
          break;
        }
      }
      if (kept == verify_buf.size() && out.size() < max_tokens &&
          out.back() != eos) {
        const auto row = session->PassLogits(kept - 1);
        std::int32_t best = 0;
        float bv = row[0];
        for (std::size_t j = 1; j < row.size(); ++j) {
          if (row[j] > bv) {
            bv = row[j];
            best = static_cast<std::int32_t>(j);
          }
        }
        bonus_tok = best;
        out.push_back(best);
      }
      if (!session->Keep(kept, &err)) {
        std::fprintf(stderr, "Keep failed: %s\n", err.c_str());
        return 1;
      }
      if (!drafts.empty() && kept - 1 == drafts.size()) {
        ++streak;
      } else {
        streak = 0;
      }
      next_tok = bonus_tok;
    }
  }
  const double tg_s = SecondsSince(t_tg0);
  const std::size_t dec = out.size() > 1 ? out.size() - 1 : 0;
  std::printf("pp=%.1f tok/s (%zu tok) | tg=%.1f tok/s (%zu tok in %.3fs)",
              static_cast<double>(toks.size()) / std::max(pp_s, 1e-6),
              toks.size(),
              dec > 0 ? static_cast<double>(dec) / std::max(tg_s, 1e-6) : 0.0,
              dec, tg_s);
  if (rounds > 0) {
    std::printf(" | mtp=%zu/%zu (%.1f%%, %.2f tok/rnd)", accepted_tot,
                drafted_tot,
                drafted_tot ? 100.0 * accepted_tot / drafted_tot : 0.0,
                static_cast<double>(dec) / rounds);
  }
  std::printf("\nOutput: %s\n", model->tokenizer().Decode(out).c_str());
  return 0;
}
