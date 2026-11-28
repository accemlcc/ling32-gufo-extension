#!/usr/bin/env python3
"""Captures tokenization, top-k logprobs, greedy completions and baseline speed
from a running llama-server oracle (Ling-3.2-air Q4_K_M).

    capture_oracle.py http://127.0.0.1:18123 OUT.json
"""
import json
import sys
import urllib.request


def post(base, path, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


TOKENIZE_CASES = [
    ("english", "The capital of France is", False),
    ("numbers", "Order #1234567890: 3.14159265 + 42 = 45.14159265!", False),
    ("unicode_nfc", "Umlauts: äöü ÄÖÜ ß — decomposed: u\u0308 a\u0308 o\u0308", False),
    ("cjk_kana", "東京と大阪、こんにちは世界！カタカナテスト12345。", False),
    ("code_json", 'def f(x: int) -> dict:\n    return {"k": [1, 2, 3], "ok": True}\n', False),
    ("whitespace", "a  b\t\tc\n\n\nd   e\r\nf", False),
    (
        "chat_specials",
        "<role>SYSTEM</role>You are terse.\ndetailed thinking off<|role_end|>"
        "<role>HUMAN</role>What is 2+2?<|role_end|><role>ASSISTANT</role>\n<think></think>",
        True,
    ),
]

PROMPTS = [
    ("capital", "The capital of France is", 32),
    (
        "chat_math",
        "<role>SYSTEM</role>detailed thinking off<|role_end|>"
        "<role>HUMAN</role>What is the capital of France? Answer in one sentence.<|role_end|>"
        "<role>ASSISTANT</role>\n<think></think>",
        48,
    ),
    (
        "long_repeat",
        "In a small coastal town, the lighthouse keeper logged every passing vessel "
        "by its tonnage, flag, and lantern signal. " * 25
        + "At midnight the keeper closed the ledger and noted that the sea was",
        32,
    ),
]


def main():
    base = sys.argv[1].rstrip("/")
    out_path = sys.argv[2]

    tok_results = []
    for name, text, parse_special in TOKENIZE_CASES:
        r = post(
            base,
            "/tokenize",
            {"content": text, "add_special": False, "parse_special": parse_special},
        )
        tok_results.append(
            {
                "name": name,
                "text": text,
                "parse_special": parse_special,
                "tokens": r["tokens"],
            }
        )

    prompt_results = []
    for name, text, n_predict in PROMPTS:
        parse_special = "<role>" in text
        tokens = post(
            base,
            "/tokenize",
            {"content": text, "add_special": False, "parse_special": parse_special},
        )["tokens"]
        # First: 1 token with n_probs=10 for exact frontier distribution
        probe = post(
            base,
            "/completion",
            {
                "prompt": tokens,
                "n_predict": 1,
                "temperature": 0.0,
                "n_probs": 10,
                "post_sampling_probs": False,
                "cache_prompt": False,
            },
        )
        # Second: greedy continuation + timing
        cont = post(
            base,
            "/completion",
            {
                "prompt": tokens,
                "n_predict": n_predict,
                "temperature": 0.0,
                "cache_prompt": False,
            },
        )
        top_probs = []
        if probe.get("completion_probabilities"):
            top_probs = probe["completion_probabilities"][0].get("top_probs", [])
            if not top_probs:
                top_probs = probe["completion_probabilities"][0].get("probs", [])
        prompt_results.append(
            {
                "name": name,
                "tokens": tokens,
                "n_prompt": len(tokens),
                "first_top_probs": top_probs,
                "greedy_content": cont.get("content", ""),
                "greedy_tokens": cont.get("tokens", []),
                "timings": cont.get("timings", {}),
            }
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"tokenize": tok_results, "prompts": prompt_results},
            f,
            ensure_ascii=False,
            indent=2,
        )
        f.write("\n")
    print(f"Wrote oracle baseline to {out_path}")
    for p in prompt_results:
        t = p["timings"]
        print(
            f"  {p['name']} ({p['n_prompt']} tok): "
            f"pp={t.get('prompt_per_second', 0):.1f} tok/s, "
            f"tg={t.get('predicted_per_second', 0):.1f} tok/s | "
            f"reply={p['greedy_content'][:60]!r}"
        )


if __name__ == "__main__":
    main()
