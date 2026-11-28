#!/usr/bin/env python3
"""End-to-end serving smoke test for Ling-3.2-air on `gufo serve llm`.

Checks:
1. /v1/models exposes Ling 3.2 Air
2. Non-thinking chat completion (greedy factual check)
3. Thinking-enabled streaming chat completion (reasoning_content + content)
4. Native tool call parsing (`ling32air` tool dialect)
5. Multi-turn prefix continuation & component cache hit (KDA + MLA state restore)
"""

import json
import sys
import urllib.request


def post_json(url, payload, stream=False):
  req = urllib.request.Request(
      url,
      data=json.dumps(payload).encode("utf-8"),
      headers={"Content-Type": "application/json"},
      method="POST",
  )
  resp = urllib.request.urlopen(req, timeout=180)
  if not stream:
    return json.loads(resp.read().decode("utf-8"))
  events = []
  for raw in resp:
    line = raw.decode("utf-8").strip()
    if line.startswith("data: "):
      data = line[6:]
      if data == "[DONE]":
        break
      events.append(json.loads(data))
  return events


def get_json(url):
  with urllib.request.urlopen(url, timeout=30) as resp:
    return json.loads(resp.read().decode("utf-8"))


def main():
  base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"

  # 1. Models endpoint
  models = get_json(f"{base}/v1/models")
  model_ids = [m["id"] for m in models.get("data", [])]
  print(f"[1/5] /v1/models: {model_ids}")
  assert model_ids, "No models returned"
  model_id = model_ids[0]

  # 2. Direct non-thinking factual chat
  r2 = post_json(
      f"{base}/v1/chat/completions",
      {
          "model": model_id,
          "messages": [
              {"role": "system", "content": "Be concise."},
              {
                  "role": "user",
                  "content": "What is the capital of France? Answer in one sentence.",
              },
          ],
          "temperature": 0.0,
          "max_tokens": 32,
          "chat_template_kwargs": {"enable_thinking": False},
      },
  )
  msg2 = r2["choices"][0]["message"]
  print(f"[2/5] non-thinking chat: content={msg2.get('content')!r} usage={r2.get('usage')}")
  assert "Paris" in (msg2.get("content") or ""), f"Expected Paris, got {msg2}"

  # 3. Streaming with thinking enabled
  events = post_json(
      f"{base}/v1/chat/completions",
      {
          "model": model_id,
          "messages": [
              {"role": "user", "content": "What is 17 * 19? Give just the number at the end."}
          ],
          "temperature": 0.0,
          "max_tokens": 256,
          "stream": True,
      },
      stream=True,
  )
  reasoning = "".join(
      e["choices"][0]["delta"].get("reasoning_content") or ""
      for e in events
      if e.get("choices")
  )
  content = "".join(
      e["choices"][0]["delta"].get("content") or ""
      for e in events
      if e.get("choices")
  )
  print(
      f"[3/5] streaming think: reasoning_len={len(reasoning)} content={content!r}"
  )
  assert len(reasoning) > 0, "Expected non-empty reasoning_content"
  assert "323" in (content + reasoning), f"Expected 323, got {content!r}"

  # 4. Tool calling
  r4 = post_json(
      f"{base}/v1/chat/completions",
      {
          "model": model_id,
          "messages": [
              {
                  "role": "user",
                  "content": "Check the current weather in Zurich in celsius using the get_weather tool.",
              }
          ],
          "tools": [
              {
                  "type": "function",
                  "function": {
                      "name": "get_weather",
                      "description": "Get current weather for a city.",
                      "parameters": {
                          "type": "object",
                          "properties": {
                              "city": {"type": "string"},
                              "unit": {
                                  "type": "string",
                                  "enum": ["celsius", "fahrenheit"],
                              },
                          },
                          "required": ["city"],
                      },
                  },
              }
          ],
          "temperature": 0.0,
          "max_tokens": 128,
          "chat_template_kwargs": {"enable_thinking": False},
      },
  )
  msg4 = r4["choices"][0]["message"]
  tcs = msg4.get("tool_calls") or []
  print(f"[4/5] tool_call: tool_calls={tcs} finish={r4['choices'][0].get('finish_reason')}")
  assert len(tcs) >= 1, f"Expected tool_calls, got {msg4}"
  assert tcs[0]["function"]["name"] == "get_weather"
  args = json.loads(tcs[0]["function"]["arguments"])
  assert "Zurich" in args.get("city", "") or "Zürich" in args.get("city", "")

  # 5. Multi-turn prefix continuation & cache hit
  sys_prompt = (
      "You are a precise ledger assistant. Remember every detail in this "
      "conversation accurately. Reference code: LING32-ALPHA-9941. "
      + ("All measurements are recorded in metric units. " * 20)
  )
  turn1_msgs = [
      {"role": "system", "content": sys_prompt},
      {"role": "user", "content": "Remember that my favorite number is 4271. Reply with OK."},
  ]
  r5a = post_json(
      f"{base}/v1/chat/completions",
      {
          "model": model_id,
          "messages": turn1_msgs,
          "temperature": 0.0,
          "max_tokens": 16,
          "chat_template_kwargs": {"enable_thinking": False},
      },
  )
  reply1 = r5a["choices"][0]["message"]["content"]
  turn2_msgs = turn1_msgs + [
      {"role": "assistant", "content": reply1},
      {"role": "user", "content": "What was my favorite number and the reference code?"},
  ]
  r5b = post_json(
      f"{base}/v1/chat/completions",
      {
          "model": model_id,
          "messages": turn2_msgs,
          "temperature": 0.0,
          "max_tokens": 64,
          "chat_template_kwargs": {"enable_thinking": False},
      },
  )
  reply2 = r5b["choices"][0]["message"]["content"]
  usage2 = r5b.get("usage", {})
  cached = (usage2.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
  print(f"[5/5] multi-turn cache: cached_tokens={cached} reply2={reply2!r} usage={usage2}")
  assert cached > 0, f"Expected component cache hit (cached_tokens > 0), got {usage2}"
  assert "4271" in reply2 and "LING32-ALPHA-9941" in reply2, f"Cache recall failed: {reply2!r}"

  print("\nALL 5 SERVING SMOKE CHECKS PASSED!")


if __name__ == "__main__":
  main()
