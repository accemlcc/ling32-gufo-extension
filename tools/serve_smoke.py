#!/usr/bin/env python3
"""End-to-end serving smoke test for Ling-3.2-air on `gufo serve llm`.

Checks:
1. /v1/models exposes Ling 3.2 Air
2. Non-thinking chat completion (greedy factual check)
3. Thinking-enabled streaming chat completion (reasoning_content + content)
4. Native tool call parsing (`ling32air` tool dialect)
5. Multi-turn prefix continuation & component cache hit (KDA + MLA state restore)
6. Multimodal Vision (ling3vl + 3D M-RoPE): red square left, blue circle right
7. Multi-turn multimodal prefix cache hit (ImageCache + rope_offset persistence)
"""

import base64
import json
import struct
import sys
import urllib.request
import zlib


def make_shapes_png(width=384, height=256):
  """Generate a crisp RGB PNG: white canvas, red square left, blue circle right."""
  raw = bytearray()
  cx, cy, r2 = int(width * 0.72), height // 2, (height // 3) ** 2
  sq_x0, sq_x1 = int(width * 0.12), int(width * 0.42)
  sq_y0, sq_y1 = int(height * 0.22), int(height * 0.78)
  for y in range(height):
    raw.append(0)  # filter type None
    for x in range(width):
      if sq_x0 <= x <= sq_x1 and sq_y0 <= y <= sq_y1:
        raw.extend((230, 20, 20))  # bright red square
      elif (x - cx) ** 2 + (y - cy) ** 2 <= r2:
        raw.extend((20, 60, 235))  # bright blue circle
      else:
        raw.extend((250, 250, 250))  # white background

  def chunk(tag, data):
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )

  ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
  return (
      b"\x89PNG\r\n\x1a\n"
      + chunk(b"IHDR", ihdr)
      + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
      + chunk(b"IEND", b"")
  )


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
  print(f"[1/7] /v1/models: {model_ids}")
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
  print(f"[2/7] non-thinking chat: content={msg2.get('content')!r} usage={r2.get('usage')}")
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
      f"[3/7] streaming think: reasoning_len={len(reasoning)} content={content!r}"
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
  print(f"[4/7] tool_call: tool_calls={tcs} finish={r4['choices'][0].get('finish_reason')}")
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
  print(f"[5/7] multi-turn cache: cached_tokens={cached} reply2={reply2!r} usage={usage2}")
  assert cached > 0, f"Expected component cache hit (cached_tokens > 0), got {usage2}"
  assert "4271" in reply2 and "LING32-ALPHA-9941" in reply2, f"Cache recall failed: {reply2!r}"

  # 6. Multimodal Vision (red square left, blue circle right)
  img_b64 = base64.b64encode(make_shapes_png()).decode("ascii")
  img_url = f"data:image/png;base64,{img_b64}"
  v_turn1 = [
      {
          "role": "user",
          "content": [
              {"type": "image_url", "image_url": {"url": img_url}},
              {
                  "type": "text",
                  "text": "What two colored shapes are in this image, and which one is on the left vs right? Answer concisely.",
              },
          ],
      }
  ]
  r6 = post_json(
      f"{base}/v1/chat/completions",
      {
          "model": model_id,
          "messages": v_turn1,
          "temperature": 0.0,
          "max_tokens": 64,
          "chat_template_kwargs": {"enable_thinking": False},
      },
  )
  v_reply1 = r6["choices"][0]["message"]["content"] or ""
  print(f"[6/7] vision turn1: content={v_reply1!r} usage={r6.get('usage')}")
  low1 = v_reply1.lower()
  assert "red" in low1 and "blue" in low1, f"Expected red & blue, got {v_reply1!r}"
  assert ("square" in low1 or "rectangle" in low1) and "circle" in low1, (
      f"Expected square & circle, got {v_reply1!r}"
  )

  # 7. Multi-turn multimodal prefix cache reuse (rope_offset persistence)
  v_turn2 = v_turn1 + [
      {"role": "assistant", "content": v_reply1},
      {
          "role": "user",
          "content": "Which color is the shape on the right side? Answer in one word.",
      },
  ]
  r7 = post_json(
      f"{base}/v1/chat/completions",
      {
          "model": model_id,
          "messages": v_turn2,
          "temperature": 0.0,
          "max_tokens": 24,
          "chat_template_kwargs": {"enable_thinking": False},
      },
  )
  v_reply2 = r7["choices"][0]["message"]["content"] or ""
  v_usage2 = r7.get("usage", {})
  v_cached = (v_usage2.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
  print(
      f"[7/7] vision multi-turn cache: cached_tokens={v_cached} reply2={v_reply2!r} usage={v_usage2}"
  )
  assert v_cached > 0, f"Expected vision prefix cache hit, got {v_usage2}"
  assert "blue" in v_reply2.lower(), f"Expected blue, got {v_reply2!r}"

  print("\nALL 7 SERVING SMOKE CHECKS PASSED!")


if __name__ == "__main__":
  main()
