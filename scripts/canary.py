#!/usr/bin/env python3
"""Smoke test: thinking on/off, a tool call, an image and a ~66K-token prompt.

Usage: BASE_URL=http://127.0.0.1:8000/v1 MODEL=qwen4-35b-a3b-nvfp4 [API_KEY=...] python3 scripts/canary.py
"""
import base64
import json
import os
import struct
import sys
import urllib.request
import zlib

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen4-35b-a3b-nvfp4")
API_KEY = os.environ.get("API_KEY", "")
HEADERS = {"Content-Type": "application/json"}
if API_KEY:
    HEADERS["Authorization"] = "Bearer " + API_KEY


def png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def red_image():
    png = b"\x89PNG\r\n\x1a\n"
    png += png_chunk(b"IHDR", struct.pack(">IIBBBBB", 96, 96, 8, 2, 0, 0, 0))
    png += png_chunk(b"IDAT", zlib.compress((b"\0" + b"\xff\0\0" * 96) * 96))
    png += png_chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def chat(content, thinking=False, **extra):
    body = dict(model=MODEL, messages=[dict(role="user", content=content)], temperature=0,
                max_tokens=2048 if thinking else 256,
                chat_template_kwargs=dict(enable_thinking=thinking))
    body.update(extra)
    req = urllib.request.Request(BASE_URL + "/chat/completions", json.dumps(body).encode(), headers=HEADERS)
    with urllib.request.urlopen(req, timeout=900) as resp:
        payload = json.load(resp)
    choice = payload["choices"][0]
    msg = choice["message"]
    return dict(content=msg.get("content") or "",
                reasoning=bool(msg.get("reasoning_content") or msg.get("reasoning")),
                tools=msg.get("tool_calls") or [], usage=payload.get("usage", {}))


number = "What is 17 times 23? Give the answer as a number."
tools = [dict(type="function", function=dict(name="get_weather", description="Look up weather",
              parameters=dict(type="object", properties=dict(city=dict(type="string")), required=["city"])))]
image = [dict(type="image_url", image_url=dict(url=red_image())),
         dict(type="text", text="What solid color is this image? Answer with just the color.")]
long_prompt = ("The quick brown fox jumps over the lazy dog.\n" * 5600
               + "\nVerification word: LANTERNFISH.\n"
               + "The quick brown fox jumps over the lazy dog.\n" * 400
               + "\nWhat was the verification word? Give only that word.")
cases = [
    ("thinking_on", lambda: chat(number, True), lambda r: r["reasoning"] and "391" in r["content"]),
    ("thinking_off", lambda: chat(number), lambda r: not r["reasoning"] and "391" in r["content"]),
    ("tool", lambda: chat("Use the weather tool to check Seoul.", tools=tools, tool_choice="auto"),
     lambda r: any(c["function"]["name"] == "get_weather" and "seoul" in c["function"]["arguments"].lower()
                   for c in r["tools"])),
    ("image", lambda: chat(image), lambda r: "red" in r["content"].lower()),
    ("long_66k", lambda: chat(long_prompt), lambda r: "LANTERNFISH" in r["content"].upper()),
]
ok = True
for name, run, check in cases:
    try:
        result = run()
        passed = bool(check(result))
    except Exception as exc:  # report and continue
        result, passed = {"error": str(exc)}, False
    ok &= passed
    print(f"{'PASS' if passed else 'FAIL'}  {name}  {json.dumps(result)[:160]}")
sys.exit(0 if ok else 1)
