# Qwen4-35B-A3B NVFP4 on One DGX Spark: 179 tok/s single, 481 tok/s at 4

My production setup for [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) on one
NVIDIA DGX Spark (GB10): SGLang's Qwen4 day-0 image with RadixArk's
[DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), 262K context, 4 concurrent users, thinking, tool
calls and images. No patches, no custom build: a pinned stock image, two downloads and one launch script.

On my Spark it decodes faster than my tuned [Qwen3.8 Flash-Next TensorFold setup](https://github.com/sojufx/sojufx-Qwen3.8-Flash-Next)
(153 / 403 tok/s) and about 3x faster than the same checkpoint on vLLM with MTP.

## sparkDash Decode Bench

Measured with [sparkDash](https://github.com/MiaAI-Lab/sparkDash) 1.8.6 `DecodeBench` on the Spark itself (no network hop),
4 December 2026. 400 output tokens per request, temperature 0, thinking off, warmed up first. Aggregate decode tok/s, median
of three runs.

| Concurrent requests | Code | Prose |
| ---: | ---: | ---: |
| 1 | **178.7 tok/s** | **80.8 tok/s** |
| 2 | **309.2 tok/s** | **125.1 tok/s** |
| 4 | **480.7 tok/s** | **181.8 tok/s** |

Code drafts very well with DFlash2 (8-token blocks), so it runs fastest; prose is the harder case.

### Compared on the same Spark, same benchmark

| Setup | Code 1 / 2 / 4 | Prose 1 / 2 / 4 | TTFT 8K / 32K* |
| --- | ---: | ---: | ---: |
| **This recipe: SGLang + DFlash2, NVFP4** | **178.7 / 309.2 / 480.7** | **80.8 / 125.1 / 181.8** | 4.38 / 7.61 s |
| vLLM day-0 image, NVFP4, MTP=1, n-gram table in RAM | 56.9 / 110.6 / 189.7 | 52.9 / 96.3 / 152.5 | 1.34 / 5.13 s |
| vLLM day-0 image, NVFP4, MTP=1, n-gram table on SSD | 49.9 / 86.7 / 151.1 | 42.3 / 74.4 / 139.3 | 1.36 / 5.22 s |
| My Qwen3.8 Flash-Next on TensorFold (2 Dec) | 153.0 / 241.4 / 402.6 | 72.8 / 103.0 / 142.6 | – |

\* sparkDash prefill test, single request, salted prompts so nothing is reused.

**Trade-off to know about:** this recipe is decode-first. Prompt processing is slower than vLLM, and
`--disable-radix-cache` means a long multi-turn agent conversation is re-read from scratch on every turn (vLLM's prefix cache
avoids that). If your workload is mostly huge prompts with short answers, try the vLLM launcher in [`vllm/`](vllm/start-vllm.sh).

## What runs

| | |
| --- | --- |
| Hardware | 1x DGX Spark, GB10 (sm_121), 128 GB unified memory |
| Engine | SGLang 0.5.24.dev1+gcd1dc28, image `lmsysorg/sglang@sha256:ee7b5f2e…4eefaf` (Qwen4 day-0, linux/arm64) |
| Target | `RadixArk/Qwen4-35B-A3B-NVFP4`: routed experts NVFP4 W4A4, n-gram (PLE) table FP8, everything else BF16. 46.9 GB |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2`: 5-layer DFlash2, BF16, 0.8 GB, block 8 with block verification |
| Context | 262,144 tokens, 4 concurrent requests |
| KV cache | BF16 (target and draft) |
| n-gram table | in RAM (`--no-ple-offload-embedding`) |
| Memory | `--mem-fraction-static 0.65`; lowest MemAvailable during the benchmark ~32 GiB |
| Parsers | `qwen4` reasoning and tool-call parsers |

## Install

```bash
git clone https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe ~/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe
cd ~/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe
./scripts/download.sh          # ~48 GB of weights to ~/qwen4 + the pinned SGLang image, no HF login needed
./start.sh                     # serves http://127.0.0.1:8000/v1 as "qwen4-35b-a3b-nvfp4"
docker logs -f qwen4-sglang    # first boot takes several minutes (weights, JIT, CUDA graph capture)
```

Ready when `curl -s http://127.0.0.1:8000/v1/models` answers. Then check everything works:

```bash
python3 scripts/canary.py      # thinking on/off, tool call, image, ~66K-token prompt
```

Settings are env vars: `HOST`, `PORT`, `SERVED_NAME`, `CONTEXT_LENGTH`, `MAX_RUNNING`, `MEM_FRACTION`, `DRAFT_BLOCK`,
`MODELS_DIR`, `IMAGE`, `RESTART_POLICY`. `DRY_RUN=1 ./start.sh` prints the full docker command. I run it on port 8001 behind
my own small OpenAI-compatible proxy that holds the API key. The server itself has **no API key**, so keep `HOST` on
localhost, a LAN or a VPN you trust.

### Memory guard (recommended)

On unified memory, an out-of-memory spike can freeze the whole Spark. [`scripts/memguard.sh`](scripts/memguard.sh) stops the
server if MemAvailable falls under 10 GiB. Install it as a user service with
[`systemd/qwen4-memguard.service`](systemd/qwen4-memguard.service).

## Thinking

Thinking is on by default. Turn it off per request with `"chat_template_kwargs": {"enable_thinking": false}`.
Qwen4's template supports `reasoning_effort` `xhigh`, `high`, `low` and `off`; this SGLang build maps `medium` to `high`, so
clients that send `medium` still work. Model-card sampling: thinking `temperature 1.0, top_p 0.95, top_k 20`.

## Notes and gotchas

- Keep `--speculative-draft-kv-cache-dtype bf16`. RadixArk's card says the draft fails during CUDA graph capture with an FP4 KV cache.
- `CUTE_DSL_ARCH=sm_121a`, `TORCH_CUDA_ARCH_LIST=12.1a` and `FLASHINFER_CUDA_ARCH_LIST=12.1a` are set for GB10.
- On vLLM, the recipe default of 3 MTP tokens is slower on GB10 than 1, and the NVFP4 KV cache path is not built for sm_121;
  use FP8 KV (see [`vllm/start-vllm.sh`](vllm/start-vllm.sh)).
- On vLLM, keeping the n-gram table in RAM was 9.5% to 29% faster than reading it from the SSD on my Spark, at the cost of a
  smaller KV pool (1.58M vs 3.62M tokens; still enough for 4 x 262K).
- TensorFold, the engine behind my Flash-Next numbers, does not serve Qwen4-35B-A3B's shapes on CUDA yet
  ([ashhart/TensorFold#6281](https://github.com/ashhart/TensorFold/issues/6281)).
- Speed and function checks only. I ran no accuracy evals; see RadixArk's model card for theirs.

## Credits

- [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) for Qwen4-35B-A3B (Apache-2.0).
- [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 checkpoint and the DFlash2 drafter. The drafter's card lists no
  license, so this repo only links to it; download it from its card.
- [SGLang](https://github.com/sgl-project/sglang) for the Qwen4 day-0 image and DFlash support, and
  [vLLM](https://github.com/vllm-project/vllm) for the alternative launcher.
- [tonyd2wild/Qwen4-35B-A3B-DGX-Spark](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark) for the first GB10 day-0 notes:
  the vLLM flags, the MTP=1 finding and the memory-guard idea.
- [sparkDash](https://github.com/MiaAI-Lab/sparkDash) for the benchmark.

Unofficial community recipe, not affiliated with Qwen / Alibaba, RadixArk, SGLang, vLLM or NVIDIA.
