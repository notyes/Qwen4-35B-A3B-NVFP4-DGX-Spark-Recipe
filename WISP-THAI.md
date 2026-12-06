# Experimental Wisp Thai head for Qwen4 on SGLang

This keeps the sojufx SGLang image and RadixArk NVFP4 experts. It recalculates
Centillex's v3.3 rank-three edit using the original Wisp functions and pinned
calibration data. Only the output head is replaced in a **separate**
SafeTensors checkpoint; the head stays BF16, before the publisher's GGUF Q8_0
rounding step. This is not the publisher's GGUF binary and the publisher's
evaluation scores do not validate this SGLang port.

References: [Wisp source](https://github.com/centillex-labs/wisp/blob/26e1aa48fabbd3b409659c8e664ded53326d078d/examples/qwen4_thai_fix.wisp),
[Centillex manifest](https://huggingface.co/centillex/Qwen4-35B-A3B-TH-GGUF/blob/307d0ebb81350a2af5159f11bc8dc00daec7a438/wisp-merge-manifest.json),
[RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and
[DFlash2 shared head](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).

## 1. Prepare inputs on the Spark

Run from the fork directory. The commands assume Python 3.11+, a venv-capable
Python, curl, Git, and Rust/Cargo with a working build toolchain. Point
`MODELS_DIR` to your actual sojufx model location. Use the original `lossless`
RadixArk target, not the MXFP8 profile for the first comparison. Set aside
at least 55 GB free for the independent snapshot and temporary head files;
the CPU edit can use substantial RAM, so run it separately from inference
if headroom is unclear.

```bash
export MODELS_DIR="${MODELS_DIR:-$HOME/qwen4}"
work="$(mktemp -d "$HOME/wisp-qwen4-thai.XXXXXX")"
wisp_rev=26e1aa48fabbd3b409659c8e664ded53326d078d
centillex_rev=307d0ebb81350a2af5159f11bc8dc00daec7a438
trunk_rev=139730111990ae9f6dee8c4660d15a3b7a127c95

git clone https://github.com/centillex-labs/wisp.git "$work/wisp"
git -C "$work/wisp" checkout --detach "$wisp_rev"
cargo build --manifest-path "$work/wisp/Cargo.toml" --locked --release \
  -p wisp-cli --bin wisp --no-default-features
python3 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install 'gguf==0.18.0'

curl -fL --retry 3 -o "$work/qwen4_thai_activations.gguf" \
  "https://huggingface.co/centillex/Qwen4-35B-A3B-TH-GGUF/resolve/$centillex_rev/qwen4_thai_activations.gguf"
curl -fL --retry 3 --max-filesize 16777216 --range 0-16777215 \
  -o "$work/source-header.bin" \
  "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF-old/resolve/$trunk_rev/Qwen4-35B-A3B-Q4_K_M.gguf"
```

The range download is the first **16 MiB** of the pinned original GGUF. It
provides the exact tokenizer metadata, not model weights. Do not try to run
it as a model. If a proxy does not support ranges, pass the complete pinned
source file if you already have it. The input checks use SHA-256 and compare
the actual native TikToken byte sequences and named special IDs, and accept
only the expected unused padding rows. You may also supply the official
Qwen BF16 shard 32 of 33 as `--reference-head-shard` to compare the exact
source-head bytes; without it, source-head provenance relies on RadixArk's
published export description and local layout checks.

## 2. Check, then build the sibling checkpoint

```bash
target="$MODELS_DIR/Qwen4-35B-A3B-NVFP4"
thai_target="$MODELS_DIR/Qwen4-35B-A3B-NVFP4-WispThai"
wisp_args=(
  --model "$target"
  --source-gguf "$work/source-header.bin"
  --activations "$work/qwen4_thai_activations.gguf"
  --wisp-bin "$work/wisp/target/release/wisp"
  --wisp-program "$work/wisp/examples/qwen4_thai_fix.wisp"
  --out "$thai_target"
)
"$work/venv/bin/python" scripts/wisp_thai.py "${wisp_args[@]}" --check
"$work/venv/bin/python" scripts/wisp_thai.py "${wisp_args[@]}"
```

The original snapshot is read-only to the editor. The new directory appears
only after the head has been written and verified. Do not run while the
source model is downloading or being modified. The launcher does not
automatically select the experiment.

## 3. Smoke-test without replacing the existing container

Use an empty port and run serially if the two models cannot safely coexist.
Keep the regular service configuration for rollback. In the example
`PRESERVE_CONTAINER=1` prevents `start.sh` from removing any existing
container of the trial name. It does not reserve RAM or check port availability.

```bash
export PROFILE=lossless TARGET_DIR="$thai_target"
export HOST=127.0.0.1 PORT=18892
export PRESERVE_CONTAINER=1 RESTART_POLICY=no
export NAME=qwen4-wisp-thai-test SERVED_NAME=qwen4-wisp-thai-test
export CACHE_DIR="$MODELS_DIR/cache-wisp-thai-test"
export CONTEXT_LENGTH=16384 MAX_RUNNING=1

ENABLE_DFLASH=0 DRY_RUN=1 bash start.sh
ENABLE_DFLASH=0 bash start.sh
curl -fsS http://127.0.0.1:18892/v1/models
docker logs qwen4-wisp-thai-test
```

Run the same settings on the unmodified checkpoint as a control. Only after
target-only results pass, retest both profiles with `ENABLE_DFLASH=1`, using
the same draft checkpoint and sampling. Stop and remove *only the trial
container* before reusing its name. Preserving the draft checkpoint does not
guarantee unchanged acceptance because DFlash2 uses the target's output head.

Check Thai final text, separate reasoning, code identifiers, intentional
mixed-script text, and a complete tool-call/result turn. Then measure TTFT,
cache reuse, decode and draft acceptance at 50K/90K. Use matched cold and
warm prompts. These remain real Spark acceptance tests, not claims from the
unit tests.

Tests for the local editor and mocked launcher:

```bash
"$work/venv/bin/python" -m unittest discover -s tests -v
```
