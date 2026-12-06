#!/usr/bin/env python3
"""Build a separate Qwen4 NVFP4 snapshot with the Centillex Wisp Thai head."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType
import numpy as np

WISP_SHA = "a19f3b1193b2099e98743fc16dc12b700dea05c95ab08a143f591c4327ee0c0b"
ACT_SHA = "ced875a0b07c0b58220ef2c7354e7ac98af21e8eada3a20eaa127e41f0a723ff"
TRUNK_PREFIX_SHA = "cf3c1ae07108f0d64ef2fe37c1ba142e8bdee3c390c77a7792afd65711654beb"
TRUNK_PREFIX_SIZE = 16 << 20
SHAPE = (248320, 2048)
HEAD = "output.weight"
CHUNK = 8 << 20
WISP_MAIN = """
src = getenv('QWEN4_SRC', '');
base = getenv('QWEN4_BF16', '');
act = getenv('QWEN4_ACT', '');
out = getenv('QWEN4_OUT', '');
A = solve_ridge_detector(act, 16000.0);
W_bf16 = gguf_read(base, 'output.weight');
w_norms = sqrt(sum(W_bf16 .* W_bf16, 2));
tokens = gguf_meta(src, 'tokenizer.ggml.tokens');
tok_types = gguf_meta(src, 'tokenizer.ggml.token_type');
assert(rows(W_bf16) == numel(tokens));
B = build_thai_mask(tokens, tok_types, w_norms);
r = gguf_rewrite(base, out, {'output.weight'}, {'BF16'}, ...
                 @(name) merge_output_head(W_bf16, B, A));
assert(r.edited == 1);
assert(budget() == 0);
"""


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def safetensor_head(path, key, shape=SHAPE):
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated SafeTensors: {path}")
        size, = struct.unpack("<Q", prefix)
        if not 0 < size <= 100_000_000:
            raise ValueError(f"Invalid SafeTensors header size: {path}")
        header = json.loads(f.read(size))
    tensor = header[key]
    if tensor["dtype"] != "BF16" or tuple(tensor["shape"]) != shape:
        raise ValueError(f"Expected BF16 {shape} at {key}")
    lo, hi = tensor["data_offsets"]
    if lo < 0 or hi - lo != 2 * shape[0] * shape[1] or 8 + size + hi > path.stat().st_size:
        raise ValueError("Invalid head offsets")
    if any(k not in (key, "__metadata__")
           and x["data_offsets"][0] < hi and x["data_offsets"][1] > lo
           for k, x in header.items()):
        raise ValueError("Head overlaps another tensor")
    return 8 + size + lo, hi - lo


def metadata_only(source, output):
    with source.open("rb") as f:
        payload = bytearray(f.read(TRUNK_PREFIX_SIZE))
    if len(payload) != TRUNK_PREFIX_SIZE or hashlib.sha256(payload).hexdigest() != TRUNK_PREFIX_SHA:
        raise ValueError("Expected first 16 MiB of the pinned GGUF trunk")
    payload[8:16] = b"\x00" * 8
    output.write_bytes(payload)
    data_start = GGUFReader(output, "r").data_offset
    with output.open("r+b") as f:
        f.truncate(data_start)


def compare_vocab(ranks_path, tokenizer_config, strings, token_types):
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    other = [i for i in range(256) if i not in direct]
    byte_encoder = {i: chr(i) for i in direct}
    byte_encoder.update({i: chr(256 + rank) for rank, i in enumerate(other)})
    if len(strings) != len(token_types):
        raise ValueError("Expected aligned BPE vocabulary")
    ids = set()
    with ranks_path.open("rb") as ranks:
        for row in ranks:
            raw, rank = row.split()
            i = int(rank)
            token = "".join(byte_encoder[b] for b in base64.b64decode(raw, validate=True))
            if i in ids or not 0 <= i < len(strings) or strings[i] != token:
                raise ValueError(f"GGUF/TikToken byte sequence differs at id {i}")
            ids.add(i)
    if ids != set(range(len(ids))):
        raise ValueError("Non-contiguous native vocabulary")
    named = {int(i): v["content"] for i, v in tokenizer_config["added_tokens_decoder"].items()}
    if any(not len(ids) <= i < len(strings) for i in named):
        raise ValueError("Special token id out of range")
    for i in range(len(ids), len(strings)):
        if i in named:
            if strings[i] != named[i]:
                raise ValueError(f"Special token differs at id {i}")
        elif token_types[i] != 5 or strings[i] != f"[PAD{i}]":
            raise ValueError(f"Expected an unused placeholder at id {i}")


def check_profile(quant):
    layers = quant["quantization"]["quantized_layers"]
    schemes = {layer["quant_algo"] for layer in layers.values()}
    if schemes != {"NVFP4", "FP8"} or any(
            layer["quant_algo"] == "NVFP4" and ".mlp.experts" not in name
            for name, layer in layers.items()):
        raise ValueError("Use the original sojufx lossless NVFP4 target, not MXFP8")


def find_head(model):
    mapping = read_json(model / "model.safetensors.index.json")["weight_map"]
    keys = [k for k in mapping if k == "lm_head.weight" or k.endswith(".lm_head.weight")]
    if len(keys) != 1:
        raise ValueError("Expected exactly one lm_head.weight in the index")
    expected = {f"model-{i:05d}-of-00011.safetensors" for i in range(1, 12)}
    if set(mapping.values()) != expected:
        raise ValueError("Expected the sojufx 11-shard checkpoint")
    if not all((model / name).is_file() for name in expected):
        raise ValueError("Incomplete source checkpoint")
    return keys[0], mapping[keys[0]]


def write_mini_head(path, source, offset, shape=SHAPE):
    data = np.memmap(source, mode="r", dtype="u1", offset=offset,
                     shape=(shape[0], 2 * shape[1]))
    writer = GGUFWriter(path, "qwen4exp")
    try:
        writer.add_tensor(HEAD, data, raw_dtype=GGMLQuantizationType.BF16)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def gguf_head(path, shape=SHAPE):
    reader = GGUFReader(path, "r")
    if len(reader.tensors) != 1:
        raise ValueError("Expected one tensor in the result")
    tensor = reader.tensors[0]
    size = 2 * shape[0] * shape[1]
    if (tensor.name != HEAD or tensor.tensor_type != GGMLQuantizationType.BF16
            or tuple(tensor.shape) != shape[::-1] or tensor.n_bytes != size):
        raise ValueError(f"Unexpected BF16 output head layout: {path}")
    return tensor.data_offset, size


def copy_payload(source, source_offset, output, output_offset, size):
    with source.open("rb") as inp, output.open("r+b") as dst:
        inp.seek(source_offset)
        dst.seek(output_offset)
        remaining = size
        while remaining:
            block = inp.read(min(remaining, CHUNK))
            if not block:
                raise ValueError("Truncated BF16 output")
            dst.write(block)
            remaining -= len(block)


def slice_sha(path, offset, size):
    h = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(offset)
        while size:
            block = f.read(min(size, CHUNK))
            if not block:
                raise ValueError("Unexpected end of tensor")
            h.update(block)
            size -= len(block)
    return h.hexdigest()


def patch_program(text):
    marker = "// Main Pipeline"
    if text.count(marker) != 1:
        raise ValueError("Pinned Wisp main marker not found")
    return text.split(marker, 1)[0] + "\n" + WISP_MAIN


def snapshot_files(model):
    return sorted(p for p in model.iterdir() if p.is_file() and not p.name.startswith("."))


def ensure_space(parent, files, extra=0):
    needed = sum(p.stat().st_size for p in files) + extra
    if shutil.disk_usage(parent).free < needed:
        raise ValueError(f"Insufficient free disk for independent snapshot (need {needed:,} bytes)")


def stage_snapshot(model, out, shard, patched, patched_offset, head_offset, size):
    if out.exists() or out.is_symlink() or out.is_relative_to(model):
        raise ValueError("Choose a new output path outside the source checkpoint")
    parent = out.parent
    with tempfile.TemporaryDirectory(prefix=".wisp-snapshot-", dir=parent) as work:
        stage = Path(work) / "snapshot"
        stage.mkdir()
        files = snapshot_files(model)
        ensure_space(parent, files)
        for p in files:
            shutil.copy2(p, stage / p.name)
        dest = stage / shard
        old_sha = slice_sha(dest, head_offset, size)
        new_sha = slice_sha(patched, patched_offset, size)
        if new_sha == old_sha:
            raise ValueError("Output head is unchanged; refusing to publish")
        copy_payload(patched, patched_offset, dest, head_offset, size)
        if slice_sha(dest, head_offset, size) != new_sha:
            raise ValueError("Staged head failed checksum verification")
        (stage / ".wisp-thai.json").write_text(json.dumps(
            {"source": str(model), "original_head_sha256": old_sha,
             "patched_head_sha256": new_sha}, indent=2) + "\n")
        if out.exists() or out.is_symlink():
            raise ValueError("Output path appeared during staging")
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "source-gguf", "activations", "wisp-bin", "wisp-program", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Check inputs only; do not patch")
    parser.add_argument("--reference-head-shard", type=Path,
                        help="Optional official Qwen SafeTensors shard for exact source-head comparison")
    args = parser.parse_args()
    model = args.model.resolve(strict=True)
    out = args.out.parent.resolve(strict=True) / args.out.name
    if out.exists() or out.is_symlink() or out.parent.resolve() == model or out.parent.resolve().is_relative_to(model):
        raise ValueError("Choose a fresh sibling snapshot directory")
    if digest(args.wisp_program) != WISP_SHA or digest(args.activations) != ACT_SHA:
        raise ValueError("Wisp program or calibration SHA-256 does not match")
    check_profile(read_json(model / "hf_quant_config.json"))
    key, shard = find_head(model)
    head_offset, size = safetensor_head(model / shard, key)
    if args.reference_head_shard is not None:
        ref_offset, ref_size = safetensor_head(args.reference_head_shard, "lm_head.weight")
        if slice_sha(args.reference_head_shard, ref_offset, ref_size) != slice_sha(model / shard, head_offset, size):
            raise ValueError("RadixArk and official Qwen heads differ")
    with tempfile.TemporaryDirectory(prefix=".wisp-head-", dir=out.parent) as temp:
        temp = Path(temp)
        metadata = temp / "tokenizer-metadata-only.gguf"
        metadata_only(args.source_gguf, metadata)
        trunk = GGUFReader(metadata, "r")
        strings = trunk.fields["tokenizer.ggml.tokens"].contents()
        if trunk.fields["general.architecture"].contents() != "qwen4exp" or len(strings) != SHAPE[0]:
            raise ValueError("Invalid Qwen4 GGUF metadata")
        compare_vocab(model / "tiktoken.model", read_json(model / "tokenizer_config.json"),
                      strings, trunk.fields["tokenizer.ggml.token_type"].contents())
        print(f"Source checks passed: {key} in {shard}; token IDs match.")
        if args.check:
            return
        ensure_space(out.parent, snapshot_files(model), extra=2 * size + (32 << 20))
        base, patched, program = (temp / n for n in ("base.gguf", "patched.gguf", "edit.wisp"))
        write_mini_head(base, model / shard, head_offset)
        program.write_text(patch_program(args.wisp_program.read_text()))
        env = {**os.environ, "QWEN4_SRC": str(metadata),
               "QWEN4_BF16": str(base), "QWEN4_ACT": str(args.activations.resolve()),
               "QWEN4_OUT": str(patched)}
        subprocess.run([str(args.wisp_bin.resolve(strict=True)), str(program), "--budget", "0"],
                       cwd=temp, env=env, check=True)
        patched_offset, patched_size = gguf_head(patched)
        if patched_size != size:
            raise ValueError("Patched head size mismatch")
        stage_snapshot(model, out, shard, patched, patched_offset, head_offset, size)
    print(f"Created experimental checkpoint: {out}")


if __name__ == "__main__":
    main()
