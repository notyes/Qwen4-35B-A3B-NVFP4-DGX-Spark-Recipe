import base64
from pathlib import Path
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import wisp_thai as wisp


class HeadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)

    def checkpoint(self, data, overlap=False):
        h = {"lm_head.weight": {"dtype": "BF16", "shape": [2, 32], "data_offsets": [2, 130]},
             "unrelated": {"dtype": "U8", "shape": [2], "data_offsets": [129, 131] if overlap else [0, 2]}}
        header = json.dumps(h).encode()
        data.write_bytes(struct.pack("<Q", len(header)) + header + b"xy" + b"A" * 128 + b"tail")

    def test_roundtrip_preserves_other_bytes(self):
        model = self.path / "model"
        model.mkdir()
        old = model / "model.safetensors"
        self.checkpoint(old)
        (model / "config.json").write_text("{}")
        old_bytes = old.read_bytes()
        offset, size = wisp.safetensor_head(old, "lm_head.weight", (2, 32))
        source = self.path / "replacement"
        source.write_bytes(b"B" * size)
        result = self.path / "tiny.gguf"
        wisp.write_mini_head(result, source, 0, (2, 32))
        start, length = wisp.gguf_head(result, (2, 32))
        self.assertEqual(result.read_bytes()[start:start + length], b"B" * 128)
        dest = self.path / "dest"
        wisp.stage_snapshot(model, dest, old.name, result, start, offset, length)
        self.assertEqual(old.read_bytes(), old_bytes)
        self.assertEqual((dest / old.name).read_bytes(),
                         old_bytes[:offset] + b"B" * size + old_bytes[offset + size:])
        self.assertEqual((dest / "config.json").read_text(), "{}")
        with self.assertRaisesRegex(ValueError, "new output"):
            wisp.stage_snapshot(model, dest, old.name, result, start, offset, length)

    def test_unmodified_head_does_not_publish(self):
        model = self.path / "model"
        model.mkdir()
        old = model / "model.safetensors"
        self.checkpoint(old)
        offset, size = wisp.safetensor_head(old, "lm_head.weight", (2, 32))
        dest = self.path / "dest"
        with self.assertRaisesRegex(ValueError, "unchanged"):
            wisp.stage_snapshot(model, dest, old.name, old, offset, offset, size)
        self.assertFalse(dest.exists())

    def test_rejects_overlap_and_wrong_width(self):
        p = self.path / "bad"
        self.checkpoint(p, overlap=True)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            wisp.safetensor_head(p, "lm_head.weight", (2, 32))
        with self.assertRaisesRegex(ValueError, "Expected BF16"):
            wisp.safetensor_head(p, "lm_head.weight", (2, 16))

    def test_native_token_rows_and_reserved(self):
        ranks = self.path / "tiktoken.model"
        ranks.write_bytes(b"QQ== 0\n" + base64.b64encode(b" ") + b" 1\n")
        config = {"added_tokens_decoder": {"2": {"content": "<end>"}}}
        wisp.compare_vocab(ranks, config, ["A", "Ġ", "<end>", "[PAD3]"], [1, 1, 3, 5])
        for strings, regex in [(["Ġ", "A", "<end>", "[PAD3]"], "byte sequence"),
                               (["A", "Ġ", "<other>", "[PAD3]"], "Special token"),
                               (["A", "Ġ", "<end>", "live"], "unused placeholder")]:
            with self.subTest(strings=strings), self.assertRaisesRegex(ValueError, regex):
                wisp.compare_vocab(ranks, config, strings, [1, 1, 3, 5])

    def test_profile_rejects_mxfp8(self):
        layers = {"model.mlp.experts": {"quant_algo": "NVFP4"}, "ple": {"quant_algo": "FP8"}}
        config = {"quantization": {"quantized_layers": layers}}
        wisp.check_profile(config)
        layers["dense"] = {"quant_algo": "MXFP8"}
        with self.assertRaisesRegex(ValueError, "original"):
            wisp.check_profile(config)

    def test_wisp_transform(self):
        src = "function xy()\nend\n// Main Pipeline\noriginal();"
        self.assertNotIn("original();", wisp.patch_program(src))
        self.assertIn("'BF16'", wisp.patch_program(src))
        with self.assertRaisesRegex(ValueError, "marker"):
            wisp.patch_program("")

    def test_rejects_wrong_metadata_digest(self):
        source = self.path / "source"
        source.write_bytes(b"example")
        with patch.object(wisp, "TRUNK_PREFIX_SIZE", 7):
            with self.assertRaisesRegex(ValueError, "pinned GGUF"):
                wisp.metadata_only(source, self.path / "out")


class LauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.target = root / "target"
        self.target.mkdir()
        self.draft = root / "draft"
        self.draft.mkdir()
        for i in range(1, 12):
            (self.target / f"model-{i:05d}-of-00011.safetensors").touch()
        for name in ("config.json", "model.safetensors"):
            (self.draft / name).write_text("mock")
        docker = root / "docker"
        docker.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$DOCKER_LOG"\n')
        docker.chmod(0o755)
        self.log = root / "docker.log"
        self.env = {"PATH": f"{root}:{os.defpath}", "HOME": str(root),
                    "TARGET_DIR": str(self.target), "DRAFT_DIR": str(self.draft),
                    "DOCKER_LOG": str(self.log)}

    def launch(self, **kwargs):
        return subprocess.run(["bash", str(ROOT / "start.sh")], env=self.env | kwargs,
                              capture_output=True, text=True)

    def test_default_keeps_dflash_and_passes_ordinary_args(self):
        p = self.launch(DRY_RUN="1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--speculative-algorithm DFLASH", p.stdout)
        self.assertIn("/models/draft:ro", p.stdout)
        self.assertFalse(self.log.exists())

    def test_no_draft_does_not_mount_or_validate_draft(self):
        p = self.launch(ENABLE_DFLASH="0", DRAFT_DIR="/missing", PROFILE="fast", DRY_RUN="1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--quantization modelopt_mixed", p.stdout)
        self.assertNotIn("--speculative", p.stdout)
        self.assertNotIn("/models/draft", p.stdout)
        self.assertNotIn("--enable-linear-replayssm-spec", p.stdout)

    def test_preserve_flag_never_removes_existing_name(self):
        p = self.launch(PRESERVE_CONTAINER="1")
        self.assertEqual(p.returncode, 0, p.stderr)
        log = self.log.read_text().splitlines()
        self.assertEqual(len(log), 1)
        self.assertTrue(log[0].startswith("run "))

    def test_invalid_flag_missing_draft_and_shard_fail(self):
        self.assertNotEqual(self.launch(ENABLE_DFLASH="maybe").returncode, 0)
        self.assertNotEqual(self.launch(DRAFT_DIR="/missing").returncode, 0)
        next(self.target.iterdir()).unlink()
        self.assertNotEqual(self.launch().returncode, 0)
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()
