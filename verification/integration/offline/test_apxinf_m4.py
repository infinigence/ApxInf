import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import apxinf_m4 as cli
from m4_archive import members, tensors, read_tensor, qwen_name
from m4_inkling import OriginalExperts
from m4_layers import d3_prompt, prepare_packed
from m4_muse import language_index

sys.path.pop(0)


class OfflineTests(unittest.TestCase):
    def test_archive_stream_rejects_wrong_keys(self):
        data = io.BytesIO()
        header = json.dumps(
            {"head": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}
        ).encode()
        with ZipFile(data, "w", ZIP_DEFLATED) as archive:
            archive.writestr("root/model/config.json", "{}")
            archive.writestr(
                "root/model/a.safetensors",
                len(header).to_bytes(8, "little") + header + b"1234",
            )
            archive.writestr("root/model/checkpoint/optimizer.bin", b"skip")
        with ZipFile(data) as archive, contextlib.redirect_stderr(io.StringIO()):
            files = members(archive, "model")
            self.assertNotIn("optimizer.bin", files)
            rows = list(tensors(archive, files, {"head": "a.safetensors"}))
            self.assertEqual(rows, [("head", [2], "BF16", b"1234")])
            with self.assertRaises(ValueError):
                list(tensors(archive, files, {"other": "a.safetensors"}))
            with self.assertRaises(ValueError):
                list(tensors(archive, files, {"head": "missing.safetensors"}))

    def test_archive_ambiguous_directory(self):
        data = io.BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr("first/model/config.json", "{}")
            archive.writestr("second/model/config.json", "{}")
        with ZipFile(data) as archive, self.assertRaises(ValueError):
            members(archive, "model")

    def test_no_short_or_excessive_archive_read(self):
        for size in (0, 4, 2 << 30):
            with self.assertRaises(ValueError):
                read_tensor(io.BytesIO(b"123"), size)

    def test_merged_tensor_names(self):
        self.assertEqual(
            qwen_name("blk.11.attn_k_norm.weight"),
            "model.layers.11.self_attn.k_norm.weight",
        )
        self.assertEqual(qwen_name("output.weight"), "lm_head.weight")
        self.assertEqual(qwen_name("token_embd.weight"), "model.embed_tokens.weight")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_requires_explicit_precision_and_bounded_request(self):
        for argv in (
            ["inkling", "hello"],
            ["qwen38", "hello"],
            ["qwen38", "hello", "--precision", "q6"],
            ["muse", "hello", "--tokens", "0"],
            ["lco", "hello", "--tokens", "513"],
            ["asr", "https://example.invalid/audio.wav"],
            ["d3-mini", "a", "b", "yes", "yes"],
        ):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    cli.arguments(argv)

    def test_variant_cannot_fall_back_to_original(self):
        (self.root / cli.PATHS["inkling"]).mkdir(parents=True)
        with self.assertRaises(FileNotFoundError):
            cli.main(
                ["--root", str(self.root), "inkling", "hello", "--precision", "oq4e"]
            )

    def test_lco_arguments_and_size_check(self):
        path = self.root / "model.gguf"
        path.touch()
        args = cli.arguments(["lco", "one prompt", "--tokens", "7"])
        with self.assertRaises(ValueError):
            cli.lco_command(path, args)
        with patch.object(Path, "stat") as stat:
            stat.return_value.st_size = 9186770944
            command = cli.lco_command(path, args)
        self.assertEqual(command[-4:], ["-n", "7", "-p", "one prompt"])
        self.assertIn("--offline", command)
        self.assertIn("--moe-slot-bank", command)

    def test_manifest_and_each_blob_must_match(self):
        dest = self.root / "links"
        dest.mkdir()
        blob = self.root / "blobs/aaaa"
        blob.parent.mkdir()
        blob.write_bytes(b"one")
        manifest = json.dumps(
            {
                "files": {
                    "blobs/aaaa": {
                        "size": 3,
                        "sha256": hashlib.sha256(b"one").hexdigest(),
                    }
                },
                "symlinks": {"snapshots/rev/tokenizer.json": "../../blobs/aaaa"},
            }
        ).encode()
        (self.root / "MANIFEST.json").write_bytes(manifest)
        with self.assertRaises(ValueError):
            cli.snapshot(self.root, dest)
        with patch.object(cli, "MANIFEST", hashlib.sha256(manifest).hexdigest()):
            cli.snapshot(self.root, dest)
            link = dest / "tokenizer.json"
            self.assertEqual(link.resolve(), blob.resolve())
            link.unlink()
            blob.write_bytes(b"two")
            with self.assertRaises(ValueError):
                cli.snapshot(self.root, dest)
            self.assertFalse(link.exists())

    def test_muse_accepts_missing_vision_only(self):
        weights = {
            "language_model.model.norm.weight": "a.safetensors",
            "vision_adapter.fc1.weight": "b.safetensors",
        }
        index = self.root / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": weights}))
        with self.assertRaises(FileNotFoundError):
            language_index(self.root)
        (self.root / "a.safetensors").touch()
        self.assertEqual(
            language_index(self.root), {"model.norm.weight": "a.safetensors"}
        )
        weights["language_model.lm_head.weight"] = "../b.safetensors"
        index.write_text(json.dumps({"weight_map": weights}))
        with self.assertRaises(ValueError):
            language_index(self.root)

    def test_q8_changes_only_block_norms(self):
        keys = [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.k_norm.weight",
            "self_attn.q_norm.weight",
            "linear_attn.norm.weight",
        ]
        weights = dict.fromkeys(keys, 0.25)
        prepare_packed(weights, 4)
        self.assertEqual(list(weights.values()), [0.25] * 5)
        prepare_packed(weights, 8)
        self.assertEqual(list(weights.values()), [1.25, 1.25, 0.25, 0.25, 0.25])
        with self.assertRaises(ValueError):
            prepare_packed(weights, 2)

    def test_d3_rejects_unknown_formatter_before_import(self):
        (self.root / "d3_format.py").write_text("raise AssertionError()")
        with self.assertRaises(ValueError):
            d3_prompt(self.root, None, None, None)

    def test_mixed_expert_ranges(self):
        for layer, width, group, raw, scale in (
            (19, 2, 16, "U8", "F8_E4M3"),
            (20, 1, 32, "F8_E4M3", "U8"),
        ):
            header = {}
            offset = 0
            for proj, size in (("w13", 2304), ("w2", 1152)):
                for suffix, div, dtype in (
                    ("weight", width, raw),
                    ("weight_scale", group, scale),
                ):
                    name = f"model.llm.layers.{layer}.mlp.experts.{proj}_{suffix}"
                    end = offset + 128 * 2304 * (size // div)
                    header[name] = {
                        "data_offsets": [offset, end],
                        "dtype": dtype,
                        "shape": [128, 2304, size // div],
                    }
                    offset = end
            with tempfile.TemporaryFile() as f, patch("m4_inkling.os.fstat") as stat:
                stat.return_value.st_size = offset + 32
                view = OriginalExperts(f, None, header, 32, layer)
                last = view.plan("w2", "scales", 127)
                self.assertEqual(last.offset + last.nbytes, offset + 32)
                self.assertEqual(
                    view.plan("w13", "weight", 0).shape, (2304, 2304 // width)
                )
                with self.assertRaises(ValueError):
                    view.plan("w13", "weight", 128)
                with self.assertRaises(OSError):
                    view.read(last)
                stat.return_value.st_size -= 1
                with self.assertRaises(ValueError):
                    OriginalExperts(f, None, header, 32, layer)
