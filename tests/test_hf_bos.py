# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""BOS handling for HF export/generation (issue #9): raw text must start with BOS exactly once."""

import importlib.util
import json
import pathlib
import shutil
import sys
import types

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TOKENIZERS_DIR = REPO_ROOT / "assets" / "domyn-edge" / "tokenizers"


def _load(name, relative):
    # convert.py/generate.py import torch/transformers at module level; the BOS
    # helpers under test are pure, so stub those two if the full stack is absent.
    for heavy in ("torch", "transformers"):
        try:
            __import__(heavy)
        except ImportError:
            stub = types.ModuleType(heavy)
            stub.__path__ = []
            stub.inference_mode = lambda: (lambda fn: fn)
            stub.device = object
            stub.dtype = object
            sys.modules.setdefault(heavy, stub)
            for sub in ("distributed", "distributed.checkpoint"):
                child = types.ModuleType(f"{heavy}.{sub}")
                child.__path__ = []
                sys.modules.setdefault(f"{heavy}.{sub}", child)
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


convert = _load("convert_bos", "scripts/huggingface/convert.py")
generate = _load("generate_bos", "scripts/huggingface/generate.py")


def _export(tmp_path, stage):
    source = TOKENIZERS_DIR / stage
    output = tmp_path / stage
    output.mkdir()
    for name in ("special_tokens_map.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json"):
        shutil.copyfile(source / name, output / name)
    return source, output


def _encode_ids(tokenizer_json):
    tokenizers = pytest.importorskip("tokenizers")
    return tokenizers.Tokenizer.from_file(str(tokenizer_json)).encode("The capital of Italy is").ids


def test_posttraining_export_gains_bos(tmp_path):
    source, output = _export(tmp_path, "posttraining")
    assert _encode_ids(output / "tokenizer.json")[0] != 115258  # bug: no BOS
    assert convert.enable_bos(source, output) is True
    ids = _encode_ids(output / "tokenizer.json")
    assert ids[0] == 115258  # <|im_start|>, read from tokenizer_config.json
    assert ids.count(115258) == 1
    # Source tokenizer left alone.
    assert json.loads((source / "tokenizer.json").read_text()).get("post_processor") is None


@pytest.mark.parametrize("stage", ["pretraining", "midtraining"])
def test_tokenizer_already_adding_bos_is_noop(tmp_path, stage):
    source, output = _export(tmp_path, stage)
    before = (output / "tokenizer.json").read_text()
    assert convert.enable_bos(source, output) is False
    assert (output / "tokenizer.json").read_text() == before
    assert _encode_ids(output / "tokenizer.json").count(115256) == 1


def test_enable_bos_is_idempotent(tmp_path):
    source, output = _export(tmp_path, "posttraining")
    assert convert.enable_bos(source, output) is True
    assert convert.enable_bos(source, output) is False
    assert _encode_ids(output / "tokenizer.json").count(115258) == 1


def test_prepend_bos_raw_prompts():
    bos = "<|im_start|>"
    assert generate.prepend_bos(["The capital"], bos, tokenizer_adds_bos=False) == [bos + "The capital"]
    # Already starts with BOS (e.g. a chat-rendered prompt): untouched, no double.
    assert generate.prepend_bos([bos + "user\nHi"], bos, tokenizer_adds_bos=False) == [bos + "user\nHi"]
    # Newer export whose post-processor adds BOS: string prepend would double it.
    assert generate.prepend_bos(["The capital"], bos, tokenizer_adds_bos=True) == ["The capital"]
    assert generate.prepend_bos(["The capital"], None, tokenizer_adds_bos=False) == ["The capital"]
