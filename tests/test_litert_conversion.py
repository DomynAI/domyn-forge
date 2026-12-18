# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""Conversion of a DomynEdge HF checkpoint to a LiteRT-LM bundle with `scripts/litert/convert.py`.

The CPU tests check the options and the packaged chat template, and need neither LiteRT nor a checkpoint. The
conversion tests need the LiteRT toolchain (see `scripts/litert/README.md`) and are skipped without it.
"""

import hashlib
import importlib.util
import json
import math
import os
import pathlib
import shutil

import click
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
HF_ASSETS_DIR = REPO_ROOT / "assets" / "domyn-edge" / "hf"
MODELING_FILES = ("configuration_domynedge.py", "modeling_domynedge.py")
AUTO_MAP = {
    "AutoConfig": "configuration_domynedge.DomynEdgeConfig",
    "AutoModel": "modeling_domynedge.DomynEdgeModel",
    "AutoModelForCausalLM": "modeling_domynedge.DomynEdgeForCausalLM",
}
TOKENIZER_DIR = REPO_ROOT / "assets" / "domyn-edge" / "tokenizers" / "pretraining"
POSTTRAINING_TOKENIZER_DIR = REPO_ROOT / "assets" / "domyn-edge" / "tokenizers" / "posttraining"
CONTINUATION_CASES = pathlib.Path(__file__).parent / "assets" / "litert_continuation_cases.jsonl"

# The released checkpoint the limit was measured on. Its INT4 bundle adds +0.163 nats per continuation token over the
# BF16 source (perplexity 6.62 to 7.79 on the 259 scored tokens); LiteRT-LM scores vary by about 0.003 between runs. The
# revision is the first with this repository's v5 modeling files: the earlier ones attend with variable-length flash
# attention, whose `torch.nonzero` the export cannot trace. The weights are the same since the October release.
SFT_REPO = "domyn/Domyn-Edge-SFT"
SFT_REVISION = "d4b028edf7fc895a7e2e41df7d46cdafb40fb56e"
SFT_WEIGHTS_SHA256 = {
    "model-00001-of-00001.safetensors": "4165d20e57a8f6b6c3349644a5c76cb5fbfbe94b20e958a45af64420128d5e77",
}
MAX_NLL_INCREASE = 0.2
# Share of continuation tokens whose most likely next token is the same in the INT4 bundle and the BF16 source. On
# SFT_REVISION it is 81.5% (211 of 259); the disagreements are mostly where the source's top two tokens are within 0.5
# nats of each other.
MIN_TOP1_AGREEMENT = 0.75
# The short-answer prompts of `test_deployed_checkpoint.py`, which greedy decoding must answer exactly (its long prompt
# does not fit in the bundle's 2,048 tokens), and the reviewer's own check.
CHAT_PROMPTS = [
    "Who are you? Answer with your name only.",
    "Come ti chiami? Rispondi solo con il tuo nome.",
    "What is the capital of France? Answer with one word.",
    "How many legs does a spider have? Answer with the number only.",
    "What is 17 * 23? Answer with the number only.",
    "What is the capital of Italy?",
]
# Greedy decoding can only be compared until the two implementations meet a near tie: past it, either token is right.
NEAR_TIE = 0.25

requires_litert = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("litert_torch", "litert_lm")),
    reason="the LiteRT toolchain is not installed",
)


def load_litert_convert_module():
    spec = importlib.util.spec_from_file_location("litert_convert", REPO_ROOT / "scripts" / "litert" / "convert.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


convert = load_litert_convert_module()


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": "What is 2 + 2?"}],
        [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Capital of Italy?"}],
        [
            {"role": "user", "content": "Hi, I am Priya."},
            {"role": "assistant", "content": "Hello Priya!"},
            {"role": "user", "content": "What is my name?"},
        ],
    ],
    ids=["user", "system", "multi-turn"],
)
def test_chat_template_matches_the_sft_template_without_thinking(messages):
    """The packaged template renders the prompt the SFT model's own template renders with `enable_thinking=False`."""
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(POSTTRAINING_TOKENIZER_DIR)
    options = {"tokenize": False, "add_generation_prompt": True}
    expected = tokenizer.apply_chat_template(messages, enable_thinking=False, **options)
    packaged = tokenizer.apply_chat_template(messages, chat_template=convert.CHAT_TEMPLATE.read_text(), **options)
    assert packaged == expected


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--prefill-lengths=0"], "Prefill lengths"),
        (["--cache-length=512", "--prefill-lengths=1024"], "Prefill lengths"),
        (["--cache-length=4096"], "context limit"),
        (["--quantization-recipe=missing.json"], "quantization recipe"),
    ],
)
def test_main_rejects_options_the_export_cannot_use(tmp_path, options, message):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"max_position_embeddings": 2048}))
    arguments = [f"--model-dir={model_dir}", f"--output-dir={tmp_path / 'out'}"]
    with pytest.raises(click.BadParameter, match=message):
        convert.main([*arguments, *options], standalone_mode=False)
    assert not (tmp_path / "out").exists()


def test_main_refuses_an_existing_output_dir(tmp_path):
    (tmp_path / "out").mkdir()
    arguments = [f"--model-dir={tmp_path}", f"--output-dir={tmp_path / 'out'}"]
    with pytest.raises(click.BadParameter, match="already exists"):
        convert.main(arguments, standalone_mode=False)


def build_tiny_checkpoint(output_dir: pathlib.Path) -> pathlib.Path:
    """Write a 4-layer DomynEdge with random weights, the pretraining tokenizer and every DomynEdge layer feature.

    The layers mix full and sliding attention, RoPE and NoPE, and two head sizes, as the released model does.
    """
    import torch
    import transformers

    output_dir.mkdir(parents=True)
    for name in MODELING_FILES:
        shutil.copyfile(HF_ASSETS_DIR / name, output_dir / name)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"):
        shutil.copyfile(TOKENIZER_DIR / name, output_dir / name)
    tokenizer = transformers.AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "domynedge",
                "auto_map": AUTO_MAP,
                "vocab_size": len(tokenizer),
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "max_position_embeddings": 2048,
                "position_layers": ["nope", "rope", "rope", "nope"],
                "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "sliding_window": 33,
                "head_sizes": [64, 32, 32, 64],
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
                "bos_token_id": tokenizer.bos_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
        )
    )
    config = transformers.AutoConfig.from_pretrained(output_dir, trust_remote_code=True)
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    # The default initialization gives near-uniform predictions, which hide conversion errors. Unit-variance layer
    # outputs and a 0.25 embedding scale give a model whose predictions depend on every layer.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name:
                parameter.copy_(1.0 + 0.1 * torch.randn_like(parameter))
            elif "embed" in name:
                parameter.normal_(0.0, 0.25)
            else:
                parameter.normal_(0.0, parameter.shape[1] ** -0.5)
    model.to(torch.bfloat16).save_pretrained(output_dir)
    return output_dir


def read_rows(*, with_long_rows=False):
    """The continuation cases, optionally with three longer ones made from them that reach past the tiny window."""
    rows = [json.loads(line) for line in CONTINUATION_CASES.read_text().splitlines()]
    if with_long_rows:
        words = " ".join(row["prefix"] + row["continuation"] for row in rows).split()
        for i, start in enumerate((0, 60, 120)):
            chunk = words[start : start + 110]
            prefix, continuation = " ".join(chunk[:40]), " " + " ".join(chunk[40:])
            rows.append({"id": f"long_{i}", "prefix": prefix, "continuation": continuation})
    return rows


def read_cases(tokenizer, rows):
    """The cases as (id, prefix, continuation, prefix ids, continuation ids), with the BOS written on the prefix.

    The bundle has no start token (see `convert.py`), so the runtime scores exactly these ids, as the HF model does.
    """
    for row in rows:
        prefix = (tokenizer.bos_token or "") + row["prefix"]
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        target_ids = tokenizer.encode(row["continuation"], add_special_tokens=False)
        yield row["id"], prefix, row["continuation"], prefix_ids, target_ids


def load_source_model(checkpoint_dir: pathlib.Path):
    """The HF model in BF16, the dtype of the export."""
    import torch
    import transformers

    return transformers.AutoModelForCausalLM.from_pretrained(
        checkpoint_dir, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()


def source_logprobs(model, cases) -> list:
    """HF log-probabilities of the next token at each continuation position, teacher-forced after the prefix.

    One array per case, of shape (continuation tokens, vocabulary).
    """
    import torch

    logprobs = []
    with torch.inference_mode():
        for _, _, _, prefix_ids, target_ids in cases:
            logits = model(torch.tensor([prefix_ids + target_ids]), use_cache=False).logits
            logprobs.append(logits[0, len(prefix_ids) - 1 : -1].float().log_softmax(-1).numpy())
    return logprobs


def open_engine(bundle: pathlib.Path, max_num_tokens: int, cache_dir: pathlib.Path):
    """A LiteRT-LM engine on the CPU. `cache_dir` receives the runtime's weight cache, about the size of the bundle."""
    litert_lm = pytest.importorskip("litert_lm")

    cache_dir.mkdir(exist_ok=True)
    return litert_lm.Engine(
        str(bundle),
        backend=litert_lm.Backend.CPU(thread_count=2),
        max_num_tokens=max_num_tokens,
        cache_dir=str(cache_dir),
    )


def runtime_token_logprobs(engine, cases) -> list:
    """LiteRT-LM's log-probability of each continuation token, scored after prefilling its prefix, on the same ids."""
    import numpy as np

    logprobs = []
    for name, prefix, continuation, prefix_ids, target_ids in cases:
        assert engine.tokenize(prefix) == prefix_ids, f"the bundle tokenizes the prefix of {name} differently"
        assert engine.tokenize(continuation) == target_ids, f"the bundle tokenizes {name} differently"
        with engine.create_session(apply_prompt_template=False) as session:
            session.run_prefill([prefix])
            result = session.run_text_scoring([continuation], store_token_lengths=True)
        assert result.token_lengths == [len(target_ids)]
        logprobs.append(np.array(result.token_scores[0]))
    return logprobs


class BundleDecoder:
    """The embedder and decoder models of a bundle, run with LiteRT directly, for their full next-token logits.

    LiteRT-LM's Python API returns only the log-probability of a target token, so the distributions over the
    vocabulary come from the bundle's own models: each token goes through the embedder, then the decode signature,
    with the KV cache passed from one call to the next. The tiny model test checks the result against LiteRT-LM's own
    scores. With integer compute (the INT4 recipe), the runtime's prefill signatures round differently from this
    token-by-token decoding.
    """

    def __init__(self, bundle: pathlib.Path):
        import io

        import numpy as np

        compiled_model = pytest.importorskip("ai_edge_litert.compiled_model")
        litertlm_peek = pytest.importorskip("litert_lm_builder.litertlm_peek")

        sections = litertlm_peek.read_litertlm_header(str(bundle), io.StringIO()).SectionMetadata()
        models = {}
        with bundle.open("rb") as stream:
            for i in range(sections.ObjectsLength()):
                section = sections.Objects(i)
                model_type = litertlm_peek.get_model_type(section)
                if model_type in ("tf_lite_prefill_decode", "tf_lite_embedder"):
                    stream.seek(section.BeginOffset())
                    data = stream.read(section.EndOffset() - section.BeginOffset())
                    models[model_type] = compiled_model.CompiledModel.from_buffer(data)
        self.decoder, self.embedder = models["tf_lite_prefill_decode"], models["tf_lite_embedder"]

        inputs = self.decoder.get_input_tensor_details("decode")
        outputs = self.decoder.get_output_tensor_details("decode")
        self.kv_cache_shapes = {name: details["shape"] for name, details in inputs.items() if name.startswith("kv_")}
        self.cache_length = inputs["mask"]["shape"][-1]
        self.hidden_size = inputs["embeddings"]["shape"][-1]
        self.vocab_size = outputs["logits"]["shape"][-1]
        self.masked = np.finfo(np.float32).min

        def decode_buffer(name):
            return self.decoder.create_input_buffer_by_name("decode", name)

        self.token_ids = self.embedder.create_input_buffer_by_name("embedder", "token_ids")
        self.embedding = self.embedder.create_output_buffer_by_name("embedder", "embeddings")
        self.inputs = {name: decode_buffer(name) for name in ("embeddings", "input_pos", "mask")}
        self.logits = self.decoder.create_output_buffer_by_name("decode", "logits")
        # The cache one call reads and the cache it writes, swapped after every token.
        self.caches = [{name: decode_buffer(name) for name in self.kv_cache_shapes} for _ in range(2)]

    def logprobs(self, token_ids):
        """Log-probabilities of the next token after each prefix of `token_ids`, of shape (tokens, vocabulary)."""
        import numpy as np

        ml_dtypes = pytest.importorskip("ml_dtypes")

        assert len(token_ids) <= self.cache_length, f"{len(token_ids)} tokens exceed the cache ({self.cache_length})"
        for cache in self.caches:
            for name, buffer in cache.items():
                buffer.write(np.zeros(math.prod(self.kv_cache_shapes[name]), dtype=ml_dtypes.bfloat16))
        rows = []
        for position, token in enumerate(token_ids):
            self.token_ids.write(np.array([[token]], dtype=np.int32))
            self.embedder.run_by_name("embedder", {"token_ids": self.token_ids}, {"embeddings": self.embedding})
            self.inputs["embeddings"].write(self.embedding.read(self.hidden_size, np.float32))
            self.inputs["input_pos"].write(np.array([position], dtype=np.int32))
            # Each token attends to the cache up to its own position.
            mask = np.full(self.cache_length, self.masked, dtype=np.float32)
            mask[: position + 1] = 0.0
            self.inputs["mask"].write(mask)
            source, target = self.caches[position % 2], self.caches[(position + 1) % 2]
            self.decoder.run_by_name("decode", {**self.inputs, **source}, {"logits": self.logits, **target})
            logits = self.logits.read(self.vocab_size, np.float32).astype(np.float64)
            shifted = logits - logits.max()
            rows.append(shifted - np.log(np.exp(shifted).sum()))
        return np.stack(rows)


def bundle_logprobs(decoder: BundleDecoder, cases) -> list:
    """The bundle's log-probabilities of the next token at each continuation position, as `source_logprobs`."""
    return [
        decoder.logprobs(prefix_ids + target_ids[:-1])[len(prefix_ids) - 1 :]
        for _, _, _, prefix_ids, target_ids in cases
    ]


def assert_top_k_agreement(cases, source, bundle, tokenizer, top_k: int = 5) -> None:
    """At every continuation position, each side's most likely token is in the other's `top_k`.

    The check `test_deployed_checkpoint.py` makes between the HF references and vLLM.
    """
    import numpy as np

    for (name, _, _, prefix_ids, target_ids), source_rows, bundle_rows in zip(cases, source, bundle, strict=True):
        for offset, (source_row, bundle_row) in enumerate(zip(source_rows, bundle_rows, strict=True)):
            source_token, bundle_token = int(np.argmax(source_row)), int(np.argmax(bundle_row))
            source_rank_in_bundle = 1 + int((bundle_row > bundle_row[source_token]).sum())
            bundle_rank_in_source = 1 + int((source_row > source_row[bundle_token]).sum())
            failure = None
            if source_rank_in_bundle > top_k:
                failure = f"HF top {tokenizer.decode([source_token])!r} is the bundle's rank {source_rank_in_bundle}"
            if bundle_rank_in_source > top_k:
                failure = f"bundle top {tokenizer.decode([bundle_token])!r} is HF's rank {bundle_rank_in_source}"
            if failure is not None:
                preceding = tokenizer.decode((prefix_ids + target_ids)[: len(prefix_ids) + offset])[-80:]
                pytest.fail(f"{name}, token {offset} after {preceding!r}: {failure} (top {top_k})")


def top1_agreement(source, bundle) -> float:
    """Share of positions where the source and the bundle have the same most likely next token."""
    import numpy as np

    agreements = [(np.argmax(s, -1) == np.argmax(b, -1)) for s, b in zip(source, bundle, strict=True)]
    return float(np.concatenate(agreements).mean())


def continuation_nll(logprobs, cases) -> list[float]:
    """Summed loss of each continuation, from per-position log-probabilities over the vocabulary."""
    import numpy as np

    return [
        -float(rows[np.arange(len(target_ids)), target_ids].sum())
        for rows, (*_, target_ids) in zip(logprobs, cases, strict=True)
    ]


@requires_litert
def test_tiny_model_conversion(tmp_path):
    """Without quantization, the bundle predicts what the HF model predicts, past the sliding window too.

    Quantization is turned off so the comparison measures the conversion alone: on random weights the INT4 error is
    larger than the effect of a conversion bug. Checked on every continuation token:
    - LiteRT-LM's continuation loss per case. BF16 rounding moves it by up to 0.04 nats per token on these cases
      (0.006 on the long ones), while dropping the sliding window moves the long ones by 0.14 to 0.18.
    - The bundle's decoder against LiteRT-LM's own scores (within 0.02 nats per token), then each side's most likely
      next token in the other's top 5, as `test_deployed_checkpoint.py` checks vLLM.
    - Greedy decoding with LiteRT-LM, which must give HF's greedy text until HF meets a near tie. Random weights have
      near-flat predictions, so the texts can part after a few tokens.
    """
    import numpy as np
    import torch
    import transformers

    litert_lm = pytest.importorskip("litert_lm")

    model_dir = build_tiny_checkpoint(tmp_path / "hf")
    output_dir = tmp_path / "litert"
    convert.main(
        [
            f"--model-dir={model_dir}",
            f"--output-dir={output_dir}",
            "--cache-length=512",
            "--prefill-lengths=128",
            "--prefill-lengths=256",
            "--quantization-recipe=none",
        ],
        standalone_mode=False,
    )
    bundle = output_dir / "model.litertlm"
    assert bundle.is_file()
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    cases = list(read_cases(tokenizer, read_rows(with_long_rows=True)))
    sliding_window = json.loads((model_dir / "config.json").read_text())["sliding_window"]
    assert max(len(prefix_ids) + len(target_ids) for *_, prefix_ids, target_ids in cases) > 4 * sliding_window

    model = load_source_model(model_dir)
    source = source_logprobs(model, cases)
    with open_engine(bundle, max_num_tokens=512, cache_dir=tmp_path / "cache") as engine:
        runtime = runtime_token_logprobs(engine, cases)
        for (name, *_, target_ids), source_loss, runtime_scores in zip(
            cases, continuation_nll(source, cases), runtime, strict=True
        ):
            assert np.isfinite(runtime_scores).all(), name
            difference = abs(-runtime_scores.sum() - source_loss) / len(target_ids)
            limit = 0.05 if name.startswith("long_") else 0.1
            assert difference <= limit, f"{name}: the bundle's loss differs by {difference:.3f} nats per token"

        decoded = bundle_logprobs(BundleDecoder(bundle), cases)
        for (name, *_, target_ids), rows, runtime_scores in zip(cases, decoded, runtime, strict=True):
            drift = np.abs(rows[np.arange(len(target_ids)), target_ids] - runtime_scores).max()
            assert drift <= 0.05, f"{name}: the bundle's decoder is {drift:.3f} nats from LiteRT-LM's scores"
        assert_top_k_agreement(cases, source, decoded, tokenizer)

        greedy = litert_lm.SamplerConfig(top_k=1, temperature=0.0, seed=0)
        compared_tokens = 0
        for name, prefix, _, prefix_ids, _ in cases:
            with torch.inference_mode():
                # transformers' stubs type a remote-code model as missing parts of the generation protocol.
                output = model.generate(  # pyright: ignore[reportAttributeAccessIssue]
                    torch.tensor([prefix_ids]),
                    max_new_tokens=16,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
            generated = output.sequences[0, len(prefix_ids) :].tolist()
            # Compare up to HF's first near tie between its top two tokens.
            gaps = [float(step[0].float().log_softmax(-1).topk(2).values.diff().abs()) for step in output.scores]
            compared = next((i for i, gap in enumerate(gaps) if gap < NEAR_TIE), len(generated))
            compared_tokens += compared
            with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=16) as s:
                s.run_prefill([prefix])
                text = s.run_decode().texts[0]
            # A token can end inside a UTF-8 character, which decodes to U+FFFD on its own.
            expected = tokenizer.decode(generated[:compared]).rstrip("\ufffd")
            assert text.startswith(expected), f"{name}: LiteRT-LM generated {text!r}, HF {expected!r} first"
        # 81 of the 368 generated tokens come before a near tie with this seed; the check must not become empty.
        assert compared_tokens >= 40, f"only {compared_tokens} greedy tokens came before a near tie"


@requires_litert
def test_domyn_edge_sft_continuation_loss(tmp_path):
    """The INT4 bundle of the released checkpoint stays close to its BF16 source and answers as it does.

    Checked: the continuation loss LiteRT-LM adds (at most MAX_NLL_INCREASE nats per token), the share of
    continuation tokens where the bundle's most likely next token is the source's (at least MIN_TOP1_AGREEMENT), and
    LiteRT-LM's greedy answers to CHAT_PROMPTS, through the packaged chat template and stop token, which must be the
    source's greedy answers with reasoning off.

    Needs `domyn/Domyn-Edge-SFT` at SFT_REVISION, in the local Hugging Face cache or in the directory named by the
    DOMYN_EDGE_SFT_DIR environment variable (`hf download --local-dir`). The export needs tens of GiB of RAM and four
    times the weights' size plus 2 GiB of free disk.
    """
    import huggingface_hub
    import torch
    import transformers

    litert_lm = pytest.importorskip("litert_lm")

    if "DOMYN_EDGE_SFT_DIR" in os.environ:
        snapshot = pathlib.Path(os.environ["DOMYN_EDGE_SFT_DIR"])
    else:
        try:
            snapshot = pathlib.Path(
                huggingface_hub.snapshot_download(SFT_REPO, revision=SFT_REVISION, local_files_only=True)
            )
        except huggingface_hub.errors.LocalEntryNotFoundError:
            pytest.skip(f"{SFT_REPO} at {SFT_REVISION} is not in the local Hugging Face cache")
    # The limits were set on these weights.
    for name, expected in SFT_WEIGHTS_SHA256.items():
        with (snapshot / name).open("rb") as weights:
            assert hashlib.file_digest(weights, "sha256").hexdigest() == expected, f"{name} is not at {SFT_REVISION}"

    output_dir = tmp_path / "litert"
    convert.main([f"--model-dir={snapshot}", f"--output-dir={output_dir}"], standalone_mode=False)
    bundle = output_dir / "model.litertlm"
    tokenizer = transformers.AutoTokenizer.from_pretrained(snapshot, trust_remote_code=True)
    cases = list(read_cases(tokenizer, read_rows()))
    model = load_source_model(snapshot)
    source = source_logprobs(model, cases)

    with open_engine(bundle, max_num_tokens=512, cache_dir=tmp_path / "cache") as engine:
        runtime = runtime_token_logprobs(engine, cases)
        greedy = litert_lm.SamplerConfig(top_k=1, temperature=0.0, seed=0)
        answers = []
        for prompt in CHAT_PROMPTS:
            with engine.create_conversation(sampler_config=greedy, max_output_tokens=48) as chat:
                answers.append(str(chat.send_message(prompt)).strip())

    tokens = sum(len(target_ids) for *_, target_ids in cases)
    increase = (-sum(float(scores.sum()) for scores in runtime) - sum(continuation_nll(source, cases))) / tokens
    assert increase <= MAX_NLL_INCREASE, (
        f"the bundle's continuation loss is {increase:+.3f} nats per token over the BF16 source "
        f"(limit {MAX_NLL_INCREASE}, over {tokens} tokens)"
    )

    agreement = top1_agreement(source, bundle_logprobs(BundleDecoder(bundle), cases))
    assert agreement >= MIN_TOP1_AGREEMENT, (
        f"the bundle's most likely next token is the source's at {agreement:.1%} of {tokens} continuation tokens "
        f"(limit {MIN_TOP1_AGREEMENT:.0%})"
    )

    for prompt, answer in zip(CHAT_PROMPTS, answers, strict=True):
        messages = [{"role": "user", "content": prompt}]
        prompt_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False
        )
        with torch.inference_mode():
            output = model.generate(  # pyright: ignore[reportAttributeAccessIssue]
                torch.tensor([list(prompt_ids)]),
                max_new_tokens=48,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
            )
        expected = tokenizer.decode(output[0, len(prompt_ids) :], skip_special_tokens=True).strip()
        assert answer == expected, f"{prompt!r}: LiteRT-LM answered {answer!r}, the source {expected!r}"
