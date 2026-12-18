# HuggingFace to LiteRT-LM Conversion

[`convert.py`](convert.py) converts a DomynEdge HuggingFace checkpoint, such as
[`domyn/Domyn-Edge-SFT`](https://huggingface.co/domyn/Domyn-Edge-SFT) or the output of
[`scripts/huggingface/convert.py`](../huggingface/convert.py), into a single `.litertlm` bundle for offline CPU
inference with [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM), for example on an Android phone.

## Overview

The script runs the `export_hf` pipeline of [LiteRT Torch](https://github.com/google-ai-edge/litert-torch) with
these settings:

| Setting | Value |
| --- | --- |
| Modeling | The checkpoint's own modeling code (`trust_remote_code`), so the bundle is traced from the model it is compared with |
| Signatures | Prefill of 128 and 1,024 tokens, and decode |
| KV cache | 2,048 tokens, the bundle's limit for prompt and answer together |
| Decoder weights | INT4, blockwise (block 32), symmetric (OCTAV), from [`quantization_recipe.json`](quantization_recipe.json) |
| Embeddings | INT8, channelwise, in a separate embedder model (inside the decoder, the recipe would leave the table in BF16) |
| Precision | Exported in BF16 (`model_dtype`), with a BF16 KV cache; the decoder takes FP32 embeddings and returns FP32 logits |
| Chat template | ChatML with the Domyn Edge system prompt, reasoning off ([`chat_template.jinja`](chat_template.jinja)) |
| Stop token | The tokenizer's end-of-turn token |
| Start token | None: LiteRT-LM prepends the start token to every prompt, and the chat template already opens with `<|im_start|>`, the SFT tokenizer's BOS |

The script writes the bundle metadata (the chat template, the stop and pad tokens and the token limit) itself, with
LiteRT Torch's `litert_lm_llm_metadata_override`. The metadata LiteRT Torch builds is wrong for this checkpoint in two
ways: it takes the stop token from the generation config it derives from `config.json`, which declares no token ids,
so the runtime refuses to create a session; and it declares `<|im_start|>`, the tokenizer's BOS, as the start token
because the chat template opens with it, so the runtime would prepend a second one to every prompt. The override
replaces LiteRT Torch's metadata as a whole, so the script writes the stop token too, from the tokenizer.

After packaging, the script reads the bundle metadata back and fails if the chat template, the start and stop tokens
or the token limit are not the expected ones.

## Installation

LiteRT Torch supports Linux only ([litert-torch#569](https://github.com/google-ai-edge/litert-torch/issues/569)),
and it pins a torch release, so its toolchain is the `litert` dependency group, installed instead of the project's
torch nightly. On Linux x86_64:

```bash
UV_PROJECT_ENVIRONMENT=.venv-litert uv sync --no-group torch-nightly --group litert
```

On macOS (arm64), use the Linux image of [`Dockerfile`](Dockerfile), which installs the locked group at build time.
With [Podman](https://podman.io/), from the repository root (the root `.dockerignore` keeps the build context to
`pyproject.toml` and `uv.lock`):

```bash
podman build --platform linux/amd64 -f scripts/litert/Dockerfile -t domyn-forge-litert .
```

Build it again when `uv.lock` changes. The image runs the repository mounted at `/work` and shares the Hugging Face
cache with the host; its environment is in `/opt/venv` and does not touch `.venv`:

```bash
podman run --rm -it --platform linux/amd64 \
    -v "$PWD":/work \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    domyn-forge-litert
```

Docker takes the same commands. The export of `Domyn-Edge-SFT` peaks at 27 GiB of memory while the decoder is
quantized, more than a default Podman machine has: give it 32 GiB with `podman machine set --memory 32768` before
starting the machine. Under Rosetta it takes about 15 minutes on an M4 Pro. The export deletes about 26 GiB of
temporary files at the end; on a shared host directory the virtual machine keeps them allocated until its page
cache is dropped (`echo 3 > /proc/sys/vm/drop_caches` in a privileged container) or it restarts.

## Usage

In the environment above (in the container, drop `UV_PROJECT_ENVIRONMENT`, which the image sets):

```bash
hf download domyn/Domyn-Edge-SFT --revision d4b028edf7fc895a7e2e41df7d46cdafb40fb56e --local-dir Domyn-Edge-SFT
UV_PROJECT_ENVIRONMENT=.venv-litert uv run --no-sync python scripts/litert/convert.py \
    --model-dir Domyn-Edge-SFT \
    --output-dir Domyn-Edge-SFT-litert
```

The revision is the first with this repository's v5 modeling files (`assets/domyn-edge/hf`). The earlier ones attend
with variable-length flash attention, whose `torch.nonzero` the export cannot trace; the weights are the same.

The output directory holds `model.litertlm` and `llm_metadata.pb`, the packaged metadata. The script refuses to start
with less than four times the checkpoint's weights plus 2 GiB free on the output volume: the export keeps the exported
decoder, its quantized copy and the bundle on disk at the same time.

LiteRT Torch loads the tokenizer without `trust_remote_code`, so in a terminal transformers asks whether to run the
checkpoint's custom code. Either answer is fine (the tokenizer has none), and the prompt times out after 15 seconds.

### Parameters

- `--model-dir`: Directory with the HF checkpoint (`config.json`, the modeling files, safetensors weights and the
  tokenizer files)
- `--output-dir`: New directory for the bundle; the script refuses an existing one
- `--cache-length`: KV cache length, the most prompt and generated tokens one conversation can hold (default: 2048)
- `--prefill-lengths`: Prefill signature lengths, at most the cache length; repeat the option for several (default:
  128 and 1024)
- `--quantization-recipe`: A [LiteRT Quantizer](https://github.com/google-ai-edge/LiteRT/tree/main/litert/python/quantizer)
  recipe, or `none` for an unquantized bundle (default: [`quantization_recipe.json`](quantization_recipe.json))

## Running the bundle

With the `litert-lm-api` package of the same environment:

```python
import pathlib

import litert_lm

# The first load writes a weight cache of about the bundle's size here; later loads reuse it.
cache_dir = pathlib.Path("litert-cache")
cache_dir.mkdir(exist_ok=True)
with litert_lm.Engine(
    "Domyn-Edge-SFT-litert/model.litertlm",
    backend=litert_lm.Backend.CPU(thread_count=2),
    max_num_tokens=2048,
    cache_dir=str(cache_dir),
) as engine:
    with engine.create_conversation() as chat:
        reply = chat.send_message("What is the capital of France? Answer briefly.")
        print("".join(item.text for item in reply.contents if hasattr(item, "text")))
```

`litert-lm-api` has wheels for macOS arm64 too, so a bundle exported in the container runs on the host. On Android, load
the bundle in [Google AI Edge Gallery](https://github.com/google-ai-edge/gallery) or with the LiteRT-LM runtime, on
the CPU backend. Use the CPU backend on desktop too: the macOS WebGPU backend rejects the BF16 tensors in the bundle's
attention.

## Tests

[`tests/test_litert_conversion.py`](../../tests/test_litert_conversion.py) checks the options and the packaged chat
template on CPU. With the LiteRT toolchain, it compares an unquantized bundle of a random 4-layer DomynEdge with the
HF model (continuation loss, each side's most likely next token in the other's top 5 at every position, and greedy
decoding), and the INT4 bundle of the released checkpoint with its BF16 source. See
[tests/README.md](../../tests/README.md).

On the released checkpoint (revision `d4b028e`), on the 20 continuation cases (259 tokens), the 2.35 GiB INT4 bundle:

| Check | Measured | Test limit |
| --- | --- | --- |
| Continuation loss added over the BF16 source | 0.163 nats per token (perplexity 6.62 to 7.79) | 0.2 |
| Tokens where the most likely next token is the source's | 81.5% (211 of 259) | 75% |
| Tokens where the source's most likely token is in the bundle's top 5 | 98.8% (256 of 259) | — |
| Greedy answers to six short questions, through the chat template | All six are the source's | All six |

The recipe computes in integers, so LiteRT-LM's prefill signatures and its token-by-token decoding round
differently: on single tokens of this bundle, the two differ by up to 1.2 nats, against 0.02 without quantization.
The top-token agreement is measured with decoding only.
