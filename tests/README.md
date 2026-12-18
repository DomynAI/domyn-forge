# Tests

```bash
uv run pytest
```

Tests that need a GPU are skipped when CUDA is not available, so in CI
(the pre-commit `pytest` hook) only covers the CPU tests:

| File | CPU | GPU only |
| --- | --- | --- |
| [`test_domynedge.py`](test_domynedge.py) | Flavor configs, weight tying, state dict adapter, `update_from_config` checks, sharding configs | Forward: varlen vs flex parity (logits and gradients), causality, packed documents, sliding window |
| [`test_token_datasets.py`](test_token_datasets.py) | Pretokenized `*.arrow` dataset and dataloader: causal shift and padding, loss masking with and without `token_type_ids`, shuffling, exact resume, data-parallel splits, `drop_last`, `max_docs_per_batch` | — |
| [`test_hf_conversion.py`](test_hf_conversion.py) | Converted config: head sizes, RoPE, layer types and sliding window | DCP -> HF conversion gives the torchtitan residual stream and logits, with every attention implementation; packed documents |
| [`test_hf_generation.py`](test_hf_generation.py) | — | HF model behaviour on the debug model: chunked prefill with and without a mask, hidden states, `use_cache` and `return_dict` |
| [`test_deployed_checkpoint.py`](test_deployed_checkpoint.py) | — | The released `domyn/Domyn-Edge-SFT` weights, converted with the current modeling, reproduce the recorded reference completions with every HF attention implementation and with vLLM (see below) |
| [`test_litert_conversion.py`](test_litert_conversion.py) | Option checks, the packaged chat template renders the SFT template's prompt with thinking off. With the LiteRT toolchain: an unquantized HF -> LiteRT-LM conversion of a random 4-layer model gives the HF continuation loss, past the sliding window too; the bundle's most likely next token is in HF's top 5 and the reverse at every position, and greedy decoding with LiteRT-LM gives HF's text until a near tie; the INT4 bundle of the released `domyn/Domyn-Edge-SFT` adds at most `MAX_NLL_INCREASE` nats per token of continuation loss over the BF16 source, agrees with its top token on at least `MIN_TOP1_AGREEMENT` of the positions and gives its greedy chat answers (see below) | — |
| [`test_dataloader_restore.py`](test_dataloader_restore.py) | — | **Integration, 4 GPUs.** DomynEdge training resumed from a checkpoint reproduces the batches, losses and validation batches of an uninterrupted run (varlen and flex) |

Integration tests are marked `integration` and are skipped unless 4 GPUs are visible. Select or exclude them with
`-m integration` / `-m "not integration"`.

## Deployed checkpoint

[`test_deployed_checkpoint.py`](test_deployed_checkpoint.py) needs `domyn/Domyn-Edge-SFT` in the local Hugging Face
cache, at the previously recorded completions in
[`assets/domyn_edge_sft_completions.json`](assets/domyn_edge_sft_completions.json).
vLLM uses a separate environment built from the `vllm` dependency group.

Create the vLLM environment once:

```bash
UV_PROJECT_ENVIRONMENT=.venv-vllm uv sync --group vllm --no-group torch-nightly
```

Then, on a GPU node:

```bash
# HF transformers, every attention implementation (vLLM is skipped: it is not installed here)
uv run pytest tests/test_deployed_checkpoint.py -k hf -rfs
# vLLM
UV_PROJECT_ENVIRONMENT=.venv-vllm uv run --no-sync pytest tests/test_deployed_checkpoint.py -k vllm -rfs
```

The references are greedy completions recorded with HF transformers and `torch_varlen`, the training kernel. Record
them again after changing the prompts, the tokenizer or the checkpoint:

```bash
uv run python tests/test_deployed_checkpoint.py
```

## LiteRT conversion

The conversion tests in [`test_litert_conversion.py`](test_litert_conversion.py) run in the LiteRT environment
described in [scripts/litert/README.md](../scripts/litert/README.md#installation) (Linux, the `litert` dependency
group) and are skipped elsewhere:

```bash
UV_PROJECT_ENVIRONMENT=.venv-litert uv run --no-sync pytest tests/test_litert_conversion.py -rs
# or in the container image:
podman run --rm --platform linux/amd64 -v "$PWD":/work -v ~/.cache/huggingface:/root/.cache/huggingface \
    domyn-forge-litert uv run --no-sync pytest tests/test_litert_conversion.py -rs
```

LiteRT-LM's Python API returns the log-probability of a given token only, so the top-k checks read the full
next-token distributions from the bundle's own embedder and decoder models, run with LiteRT token by token. The tiny
model test checks them against LiteRT-LM's own scores.

The released checkpoint test needs `domyn/Domyn-Edge-SFT` at the qualified revision, in the local Hugging Face cache
or in a directory named by `DOMYN_EDGE_SFT_DIR`. It checks the weights' SHA-256 before converting them:

```bash
hf download domyn/Domyn-Edge-SFT --revision d4b028edf7fc895a7e2e41df7d46cdafb40fb56e
# or, in a directory of your choice:
hf download domyn/Domyn-Edge-SFT --revision d4b028edf7fc895a7e2e41df7d46cdafb40fb56e --local-dir Domyn-Edge-SFT
DOMYN_EDGE_SFT_DIR=Domyn-Edge-SFT UV_PROJECT_ENVIRONMENT=.venv-litert uv run --no-sync pytest tests/test_litert_conversion.py -k sft -rs
```

## Running the GPU tests on Leonardo

As an example, to run the GPU tests on [Leonardo HPC](https://docs.hpc.cineca.it/hpc/leonardo.html#leonardo-card),
you can use the following `srun` command:

```bash
srun --account=<account> --partition=boost_usr_prod --qos=boost_qos_dbg \
    --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --time=00:30:00 \
    bash -c 'module load gcc/12.2.0 cuda/12.6 && uv run --no-sync pytest -v -m "not integration" tests/'
```

The integration tests need a node with 4 GPUs:

```bash
srun --account=<account> --partition=boost_usr_prod --qos=boost_qos_dbg \
    --nodes=1 --ntasks=1 --gres=gpu:4 --cpus-per-task=32 --time=00:30:00 \
    bash -c 'module load gcc/12.2.0 cuda/12.6 && uv run --no-sync pytest -v -m integration tests/'
```
