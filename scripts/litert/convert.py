# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace to LiteRT-LM Model Conversion Script.

This script converts a DomynEdge HuggingFace checkpoint, such as `domyn/Domyn-Edge-SFT` or the output of
`scripts/huggingface/convert.py`, into a single `.litertlm` bundle for on-device CPU inference with
LiteRT-LM (https://github.com/google-ai-edge/LiteRT-LM).

It runs LiteRT Torch's `export_hf` with fixed settings:
- The checkpoint is traced with its own modeling code (`trust_remote_code`), with prefill signatures and a
  fixed-size KV cache
- The decoder weights are quantized to INT4 (blockwise, 32) and the embedding table to INT8, with
  `quantization_recipe.json`
- The decoder, the embedder, the tokenizer and the bundle metadata (the stop token, no start token and
  `chat_template.jinja`) are packaged into `model.litertlm`

After packaging, the script reads the metadata back and fails if the chat template, the start and stop tokens
or the token limit are not the expected ones.

Usage:
    python convert.py --model-dir <path-to-hf-checkpoint> --output-dir <output-directory>
"""

import io
import json
import pathlib
import shutil

import click
import rich
import rich.console
import rich.json
import rich.panel

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
# Linear layers: INT4 weights in blocks of 32 (OCTAV). Embedding table: INT8 per channel.
QUANTIZATION_RECIPE = SCRIPT_DIR / "quantization_recipe.json"
# ChatML with the Domyn Edge system prompt. The assistant turn opens with an empty reasoning block, so the model
# answers directly, as with `enable_thinking=False` in the HF chat template.
CHAT_TEMPLATE = SCRIPT_DIR / "chat_template.jinja"


def write_llm_metadata(tokenizer, cache_length, path):
    """Write the `LlmMetadata` to package in the bundle: the chat template, the stop and pad tokens, the token limit.

    The metadata LiteRT Torch builds is wrong for this checkpoint in two ways. It takes the stop token from the
    generation config it derives from `config.json`, which declares no token ids, so the bundle has no stop token and
    the runtime refuses to create a session. And it declares `<|im_start|>`, the tokenizer's BOS, as the start token
    because the chat template opens with it, so the runtime would prepend a second one to every prompt. The override
    replaces LiteRT Torch's metadata as a whole, so it also carries the stop token, from the tokenizer: the same token
    once `config.json` declares it.

    Args:
        tokenizer: The checkpoint's tokenizer, for the stop and pad token ids
        cache_length: KV cache length, the bundle's limit for prompt and generated tokens together
        path: Where to write the serialized metadata
    """
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

    metadata = LlmMetadata()
    metadata.llm_model_type.generic_model.SetInParent()
    metadata.max_num_tokens = cache_length
    metadata.jinja_prompt_template = CHAT_TEMPLATE.read_text()
    metadata.stop_tokens.add().token_ids.ids.append(tokenizer.eos_token_id)
    if tokenizer.pad_token_id is not None:
        metadata.pad_token.token_ids.ids.append(tokenizer.pad_token_id)
    path.write_bytes(metadata.SerializeToString())


def read_bundle_metadata(bundle):
    """Return the `LlmMetadata` packaged in a `.litertlm` bundle."""
    from litert_lm_builder import litertlm_header_schema_py_generated as bundle_schema
    from litert_lm_builder.litertlm_peek import read_litertlm_header
    from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

    header = read_litertlm_header(str(bundle), io.StringIO()).SectionMetadata()
    sections = [
        header.Objects(i)
        for i in range(header.ObjectsLength())
        if header.Objects(i).DataType() == bundle_schema.AnySectionDataType.LlmMetadataProto
    ]
    if len(sections) != 1:
        msg = f"Expected exactly one LlmMetadata section in {bundle}, found {len(sections)}"
        raise RuntimeError(msg)
    with bundle.open("rb") as stream:
        stream.seek(sections[0].BeginOffset())
        return LlmMetadata.FromString(stream.read(sections[0].EndOffset() - sections[0].BeginOffset()))


def check_bundle_metadata(bundle, eos_token_id, cache_length):
    """Fail if the packaged chat template, start and stop tokens or token limit are not the expected ones.

    Raises:
        RuntimeError: Listing every unexpected setting.
    """
    metadata = read_bundle_metadata(bundle)
    problems = []
    if metadata.jinja_prompt_template != CHAT_TEMPLATE.read_text():
        problems.append(f"the packaged chat template differs from {CHAT_TEMPLATE.name}")
    if metadata.HasField("start_token"):
        problems.append(f"the runtime would prepend a start token to the template: {metadata.start_token}")
    if not any(list(stop.token_ids.ids) == [eos_token_id] for stop in metadata.stop_tokens):
        problems.append(f"the end-of-turn token {eos_token_id} is not a stop token")
    if metadata.max_num_tokens != cache_length:
        problems.append(f"the token limit is {metadata.max_num_tokens}, not the cache length {cache_length}")
    if problems:
        raise RuntimeError("Bundle metadata check failed: " + "; ".join(problems))


def export_bundle(console, model_dir, output_dir, cache_length, prefill_lengths, quantization_recipe):
    """Export the checkpoint to `output_dir/model.litertlm` and check its metadata.

    Args:
        console: Rich console for progress output
        model_dir: Path to the HF checkpoint
        output_dir: Path of the output directory, which must not exist
        cache_length: KV cache length, which is also the bundle's maximum number of tokens
        prefill_lengths: Lengths of the prefill signatures
        quantization_recipe: Path of the quantization recipe, or `none` for an unquantized bundle

    Returns:
        The path of the bundle.
    """
    import transformers
    from litert_torch.generative.export_hf.export import export

    # The checkpoint's config names its own classes, so loading the tokenizer prompts for remote code otherwise.
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    output_dir.mkdir(parents=True)
    metadata = output_dir / "llm_metadata.pb"
    write_llm_metadata(tokenizer, cache_length, metadata)
    console.print("Exporting to LiteRT-LM (this takes a while)...")
    export(
        model=str(model_dir),
        output_dir=str(output_dir),
        task="text_generation",
        trust_remote_code=True,
        model_dtype="bfloat16",
        use_v2=True,
        delete_in_memory_params=True,
        prefill_lengths=prefill_lengths,
        cache_length=cache_length,
        quantization_recipe=quantization_recipe,
        # The embedding table is quantized only in a separate embedder model: inside the decoder, the recipe leaves it
        # in BF16 (a 4-layer test model gives a 57.5 MiB bundle instead of 26.7 MiB, with the same continuation loss).
        externalize_embedder=True,
        single_token_embedder=True,
        litert_lm_llm_metadata_override=str(metadata),
        bundle_litert_lm=True,
    )
    bundle = output_dir / "model.litertlm"
    console.print("Checking bundle metadata...", end="")
    check_bundle_metadata(bundle, tokenizer.eos_token_id, cache_length)
    console.print("done.")
    return bundle


def check_inputs(model_dir, output_dir, cache_length, prefill_lengths, quantization_recipe):
    """Validate the options before the export starts.

    Raises:
        click.BadParameter: On an option the export cannot use.
    """
    if output_dir.exists():
        msg = f"{output_dir} already exists; choose a new output directory"
        raise click.BadParameter(msg, param_hint="--output-dir")
    if min(prefill_lengths) < 1 or max(prefill_lengths) > cache_length:
        msg = f"Prefill lengths must be between 1 and the cache length ({cache_length})"
        raise click.BadParameter(msg, param_hint="--prefill-lengths")
    max_positions = json.loads((model_dir / "config.json").read_text())["max_position_embeddings"]
    if cache_length > max_positions:
        msg = f"The cache length exceeds the checkpoint's context limit ({max_positions})"
        raise click.BadParameter(msg, param_hint="--cache-length")
    if quantization_recipe != "none" and not pathlib.Path(quantization_recipe).is_file():
        msg = f"No such quantization recipe: {quantization_recipe}"
        raise click.BadParameter(msg, param_hint="--quantization-recipe")
    # The export keeps the exported decoder, its quantized copy and the bundle on disk at the same time.
    existing_parent = next(path for path in output_dir.parents if path.is_dir())
    weight_bytes = sum(path.stat().st_size for path in model_dir.glob("*.safetensors"))
    required = 4 * weight_bytes + 2 * 1024**3
    if shutil.disk_usage(existing_parent).free < required:
        msg = f"Allow at least {required / 1024**3:.1f} GiB free on the output volume"
        raise click.BadParameter(msg, param_hint="--output-dir")


@click.command()
@click.option(
    "--model-dir",
    "model_dir",
    type=click.Path(exists=True, file_okay=False),
    required=True,
    help="Input directory with the HF checkpoint.",
)
@click.option(
    "--output-dir", "output_dir", type=click.Path(), required=True, help="New output directory for the bundle."
)
@click.option(
    "--cache-length",
    "cache_length",
    type=int,
    default=2048,
    help="KV cache length, the maximum number of prompt and generated tokens (default: 2048).",
)
@click.option(
    "--prefill-lengths",
    "prefill_lengths",
    type=int,
    multiple=True,
    default=(128, 1024),
    help="Prefill signature lengths, repeat the option for several (default: 128 and 1024).",
)
@click.option(
    "--quantization-recipe",
    "quantization_recipe",
    default=str(QUANTIZATION_RECIPE),
    help="LiteRT Quantizer recipe (JSON), or `none` for an unquantized bundle (default: quantization_recipe.json).",
)
def main(model_dir, output_dir, cache_length, prefill_lengths, quantization_recipe):
    """Convert a DomynEdge HF checkpoint to an INT4 LiteRT-LM bundle.

    Args:
        model_dir: Path to the HF checkpoint directory
        output_dir: Path where the bundle will be saved
        cache_length: KV cache length
        prefill_lengths: Prefill signature lengths
        quantization_recipe: Path of the quantization recipe, or `none`
    """
    console = rich.console.Console()
    console.log("Starting conversion from HF to LiteRT-LM with the following parameters:")
    console.log(
        rich.panel.Panel.fit(
            rich.json.JSON.from_data(
                {
                    "model_dir": model_dir,
                    "output_dir": output_dir,
                    "cache_length": cache_length,
                    "prefill_lengths": prefill_lengths,
                    "quantization_recipe": quantization_recipe,
                }
            )
        )
    )

    model_dir = pathlib.Path(model_dir).resolve()
    output_dir = pathlib.Path(output_dir).resolve()
    prefill_lengths = sorted(set(prefill_lengths))
    check_inputs(model_dir, output_dir, cache_length, prefill_lengths, quantization_recipe)

    bundle = export_bundle(console, model_dir, output_dir, cache_length, prefill_lengths, quantization_recipe)
    console.log(f"Conversion completed successfully: {bundle} ({bundle.stat().st_size / 1024**3:.2f} GiB).")


if __name__ == "__main__":
    main()
