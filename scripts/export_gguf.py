"""Turn an Aether Code (nano2) checkpoint into a GGUF file that llama.cpp can run.

  python -m scripts.export_gguf --checkpoint checkpoints/millelith-aether-2 --output aether-code-f16.gguf
  llama-quantize aether-code-f16.gguf aether-code-q4.gguf Q4_K_M       # about 4 times smaller

The model is a Llama-style design (RMSNorm, SwiGLU, grouped-query attention, RoPE, tied
embeddings), so it uses llama.cpp's "llama" architecture. Two things differ from a Hugging Face
Llama and are handled here:
  - our keys and values sit in one matrix (keys first, then values): it is split in two
  - llama.cpp's llama architecture turns neighbouring pairs of numbers with RoPE, we turn the two
    halves of each head (the Hugging Face layout); the query and key weights are re-ordered the same
    way llama.cpp's own converter does it, so the maths stays identical

The file holds our vocabulary and merges, so llama.cpp can turn token IDs back into text. But
our rule for splitting text into words is not one llama.cpp knows, so it must not tokenize text
itself: the text is turned into token IDs outside (scripts/serve_gguf.py) and llama.cpp only
gets IDs.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from aether.checkpoint import tokenizer_from_dict


def to_interleaved(weight, num_heads):
    """Re-order the rows of a query or key matrix from 'two halves per head' to 'neighbouring pairs'."""
    rows = weight.shape[0]
    return weight.reshape(num_heads, 2, rows // num_heads // 2, *weight.shape[1:]).swapaxes(1, 2).reshape(weight.shape)


def byte_to_unicode():
    """GPT-2's table: every byte becomes a printable character, so a token is a plain string."""
    printable = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table, extra = {}, 0
    for byte in range(256):
        if byte in printable:
            table[byte] = chr(byte)
        else:
            table[byte] = chr(256 + extra)
            extra += 1
    return table


def vocabulary(tokenizer):
    """(token strings, token types, merge strings) in the form llama.cpp's byte-level BPE reads.
    The merges are in our training order, and the token of merge number i is token 256 + i."""
    table = byte_to_unicode()
    spelled = ["".join(table[byte] for byte in token_bytes) for token_bytes in tokenizer.token_bytes]
    special = set(tokenizer.special_token_ids.values())
    tokens, types = [], []
    for token_id, text in enumerate(spelled):
        if token_id in special:
            tokens.append(tokenizer.token_bytes[token_id].decode("utf-8"))  # the name, like <|file|>
            types.append(3)  # control token
        else:
            tokens.append(text)
            types.append(1)  # normal token
    merges = [f"{spelled[first]} {spelled[second]}" for first, second in tokenizer.merges]
    return tokens, types, merges


def convert_tensors(weights, num_layers, num_heads, num_kv_heads, head_size):
    """{our tensor name: array} -> {gguf tensor name: float32 numpy array}"""
    def get(name):
        return np.array(weights[name].astype(mx.float32))

    out = {"token_embd.weight": get("token_embedding.weight"), "output_norm.weight": get("final_norm.weight")}
    kv_rows = num_kv_heads * head_size
    for layer in range(num_layers):
        ours, theirs = f"blocks.{layer}.", f"blk.{layer}."
        packed = get(ours + "attention.keys_values.weight")
        assert packed.shape[0] == 2 * kv_rows, packed.shape
        out[theirs + "attn_norm.weight"] = get(ours + "attention_norm.weight")
        out[theirs + "attn_q.weight"] = to_interleaved(get(ours + "attention.queries.weight"), num_heads)
        out[theirs + "attn_k.weight"] = to_interleaved(packed[:kv_rows], num_kv_heads)
        out[theirs + "attn_v.weight"] = packed[kv_rows:]
        out[theirs + "attn_output.weight"] = get(ours + "attention.output_projection.weight")
        out[theirs + "ffn_norm.weight"] = get(ours + "feed_forward_norm.weight")
        out[theirs + "ffn_gate.weight"] = get(ours + "feed_forward.gate.weight")
        out[theirs + "ffn_up.weight"] = get(ours + "feed_forward.up.weight")
        out[theirs + "ffn_down.weight"] = get(ours + "feed_forward.down.weight")
    return out


def main():
    import gguf

    parser = argparse.ArgumentParser(description="export a nano2 checkpoint to GGUF")
    parser.add_argument("--checkpoint", default="checkpoints/millelith-aether-2")
    parser.add_argument("--output", required=True)
    parser.add_argument("--type", choices=["f16", "f32"], default="f16")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    assert config["model_type"] == "nano2", "only the nano2 model can be exported"
    settings = config["model_config"]
    tokenizer = tokenizer_from_dict(json.loads((checkpoint / "tokenizer.json").read_text()))
    weights = mx.load(str(checkpoint / "weights.safetensors"))

    heads, kv_heads = settings["num_heads"], settings.get("num_kv_heads") or settings["num_heads"]
    size, layers = settings["embedding_size"], settings["num_layers"]
    head_size = size // heads
    tensors = convert_tensors(weights, layers, heads, kv_heads, head_size)
    hidden = tensors["blk.0.ffn_gate.weight"].shape[0]
    vocab_size = tensors["token_embd.weight"].shape[0]

    writer = gguf.GGUFWriter(args.output, "llama")
    writer.add_name("Aether Code")
    writer.add_context_length(settings["context_length"])
    writer.add_embedding_length(size)
    writer.add_block_count(layers)
    writer.add_feed_forward_length(hidden)
    writer.add_head_count(heads)
    writer.add_head_count_kv(kv_heads)
    writer.add_layer_norm_rms_eps(1e-5)  # the default of mlx's RMSNorm
    writer.add_rope_freq_base(float(settings["rope_base"]))
    writer.add_rope_dimension_count(head_size)
    if settings.get("rope_scale") not in (None, 1.0):  # a model stretched to a longer context
        writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
        writer.add_rope_scaling_factor(1.0 / settings["rope_scale"])
    writer.add_vocab_size(vocab_size)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if args.type == "f16" else gguf.LlamaFileType.ALL_F32)
    tokens, types, merges = vocabulary(tokenizer)
    assert len(tokens) == vocab_size, (len(tokens), vocab_size)
    writer.add_tokenizer_model("gpt2")  # byte-level BPE
    writer.add_tokenizer_pre("default")  # our splitting rule is not known to llama.cpp: see the top of the file
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    writer.add_token_merges(merges)

    dtype = np.float16 if args.type == "f16" else np.float32
    for name, array in tensors.items():
        # norms stay in float32, as llama.cpp expects
        writer.add_tensor(name, array.astype(np.float32 if name.endswith("norm.weight") else dtype))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.output}: {len(tensors)} tensors, {Path(args.output).stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
