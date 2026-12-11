import argparse

import mlx.core as mx

from aether.checkpoint import load_checkpoint
from aether.code_mix import CODE_SPECIAL_TOKENS
from aether.model import REPETITION_WINDOW


def trim_at_markers(new_text, markers=CODE_SPECIAL_TOKENS):
    """Cut the text where the model starts the next file or a fill-in-the-middle block.

    The model learned from a stream of files, so after a finished function it writes a marker like
    <|file|> and invents the next file. That is not part of the answer.
    """
    cut = len(new_text)
    for marker in markers:
        found = new_text.find(marker)
        if found != -1:
            cut = min(cut, found)
    return new_text[:cut].rstrip()


def main():
    parser = argparse.ArgumentParser(description="Generate text from a saved checkpoint")
    parser.add_argument("--checkpoint", default="checkpoints/transformer")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0, help="lower is more careful, 0 always picks the best token")
    parser.add_argument("--top-k", type=int, default=None, help="only sample from the k most likely tokens")
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="above 1 discourages repeating recent tokens; 1.1 to 1.2 is mild (default 1, off)")
    parser.add_argument("--repetition-window", type=int, default=REPETITION_WINDOW,
                        help="how many of the latest tokens count as repeats")
    parser.add_argument("--keep-markers", action="store_true",
                        help="print everything, including what comes after a <|file|> or <|fim_*|> marker")
    args = parser.parse_args()

    model, tokenizer = load_checkpoint(args.checkpoint)
    prompt_ids = mx.array([tokenizer.encode(args.prompt)])
    generated = model.generate(
        prompt_ids, args.max_new_tokens, args.temperature, args.top_k,
        args.repetition_penalty, args.repetition_window,
    )
    prompt_length = prompt_ids.shape[1]
    new_text = tokenizer.decode(generated[0, prompt_length:].tolist())
    if not args.keep_markers:
        new_text = trim_at_markers(new_text)
    print(args.prompt + new_text)


if __name__ == "__main__":
    main()