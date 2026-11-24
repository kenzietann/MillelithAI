import argparse
import json
import time
from pathlib import Path

from aether.security_eval import (
    VARIANTS,
    ask_ollama,
    build_cwe_items,
    build_prompt,
    extract_cwe,
    load_items,
    save_items,
    score,
)

ITEMS_PATH = Path("data/eval/cwe_eval.jsonl")


def build(args):
    text = args.source.read_text(encoding="utf-8")
    items = build_cwe_items(text, count=args.count, seed=args.seed)
    save_items(items, args.items)
    cwes = sorted({item["cwe"] for item in items})
    print(f"wrote {len(items)} questions covering {len(cwes)} different CWEs to {args.items}")
    print("these CVEs are held out: training data must never contain them (see is_held_out)")


def run(args):
    items = load_items(args.items)[: args.limit]
    print(f"model {args.model}, variant {args.variant}, {len(items)} questions\n")
    results = []
    start_time = time.time()
    for index, item in enumerate(items, start=1):
        answer = ask_ollama(
            args.model, build_prompt(item, args.variant), host=args.host, think=args.think, num_ctx=args.num_ctx
        )
        predicted = extract_cwe(answer)
        results.append({"cve_id": item["cve_id"], "cwe": item["cwe"], "predicted": predicted, "answer": answer})
        if index % 25 == 0 or index == len(items):
            done_correct = sum(1 for r in results if r["predicted"] == r["cwe"])
            print(f"  {index}/{len(items)}  accuracy so far {done_correct / index:.1%}  ({time.time() - start_time:.0f}s)", flush=True)

    summary = score(results)
    print(f"\naccuracy: {summary['correct']}/{summary['total']} = {summary['accuracy']:.1%}")
    print(f"answers without a CWE ID: {summary['no_cwe_in_answer']}")
    print("most common mistakes (right -> guessed):")
    for mistake, count in summary["most_common_mistakes"]:
        print(f"  {count:>3}  {mistake}")

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps({"model": args.model, "variant": args.variant, "summary": summary, "results": results}, indent=1))
        print(f"\nall answers saved to {args.save}")


def main():
    parser = argparse.ArgumentParser(description="Score a model on 'which CWE does this fix address?'")
    commands = parser.add_subparsers(dest="command", required=True)

    build_parser = commands.add_parser("build", help="make the question set from the converted CVEfixes text")
    build_parser.add_argument("--source", type=Path, default=Path("data/raw/security_cvefixes.txt"))
    build_parser.add_argument("--items", type=Path, default=ITEMS_PATH)
    build_parser.add_argument("--count", type=int, default=300)
    build_parser.add_argument("--seed", type=int, default=0)
    build_parser.set_defaults(function=build)

    run_parser = commands.add_parser("run", help="ask a model served by Ollama and score the answers")
    run_parser.add_argument("--model", required=True, help="the model name in `ollama list`")
    run_parser.add_argument("--items", type=Path, default=ITEMS_PATH)
    run_parser.add_argument("--variant", choices=VARIANTS, default="description_and_diff")
    run_parser.add_argument("--limit", type=int, default=300)
    run_parser.add_argument("--host", default="http://localhost:11434")
    run_parser.add_argument("--think", action="store_true", help="let a reasoning model think first (much slower)")
    run_parser.add_argument(
        "--num-ctx",
        type=int,
        default=8192,
        help="context window for these questions (a question is about 1,500 tokens, so 8192 is plenty; "
        "a bigger window uses more memory and is slower without making the answers better)",
    )
    run_parser.add_argument("--save", type=Path, default=None, help="write every answer to this JSON file")
    run_parser.set_defaults(function=run)

    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
