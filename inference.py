"""
inference.py — Run SkillLM inference on a skill-selection test set.

For each test example:
  1. Feed the task portion (before "\nAction:") as prompt
  2. Let SkillLM generate until it predicts a skill token
  3. Compare predicted skill with ground-truth skill

Usage:
    python inference.py \
        --model gpt2 \
        --data_dir data/synthetic \
        --load_path checkpoints/gpt2/epoch_20.pth \
        --skill_bias 0.0
"""

import os
import sys
import json
import argparse
import torch
from tqdm import tqdm
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from model.skill_lm import SkillLM


def accuracy(results):
    correct = sum(1 for r in results if r["predicted"] == r["ground_truth"])
    return correct / len(results) if results else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",       default="gpt2")
    parser.add_argument("--data_dir",    default="data/synthetic")
    parser.add_argument("--skill_dict_file", default=None,
                        help="Optional skill_dict JSON path. Defaults to data_dir/skill_dict.json.")
    parser.add_argument("--load_path",   default=None, help="Path to skill_embed checkpoint")
    parser.add_argument("--split",       default="test", choices=["train", "test"])
    parser.add_argument("--skill_bias",  type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--out_file",    default=None)
    parser.add_argument("--st_idx",      type=int, default=0)
    parser.add_argument("--ed_idx",      type=int, default=10000)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load skill dict
    skill_dict_path = args.skill_dict_file or os.path.join(args.data_dir, "skill_dict.json")
    skill_dict = json.load(open(skill_dict_path))
    skill_list = list(skill_dict.keys())

    # Load model
    print(f"Loading model: {args.model}")
    model = SkillLM(args.model, skill_dict, load_path=args.load_path, device=device)
    model.set_bias(args.skill_bias)
    model.eval()

    # Load test data
    data_path = os.path.join(args.data_dir, f"{args.split}.jsonl")
    with open(data_path) as f:
        samples = [json.loads(l) for l in f if l.strip()]
    samples = samples[args.st_idx: args.ed_idx]
    print(f"Evaluating on {len(samples)} examples from {data_path}")

    results = []
    per_skill = defaultdict(lambda: {"correct": 0, "total": 0})

    for sample in tqdm(samples):
        # Build prompt from whichever field is available:
        #   new format: "question" field  → "Task: {question}\nThe appropriate skill to use is:"
        #   old format: "text" field      → split at "\nAction:"
        #   skillsbench: "instruction"    → use directly
        if "query" in sample:
            prompt = f"Task: {sample['query']}\nThe appropriate skill to use is:"
        elif "question" in sample:
            prompt = f"Task: {sample['question']}\nThe appropriate skill to use is:"
        elif "instruction" in sample:
            prompt = f"Task: {sample['instruction']}\nThe appropriate skill to use is:"
        else:
            text = sample.get("text", "")
            prompt = text.split("\nAction:")[0] + "\nAction:" if "\nAction:" in text else text

        gt_skill = sample.get("skill_key") or (
            f"<{sample['skill_name']}>" if "skill_name" in sample else ""
        )

        output = model.generate(
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            stop_after_first_skill=True,   # evaluation: predict one skill, stop
        )
        pred_skill = output["skill_called"]

        correct = (pred_skill == gt_skill)
        results.append({
            "prompt":       prompt,
            "ground_truth": gt_skill,
            "predicted":    pred_skill,
            "correct":      correct,
            "generated_text": output["generated_text"],
        })
        per_skill[gt_skill]["total"]  += 1
        per_skill[gt_skill]["correct"] += int(correct)

    # Print results
    overall_acc = accuracy(results)
    print(f"\nOverall accuracy: {overall_acc:.3f} ({sum(r['correct'] for r in results)}/{len(results)})")
    print("\nPer-skill accuracy:")
    for skill in skill_list:
        d = per_skill[skill]
        acc = d["correct"] / d["total"] if d["total"] > 0 else 0.0
        print(f"  {skill:25s}  {acc:.3f}  ({d['correct']}/{d['total']})")

    # Save outputs
    if args.out_file is None:
        os.makedirs("outputs", exist_ok=True)
        model_tag = args.model.replace("/", "_")
        ckpt_tag  = os.path.basename(args.load_path).replace(".pth", "") if args.load_path else "zero_shot"
        args.out_file = f"outputs/{model_tag}_{ckpt_tag}_{args.split}.jsonl"

    with open(args.out_file, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"\nSaved {len(results)} results to {args.out_file}")


if __name__ == "__main__":
    main()
