"""
inference.py — SkillLM 评估：Skill Selection + Generation Quality

评估指标：
  Selection:
    - Top-1 Accuracy
    - Recall@3 / @5 / @10
    - Macro-F1 (按 skill 类别)
    - Per-category breakdown
  Generation (可选, 需要 --judge_api_base):
    - LLM-as-judge score (0-10)
  Efficiency:
    - 推理延迟 (ms/query)
    - Token overhead

Usage:
    # Selection only (快速)
    python inference.py \
        --model /path/to/Qwen2.5-3B-Instruct \
        --data_dir data/processed --split test \
        --load_path checkpoints/qwen3b/phase1/best.pth \
        --out_file outputs/phase1.jsonl

    # Selection + Generation quality (需要 vLLM judge)
    python inference.py \
        --model /path/to/Qwen2.5-3B-Instruct \
        --data_dir data/processed --split test \
        --load_path checkpoints/qwen3b/phase1/best.pth \
        --judge_api_base http://localhost:9251/v1 \
        --judge_model Qwen3-VL-32B-Instruct \
        --out_file outputs/phase1_full.jsonl
"""

import os
import sys
import json
import time
import argparse
import torch
import torch.nn.functional as F
from tqdm import tqdm
from collections import defaultdict, Counter
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(__file__))
from model.skill_lm import SkillLM


# ---------------------------------------------------------------------------
# Recall@K 计算：需要拿到 skill logits 的 topK
# ---------------------------------------------------------------------------

def get_topk_skills(model: SkillLM, prompt: str, k: int = 10) -> List[str]:
    """返回模型对 prompt 的 skill logits 的 top-K skill 名。"""
    enc = model.tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = enc["input_ids"]

    with torch.no_grad():
        token_logits, h = model._forward_base(input_ids)
        skill_logits = model.skill_embed(h[:, -1, :].float())  # (1, K)

    topk_ids = torch.topk(skill_logits.squeeze(0), k=min(k, skill_logits.shape[-1])).indices.tolist()
    skill_list = list(model.skill_names.keys()) if hasattr(model, 'skill_names') else []

    # skill_dict 是 {name: id}，需要反转
    id_to_name = {v: k for k, v in model.skill_dict.items()}
    return [id_to_name.get(i, f"<unknown_{i}>") for i in topk_ids]


# ---------------------------------------------------------------------------
# LLM-as-Judge 评估生成质量
# ---------------------------------------------------------------------------

JUDGE_PROMPT = """You are evaluating the quality of an AI agent's response to a user task.

User task: {query}

Skill used: {skill_name}
Skill description: {skill_desc}

Agent's response:
{response}

Rate the response on a scale of 0-10:
- 10: Perfect response that fully addresses the task using the skill's capabilities
- 7-9: Good response, mostly addresses the task
- 4-6: Partial response, some relevant content but incomplete
- 1-3: Poor response, mostly irrelevant or wrong
- 0: No meaningful response

Respond with ONLY a number between 0 and 10."""


def judge_generation(
    client, model_name: str,
    query: str, skill_name: str, skill_desc: str, response: str
) -> float:
    """用 LLM 评估生成质量，返回 0-10 分。"""
    prompt = JUDGE_PROMPT.format(
        query=query[:500], skill_name=skill_name,
        skill_desc=skill_desc[:200], response=response[:1000]
    )
    try:
        kwargs = dict(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0, max_tokens=10,
        )
        try:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            resp = client.chat.completions.create(**kwargs)
        except Exception:
            kwargs.pop("extra_body", None)
            resp = client.chat.completions.create(**kwargs)
        score = float(resp.choices[0].message.content.strip())
        return max(0.0, min(10.0, score))
    except Exception:
        return -1.0  # 评估失败


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",       default="gpt2")
    parser.add_argument("--data_dir",    default="data/synthetic")
    parser.add_argument("--skill_dict_file", default=None)
    parser.add_argument("--load_path",   default=None)
    parser.add_argument("--split",       default="test", choices=["train", "val", "test"])
    parser.add_argument("--skill_bias",  type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--out_file",    default=None)
    parser.add_argument("--st_idx",      type=int, default=0)
    parser.add_argument("--ed_idx",      type=int, default=100000)
    # Generation quality eval (可选)
    parser.add_argument("--judge_api_base", default=None,
                        help="vLLM API base for LLM-as-judge generation evaluation")
    parser.add_argument("--judge_model", default="Qwen3-VL-32B-Instruct")
    # 是否也生成回答（不仅仅 selection）
    parser.add_argument("--eval_generation", action="store_true",
                        help="Also generate full response after skill selection and evaluate quality")
    parser.add_argument("--gen_max_tokens", type=int, default=256)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load skill dict
    skill_dict_path = args.skill_dict_file or os.path.join(args.data_dir, "skill_dict.json")
    skill_dict = json.load(open(skill_dict_path))
    skill_list = list(skill_dict.keys())
    id_to_skill = {v: k for k, v in skill_dict.items()}

    # Load skill metadata (如果有)
    metadata_path = os.path.join(args.data_dir, "skill_metadata.jsonl")
    skill_meta = {}
    if os.path.exists(metadata_path):
        for line in open(metadata_path):
            m = json.loads(line)
            skill_meta[m.get("skill_key", "")] = m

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

    # Setup LLM judge (可选)
    judge_client = None
    if args.judge_api_base or args.eval_generation:
        if args.judge_api_base:
            from openai import OpenAI
            judge_client = OpenAI(api_key="none", base_url=args.judge_api_base)

    results = []
    per_skill = defaultdict(lambda: {"correct": 0, "total": 0})
    per_category = defaultdict(lambda: {"correct": 0, "total": 0})
    latencies = []

    for sample in tqdm(samples):
        # Build prompt
        if "query" in sample:
            query = sample["query"]
        elif "question" in sample:
            query = sample["question"]
        elif "instruction" in sample:
            query = sample["instruction"]
        else:
            query = sample.get("text", "").split("\nAction:")[0]

        prompt = f"Task: {query}\nThe appropriate skill to use is:"

        gt_skill = sample.get("skill_key") or (
            f"<{sample['skill_name']}>" if "skill_name" in sample else ""
        )
        category = sample.get("category", "unknown")

        # --- Selection 评估 ---
        t0 = time.time()
        output = model.generate(
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            stop_after_first_skill=True,
        )
        latency_ms = (time.time() - t0) * 1000
        latencies.append(latency_ms)

        pred_skill = output["skill_called"]
        correct = (pred_skill == gt_skill)

        # Recall@K
        topk_skills = get_topk_skills(model, prompt, k=10)

        result = {
            "query":        query,
            "prompt":       prompt,
            "ground_truth": gt_skill,
            "predicted":    pred_skill,
            "correct":      correct,
            "category":     category,
            "top3":         topk_skills[:3],
            "top5":         topk_skills[:5],
            "top10":        topk_skills[:10],
            "recall_at_3":  gt_skill in topk_skills[:3],
            "recall_at_5":  gt_skill in topk_skills[:5],
            "recall_at_10": gt_skill in topk_skills[:10],
            "latency_ms":   round(latency_ms, 1),
        }

        # --- Generation 评估 (可选) ---
        if args.eval_generation and correct:
            gen_output = model.generate(
                prompt,
                max_new_tokens=args.gen_max_tokens,
                temperature=0.7,
                stop_after_first_skill=False,
            )
            result["generated_response"] = gen_output["generated_text"]

            if judge_client:
                meta = skill_meta.get(gt_skill, {})
                score = judge_generation(
                    judge_client, args.judge_model,
                    query, gt_skill, meta.get("description", ""), gen_output["generated_text"]
                )
                result["judge_score"] = score

        results.append(result)
        per_skill[gt_skill]["total"]  += 1
        per_skill[gt_skill]["correct"] += int(correct)
        per_category[category]["total"] += 1
        per_category[category]["correct"] += int(correct)

    # ====== 汇总指标 ======
    n = len(results)
    top1_acc = sum(r["correct"] for r in results) / n if n else 0
    recall_3 = sum(r["recall_at_3"] for r in results) / n if n else 0
    recall_5 = sum(r["recall_at_5"] for r in results) / n if n else 0
    recall_10 = sum(r["recall_at_10"] for r in results) / n if n else 0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0

    # Macro-F1 (每个 skill 的 F1 的平均)
    skill_f1s = []
    for skill in skill_list:
        d = per_skill[skill]
        if d["total"] == 0:
            continue
        # 对于多类分类的 per-class F1：
        tp = d["correct"]
        # pred count for this skill
        pred_count = sum(1 for r in results if r["predicted"] == skill)
        precision = tp / pred_count if pred_count > 0 else 0
        recall = tp / d["total"] if d["total"] > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        skill_f1s.append(f1)
    macro_f1 = sum(skill_f1s) / len(skill_f1s) if skill_f1s else 0

    print(f"\n{'='*60}")
    print(f"  Top-1 Accuracy:  {top1_acc:.3f} ({sum(r['correct'] for r in results)}/{n})")
    print(f"  Recall@3:        {recall_3:.3f}")
    print(f"  Recall@5:        {recall_5:.3f}")
    print(f"  Recall@10:       {recall_10:.3f}")
    print(f"  Macro-F1:        {macro_f1:.3f}")
    print(f"  Avg latency:     {avg_latency:.1f} ms/query")
    print(f"  Trainable params: {sum(p.numel() for p in model.skill_embed.parameters()):,}")

    # Generation quality (如果有)
    judge_scores = [r["judge_score"] for r in results if "judge_score" in r and r["judge_score"] >= 0]
    if judge_scores:
        print(f"  LLM-Judge score: {sum(judge_scores)/len(judge_scores):.2f}/10 (n={len(judge_scores)})")

    # Per-category breakdown
    print(f"\nPer-category accuracy:")
    for cat in sorted(per_category.keys()):
        d = per_category[cat]
        acc = d["correct"] / d["total"] if d["total"] > 0 else 0
        print(f"  {cat:30s}  {acc:.3f}  ({d['correct']}/{d['total']})")

    # Per-skill accuracy (只显示有 > 1 个样本的)
    print(f"\nPer-skill accuracy (skills with >1 samples):")
    for skill in skill_list:
        d = per_skill[skill]
        if d["total"] > 1:
            acc = d["correct"] / d["total"] if d["total"] > 0 else 0
            print(f"  {skill:45s}  {acc:.3f}  ({d['correct']}/{d['total']})")

    # Save
    if args.out_file is None:
        os.makedirs("outputs", exist_ok=True)
        tag = os.path.basename(args.load_path).replace(".pth", "") if args.load_path else "zeroshot"
        args.out_file = f"outputs/{tag}_{args.split}.jsonl"

    # 保存结果和汇总统计
    summary = {
        "top1_accuracy": round(top1_acc, 4),
        "recall_at_3": round(recall_3, 4),
        "recall_at_5": round(recall_5, 4),
        "recall_at_10": round(recall_10, 4),
        "macro_f1": round(macro_f1, 4),
        "avg_latency_ms": round(avg_latency, 1),
        "num_samples": n,
        "num_skills": len(skill_list),
    }
    if judge_scores:
        summary["avg_judge_score"] = round(sum(judge_scores)/len(judge_scores), 2)

    with open(args.out_file, "w") as f:
        f.write(json.dumps({"_summary": summary}) + "\n")
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(results)} results to {args.out_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
