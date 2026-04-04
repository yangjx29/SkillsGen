"""
eval_text_skill.py — 评估"文本 skill 注入 context"方案的生成质量。

三种 setting：
  1. no_skill:    直接给 query，不提供任何 skill 信息
  2. text_skill:  把正确 skill 的全文放进 context（模拟理想检索）
  3. text_skill_retrieved: 用 sentence embedding 检索 top-1 skill 全文放进 context（真实检索）

对每种 setting，让 Qwen3-VL-32B 生成回答，然后用 LLM-as-judge 评分。

Usage:
    python baselines/eval_text_skill.py \
        --test_file data/processed_v2/test.jsonl \
        --skills_file data/raw_skills_clean.jsonl \
        --api_base http://localhost:9251/v1 \
        --model Qwen3-VL-32B-Instruct \
        --out_dir outputs/v2/baselines
"""

import os
import json
import argparse
import time
from typing import Dict, List
from tqdm import tqdm
from openai import OpenAI


# ---- Prompts ----

NO_SKILL_PROMPT = """User task: {query}

Please complete this task. Provide a helpful, specific, and actionable response."""

TEXT_SKILL_PROMPT = """You have access to the following skill:

=== SKILL: {skill_name} ===
{skill_body}
=== END SKILL ===

User task: {query}

Using the skill above, provide a helpful, specific, and actionable response."""

JUDGE_PROMPT = """You are evaluating the quality of an AI response to a user task.

User task: {query}

AI response:
{response}

The correct skill for this task is: {gt_skill}
Skill description: {skill_desc}

Rate the response quality on a scale of 0-10:
- 9-10: Excellent. Fully addresses the task with specific, actionable, expert-level content.
- 7-8: Good. Addresses most aspects of the task with useful content.
- 5-6: Adequate. Partially addresses the task but lacks specificity or depth.
- 3-4: Poor. Misses key aspects or provides mostly generic content.
- 1-2: Very poor. Barely relevant to the task.
- 0: Completely irrelevant.

Respond with ONLY a number between 0 and 10."""


def call_llm(client, model, prompt, temperature=0.7, max_tokens=512):
    """调用 LLM 生成回答。"""
    for attempt in range(3):
        try:
            kwargs = dict(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            try:
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                resp = client.chat.completions.create(**kwargs)
            except Exception:
                kwargs.pop("extra_body", None)
                resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content.strip()
        except Exception:
            if attempt == 2:
                return ""
            time.sleep(2 ** attempt)
    return ""


def judge_response(client, model, query, response, gt_skill, skill_desc):
    """用 LLM 评估回答质量 (0-10)。"""
    prompt = JUDGE_PROMPT.format(
        query=query[:500], response=response[:1000],
        gt_skill=gt_skill, skill_desc=skill_desc[:300],
    )
    text = call_llm(client, model, prompt, temperature=0.0, max_tokens=10)
    try:
        return float(text.strip())
    except ValueError:
        return -1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_file", default="data/processed_v2/test.jsonl")
    parser.add_argument("--skills_file", default="data/raw_skills_clean.jsonl")
    parser.add_argument("--api_base", default="http://localhost:9251/v1")
    parser.add_argument("--model", default="Qwen3-VL-32B-Instruct")
    parser.add_argument("--out_dir", default="outputs/v2/baselines")
    parser.add_argument("--max_samples", type=int, default=200,
                        help="Max samples to evaluate (LLM calls are expensive)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    client = OpenAI(api_key="none", base_url=args.api_base)

    # 加载 skills
    skill_map = {}
    for line in open(args.skills_file):
        s = json.loads(line)
        key = f"<{s['name']}>"
        skill_map[key] = {
            "name": s["name"],
            "description": s.get("description", ""),
            "body": s.get("body", ""),
        }

    # 加载 test data
    samples = [json.loads(l) for l in open(args.test_file)][:args.max_samples]
    print(f"Evaluating {len(samples)} samples")

    # ---- Setting 1: No skill ----
    print("\n=== Setting 1: No skill ===")
    no_skill_results = []
    for s in tqdm(samples, desc="no_skill"):
        query = s.get("query", "")
        gt_skill = s.get("skill_key", "")
        skill_info = skill_map.get(gt_skill, {})

        prompt = NO_SKILL_PROMPT.format(query=query)
        response = call_llm(client, args.model, prompt)
        score = judge_response(client, args.model, query, response, gt_skill, skill_info.get("description", ""))

        no_skill_results.append({
            "query": query, "gt_skill": gt_skill,
            "response": response, "judge_score": score,
            "setting": "no_skill", "context_tokens": 0,
        })

    # ---- Setting 2: Text skill in context (oracle — correct skill) ----
    print("\n=== Setting 2: Text skill (oracle) ===")
    text_skill_results = []
    for s in tqdm(samples, desc="text_skill_oracle"):
        query = s.get("query", "")
        gt_skill = s.get("skill_key", "")
        skill_info = skill_map.get(gt_skill, {})

        prompt = TEXT_SKILL_PROMPT.format(
            skill_name=skill_info.get("name", gt_skill),
            skill_body=skill_info.get("body", "")[:2000],
            query=query,
        )
        response = call_llm(client, args.model, prompt)
        score = judge_response(client, args.model, query, response, gt_skill, skill_info.get("description", ""))

        # 估算 context tokens
        approx_tokens = len(skill_info.get("body", "")) // 4

        text_skill_results.append({
            "query": query, "gt_skill": gt_skill,
            "response": response, "judge_score": score,
            "setting": "text_skill_oracle", "context_tokens": approx_tokens,
        })

    # ---- 保存结果 ----
    for name, results in [("no_skill", no_skill_results), ("text_skill_oracle", text_skill_results)]:
        path = os.path.join(args.out_dir, f"{name}.jsonl")
        with open(path, "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- 汇总 ----
    print("\n" + "=" * 60)
    for name, results in [("no_skill", no_skill_results), ("text_skill_oracle", text_skill_results)]:
        scores = [r["judge_score"] for r in results if r["judge_score"] >= 0]
        avg_score = sum(scores) / len(scores) if scores else 0
        avg_tokens = sum(r["context_tokens"] for r in results) / len(results) if results else 0
        print(f"  {name:25s}  score={avg_score:.2f}/10  avg_context_tokens={avg_tokens:.0f}  (n={len(scores)})")
    print("=" * 60)


if __name__ == "__main__":
    main()
