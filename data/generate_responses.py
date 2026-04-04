"""
generate_responses.py — 为训练数据生成高质量的 skill-grounded 回答。

对每条 (query, skill) 对，让 LLM 阅读 skill 全文后生成回答。
生成的回答将替换 build_datasets.py 中的模板化 action/answer/full_text。

这是 mixed 目标训练的前置步骤：
  - selection 目标只需要 (query → skill_id)
  - mixed 目标还需要 (query + skill → high_quality_response)
  - 高质量回答让 sequence loss 能真正优化 skill embedding 的"知识编码"

Usage:
    python data/generate_responses.py \
        --train_file data/processed_v2/train.jsonl \
        --skills_file data/raw_skills_clean.jsonl \
        --out_file data/processed_v2/train_with_responses.jsonl \
        --model Qwen3-VL-32B-Instruct \
        --api_base http://localhost:9251/v1 \
        --n_workers 4
"""

import os
import json
import argparse
import time
from typing import Dict, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from openai import OpenAI


RESPONSE_PROMPT = """You are an AI assistant with access to the following skill:

=== SKILL: {skill_name} ===
{skill_body}
=== END SKILL ===

A user has the following task:
{query}

Using the skill above, provide a helpful, specific, and actionable response.
- Directly address the user's request
- Apply the knowledge and procedures from the skill
- Be concrete: include specific steps, commands, or recommendations
- Keep the response focused and practical (200-400 words)

Response:"""


def generate_response(
    client: OpenAI,
    model: str,
    query: str,
    skill_name: str,
    skill_body: str,
) -> str:
    """为一条 (query, skill) 生成高质量回答。"""
    prompt = RESPONSE_PROMPT.format(
        skill_name=skill_name,
        skill_body=skill_body[:3000],  # 截断以控制 context 长度
        query=query,
    )
    for attempt in range(3):
        try:
            kwargs = dict(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=512,
            )
            try:
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                resp = client.chat.completions.create(**kwargs)
            except Exception:
                kwargs.pop("extra_body", None)
                resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt == 2:
                return ""
            time.sleep(2 ** attempt)
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", default="data/processed_v2/train.jsonl")
    parser.add_argument("--skills_file", default="data/raw_skills_clean.jsonl")
    parser.add_argument("--out_file", default="data/processed_v2/train_with_responses.jsonl")
    parser.add_argument("--model", default="Qwen3-VL-32B-Instruct")
    parser.add_argument("--api_base", default="http://localhost:9251/v1")
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    client = OpenAI(api_key="none", base_url=args.api_base)

    # 加载 skill 库（用于获取 skill body）
    skill_bodies = {}
    for line in open(args.skills_file):
        s = json.loads(line)
        skill_bodies[s["name"]] = s.get("body", "")
        # 也用 skill_key 格式索引
        skill_bodies[f"<{s['name']}>"] = s.get("body", "")

    # 加载训练数据
    samples = [json.loads(l) for l in open(args.train_file)]
    print(f"Loaded {len(samples)} training samples")

    # Resume: 跳过已生成的
    done_indices = set()
    if args.resume and os.path.exists(args.out_file):
        with open(args.out_file) as f:
            for i, line in enumerate(f):
                done_indices.add(i)
        print(f"Resuming: {len(done_indices)} already done")

    # 生成回答
    results = [None] * len(samples)

    # 先加载已有的
    if done_indices and os.path.exists(args.out_file):
        with open(args.out_file) as f:
            for i, line in enumerate(f):
                if i < len(results):
                    results[i] = json.loads(line)

    def process_one(idx):
        s = samples[idx]
        query = s.get("query") or s.get("question", "")
        skill_name = s.get("skill_name", "")
        skill_key = s.get("skill_key", "")
        body = skill_bodies.get(skill_key, "") or skill_bodies.get(skill_name, "")

        response = generate_response(client, args.model, query, skill_name, body)

        # 重建 full_text
        new_sample = dict(s)
        new_sample["response"] = response
        new_sample["full_text"] = (
            f"Task: {query}\n"
            f"Action: [SKILL]\n"
            f"Assistant: {response}"
        )
        return idx, new_sample

    todo = [i for i in range(len(samples)) if i not in done_indices]
    print(f"Generating responses for {len(todo)} samples...")

    with ThreadPoolExecutor(max_workers=args.n_workers) as executor:
        futures = {executor.submit(process_one, i): i for i in todo}
        for future in tqdm(as_completed(futures), total=len(todo)):
            idx, result = future.result()
            results[idx] = result

    # 保存
    with open(args.out_file, "w") as f:
        for r in results:
            if r is not None:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 统计
    valid = sum(1 for r in results if r and r.get("response"))
    print(f"\nDone. {valid}/{len(samples)} samples have responses.")
    print(f"Saved to {args.out_file}")

    # 展示一个样本
    if results[0] and results[0].get("response"):
        print(f"\n=== Sample response ===")
        print(f"Query: {results[0]['query'][:100]}...")
        print(f"Skill: {results[0]['skill_key']}")
        print(f"Response: {results[0]['response'][:300]}...")


if __name__ == "__main__":
    main()
