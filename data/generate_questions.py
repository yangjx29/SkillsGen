"""
generate_questions.py — Reverse-generate user queries from skill .md files.

Method (following SkillRouter paper §3.2):
  Given: name | description | body  (full skill markdown)
  Generate: realistic task descriptions that REQUIRE this skill, WITHOUT mentioning it

Query types generated per skill:
  - positive (n_pos queries): genuine tasks that need this skill
  - hard_negative (n_neg queries): tasks that LOOK related but need a DIFFERENT skill
    Three hard negative subtypes (from SkillRouter):
      same_domain_different_problem: same domain, different task
      same_tech_different_use: same technology, different application
      over_generalized: broader task that doesn't specifically need this skill

Training pair format (output JSONL):
{
  "query":       "Find me the latest stock price for AAPL",
  "skill_name":  "finance_data",
  "skill_id":    "registry:owner/repo:finance_data",
  "is_negative": false,
  "neg_type":    null,
  "source":      "registry"
}

Usage:
    # Start vllm server:
    CUDA_VISIBLE_DEVICES=0,1 python -m vllm.entrypoints.openai.api_server \
        --model /home/Dataset/Models/Qwen/Qwen3-32B \
        --tensor-parallel-size 2 --port 8001 \
        --served-model-name qwen3-32b --max-model-len 4096

    python data/generate_questions.py \
        --skills_file data/raw_skills.jsonl \
        --out_file    data/train_questions.jsonl \
        --target_pairs 40000 \
        --api_base   http://localhost:8001/v1
"""

import os
import json
import time
import random
import hashlib
import argparse
from typing import List, Dict, Optional
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI


# ---------------------------------------------------------------------------
# Prompt templates (following SkillRouter paper Table 15)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a task description generator for an AI agent skill-routing system.
Your job is to write realistic task descriptions that a user would give to an AI agent.

Rules:
- Write in natural language, as if a real user is asking for help
- Do NOT mention the skill name, tool name, or any hint about which capability to use
- Be specific: include concrete details (file names, topics, numbers, entities)
- Vary sentence structure and vocabulary across examples
- Output ONLY the task description text — no preamble, no explanation"""


POSITIVE_PROMPT = """Here is an agent skill:

Name: {name}
Category: {category}
Description: {description}
Full implementation:
{body}

Write {n} realistic task descriptions. Each task should REQUIRE using this skill to complete.
The user writing the task does NOT know this skill exists — they just describe what they want done.

IMPORTANT:
- Make tasks DIVERSE: vary the domain, difficulty, and specificity across examples
- Make tasks DISTINCTIVE: each task should clearly need THIS specific skill, not a similar one
- Include concrete details: real-sounding file names, URLs, project names, numbers
- Some tasks should be simple (1 sentence), others complex (2-3 sentences with context)
- DO NOT use generic phrasing that could apply to many skills

Output as JSON array of strings:
["task 1", "task 2", ...]"""


HARD_NEGATIVE_PROMPTS = {
    "same_domain_different_problem": """Here is an agent skill:

Name: {name}
Description: {description}
Implementation:
{body}

Write {n} task descriptions from the SAME domain/topic area as this skill,
but that require a DIFFERENT capability to solve (not this skill).
Example: if the skill is "sql_query", write tasks about database SCHEMA DESIGN or
database MIGRATION — related domain, different tool needed.

Output as JSON array of strings:
["task 1", "task 2", ...]""",

    "same_tech_different_use": """Here is an agent skill:

Name: {name}
Description: {description}
Implementation:
{body}

Write {n} task descriptions that mention the same technology or platform,
but need a DIFFERENT operation. Example: if the skill is "github_pr_review",
write tasks about github ISSUE CREATION or github RELEASE MANAGEMENT.

Output as JSON array of strings:
["task 1", "task 2", ...]""",

    "over_generalized": """Here is an agent skill:

Name: {name}
Description: {description}
Implementation:
{body}

Write {n} task descriptions that are BROADER or more general than what this skill does.
The task sounds like it might use this skill, but is actually too broad or needs
orchestration of multiple skills. Example: if the skill is "web_search", write
tasks like "research and write a comprehensive report on climate change"
(needs search + writing + synthesis, not just search).

Output as JSON array of strings:
["task 1", "task 2", ...]""",
}


# ---------------------------------------------------------------------------
# Generator class
# ---------------------------------------------------------------------------

class QueryGenerator:
    _supports_extra_body = True  # class-level flag; cleared on first failure

    def __init__(self, model: str, api_base: str, api_key: str = "none"):
        self.client = OpenAI(api_key=api_key, base_url=api_base)
        self.model  = model

    def _call(self, prompt: str, n_retries: int = 3) -> Optional[List[str]]:
        for attempt in range(n_retries):
            try:
                kwargs = dict(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user",   "content": prompt},
                    ],
                    temperature=0.85,
                    max_tokens=2048,
                )
                if QueryGenerator._supports_extra_body:
                    kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                try:
                    resp = self.client.chat.completions.create(**kwargs)
                except Exception as api_err:
                    if QueryGenerator._supports_extra_body and ("extra_body" in str(api_err).lower()
                            or "chat_template" in str(api_err).lower()
                            or "enable_thinking" in str(api_err).lower()):
                        print("[WARN] extra_body not supported, disabling for future calls")
                        QueryGenerator._supports_extra_body = False
                        kwargs.pop("extra_body", None)
                        resp = self.client.chat.completions.create(**kwargs)
                    else:
                        raise
                text = resp.choices[0].message.content.strip()

                # Extract JSON array
                if "```json" in text:
                    text = text.split("```json")[1].split("```")[0].strip()
                elif "```" in text:
                    text = text.split("```")[1].split("```")[0].strip()
                start = text.find("[")
                end   = text.rfind("]") + 1
                if start == -1:
                    raise ValueError("No JSON array found")
                queries = json.loads(text[start:end])
                return [q.strip() for q in queries if isinstance(q, str) and len(q.strip()) > 15]

            except Exception as e:
                if attempt == n_retries - 1:
                    return None
                time.sleep(2 ** attempt)
        return None

    def _format_skill(self, skill: Dict) -> Dict:
        """Truncate skill fields to stay within context limits (following SkillRouter)."""
        return {
            "name":        skill["name"],
            "category":    skill.get("category", "general"),
            "description": skill.get("description", "")[:300],
            "body":        skill.get("body", "")[:2500],
        }

    def generate_positives(self, skill: Dict, n: int = 5) -> List[str]:
        s = self._format_skill(skill)
        prompt = POSITIVE_PROMPT.format(
            name=s["name"], category=s["category"],
            description=s["description"], body=s["body"], n=n
        )
        return self._call(prompt) or []

    def generate_hard_negatives(self, skill: Dict, n_per_type: int = 1) -> List[Dict]:
        """Generate hard negatives of all three types."""
        s = self._format_skill(skill)
        results = []
        for neg_type, prompt_tpl in HARD_NEGATIVE_PROMPTS.items():
            prompt = prompt_tpl.format(
                name=s["name"], description=s["description"], body=s["body"], n=n_per_type
            )
            queries = self._call(prompt) or []
            for q in queries:
                results.append({"query": q, "neg_type": neg_type})
        return results


# ---------------------------------------------------------------------------
# False negative filtering (following SkillRouter §3.2)
# ---------------------------------------------------------------------------

def trigram_jaccard(a: str, b: str) -> float:
    def trigrams(s):
        s = s.lower()
        return set(s[i:i+3] for i in range(len(s)-2))
    ta, tb = trigrams(a), trigrams(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def filter_false_negatives(
    pairs: List[Dict],
    skill_lookup: Dict[str, Dict],
    similarity_threshold: float = 0.6,
) -> List[Dict]:
    """
    3-layer false negative filter (SkillRouter §3.2):
    1. Name deduplication: remove negatives whose skill name == ground truth name
    2. Body overlap: trigram Jaccard > 0.6 between negative skill body and GT body
    3. (Embedding similarity skipped here — done at training time)
    """
    filtered = []
    removed = Counter()

    for pair in pairs:
        if not pair.get("is_negative"):
            filtered.append(pair)
            continue

        gt_skill = skill_lookup.get(pair["skill_id"], {})
        neg_skill_name = pair.get("confused_with", "")

        # Layer 1: name dedup
        if neg_skill_name and neg_skill_name == gt_skill.get("name", ""):
            removed["name_dedup"] += 1
            continue

        # Layer 2: body overlap
        if neg_skill_name and neg_skill_name in skill_lookup:
            neg_body = skill_lookup[neg_skill_name].get("body", "")
            gt_body  = gt_skill.get("body", "")
            if trigram_jaccard(neg_body, gt_body) > similarity_threshold:
                removed["body_overlap"] += 1
                continue

        filtered.append(pair)

    if removed:
        print(f"  False negative filter removed: {dict(removed)}")
    return filtered


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_pairs_from_skill(skill: Dict, generator: QueryGenerator,
                            n_pos: int, n_neg_per_type: int) -> List[Dict]:
    """Generate all (query, skill) pairs for one skill."""
    pairs = []

    # Positive queries
    positives = generator.generate_positives(skill, n=n_pos)
    for q in positives:
        pairs.append({
            "query":       q,
            "skill_name":  skill["name"],
            "skill_key":   f"<{skill['name']}>",
            "skill_id":    skill["id"],
            "category":    skill.get("category", "general"),
            "description": skill.get("description", ""),
            "is_negative": False,
            "neg_type":    None,
            "source":      skill.get("source", "unknown"),
            "url":         skill.get("url"),
        })

    # Hard negatives
    negatives = generator.generate_hard_negatives(skill, n_per_type=n_neg_per_type)
    for neg in negatives:
        pairs.append({
            "query":       neg["query"],
            "skill_name":  skill["name"],   # ground-truth skill this was generated for
            "skill_key":   f"<{skill['name']}>",
            "skill_id":    skill["id"],
            "category":    skill.get("category", "general"),
            "description": skill.get("description", ""),
            "is_negative": True,
            "neg_type":    neg["neg_type"],
            "source":      skill.get("source", "unknown"),
            "url":         skill.get("url"),
        })

    return pairs


def deduplicate_queries(pairs: List[Dict]) -> List[Dict]:
    seen = set()
    result = []
    for p in pairs:
        key = hashlib.md5(p["query"].lower().strip().encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            result.append(p)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skills_file",    default="data/raw_skills.jsonl")
    parser.add_argument("--out_file",       default="data/train_questions.jsonl")
    parser.add_argument("--target_pairs",   type=int, default=40000)
    parser.add_argument("--model",          default="qwen3-32b")
    parser.add_argument("--api_base",       default="http://localhost:8001/v1")
    parser.add_argument("--api_key",        default="none")
    parser.add_argument("--n_pos",          type=int, default=5,
                        help="Positive queries per skill")
    parser.add_argument("--n_neg_per_type", type=int, default=1,
                        help="Hard negative queries per type (3 types → 3 negatives total)")
    parser.add_argument("--n_workers",      type=int, default=8)
    parser.add_argument("--resume",         action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_file) or ".", exist_ok=True)

    # Load skills
    skills = []
    with open(args.skills_file) as f:
        for line in f:
            try:
                skills.append(json.loads(line))
            except Exception:
                pass
    print(f"Loaded {len(skills)} skills")

    # Build lookup for false negative filtering
    skill_lookup = {s["id"]: s for s in skills}
    skill_lookup.update({s["name"]: s for s in skills})  # also by name

    # Resume support
    done_skill_ids = set()
    existing_count = 0
    if args.resume and os.path.exists(args.out_file):
        with open(args.out_file) as f:
            for line in f:
                try:
                    p = json.loads(line)
                    done_skill_ids.add(p["skill_id"])
                    existing_count += 1
                except Exception:
                    pass
        print(f"Resuming: {existing_count} pairs, {len(done_skill_ids)} skills done")

    # Budget
    pairs_per_skill = args.n_pos + args.n_neg_per_type * 3
    remaining = args.target_pairs - existing_count
    if remaining <= 0:
        print("Already at target.")
        return

    needed_skills = min(len(skills), remaining // pairs_per_skill + 1)
    to_process = [s for s in skills if s["id"] not in done_skill_ids][:needed_skills]
    print(f"Processing {len(to_process)} skills → ~{len(to_process) * pairs_per_skill} pairs")

    # Category balance stats
    cat_counts = Counter(s.get("category", "general") for s in to_process)
    print(f"\nTop categories to process:")
    for cat, n in cat_counts.most_common(10):
        print(f"  {cat:30s} {n:5d}")

    generator = QueryGenerator(args.model, args.api_base, args.api_key)
    total = existing_count

    with open(args.out_file, "a") as f_out:
        with ThreadPoolExecutor(max_workers=args.n_workers) as executor:
            future_to_skill = {
                executor.submit(
                    build_pairs_from_skill, skill, generator, args.n_pos, args.n_neg_per_type
                ): skill
                for skill in to_process
            }

            done = 0
            for future in as_completed(future_to_skill):
                skill = future_to_skill[future]
                done += 1
                try:
                    pairs = future.result()
                    pairs = filter_false_negatives(pairs, skill_lookup)
                    for p in pairs:
                        f_out.write(json.dumps(p, ensure_ascii=False) + "\n")
                    total += len(pairs)
                except Exception as e:
                    print(f"  Error for {skill['name']}: {e}")

                if done % 200 == 0 or done == len(to_process):
                    print(f"  [{done}/{len(to_process)}] total pairs: {total}")
                    f_out.flush()

                if total >= args.target_pairs:
                    executor.shutdown(wait=False, cancel_futures=True)
                    break

    # Post-process: dedup + stats
    print(f"\nDeduplicating...")
    all_pairs = []
    with open(args.out_file) as f:
        for line in f:
            try:
                all_pairs.append(json.loads(line))
            except Exception:
                pass

    all_pairs = deduplicate_queries(all_pairs)

    dedup_path = args.out_file.replace(".jsonl", "_dedup.jsonl")
    with open(dedup_path, "w") as f:
        for p in all_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    pos_count = sum(1 for p in all_pairs if not p["is_negative"])
    neg_count = sum(1 for p in all_pairs if p["is_negative"])
    neg_types  = Counter(p.get("neg_type") for p in all_pairs if p["is_negative"])
    cat_dist   = Counter(p["category"] for p in all_pairs if not p["is_negative"])

    print(f"\nFinal dataset: {len(all_pairs)} pairs (after dedup)")
    print(f"  Positive pairs:      {pos_count}")
    print(f"  Hard negative pairs: {neg_count}")
    print(f"    {dict(neg_types)}")
    print(f"\nTop 10 categories (positive only):")
    for cat, n in cat_dist.most_common(10):
        print(f"  {cat:30s} {n:5d}")
    print(f"\nDeduped output: {dedup_path}")


if __name__ == "__main__":
    main()
