"""
clean_skills.py — 清洗 raw_skills.jsonl，提升 skill 库质量。

清洗步骤：
  1. 删除占位符 skill（your-skill-name, example-*, unknown_skill 等）
  2. 删除 description 无效的 skill（## Description, Status: ACTIVE, 非英文等）
  3. 删除 body 过短或无意义的 skill
  4. 语义去重：名字相似度 > 0.85 的 skill 对只保留 description 更长的
  5. 用 LLM 重新分类 "general" 类别的 skill（可选，需要 API）
  6. 输出清洗后的 skill 库

Usage:
    python data/clean_skills.py \
        --input data/raw_skills.jsonl \
        --output data/raw_skills_clean.jsonl \
        --reclassify_api_base http://localhost:9251/v1 \
        --reclassify_model Qwen3-VL-32B-Instruct
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from typing import List, Dict, Optional

# ---------------------------------------------------------------------------
# 1. 占位符与垃圾 skill 名过滤
# ---------------------------------------------------------------------------

PLACEHOLDER_NAMES = {
    "your-skill-name", "your_skill_name", "example-framework-skill",
    "example-skill", "example_skill", "unknown_skill", "skill",
    "readme", "index", "test", "template", "placeholder",
    "untitled", "new-skill", "new_skill", "sample-skill",
}

PLACEHOLDER_PATTERNS = [
    r"^example[-_]",       # example-xxx
    r"^test[-_]",          # test-xxx
    r"^template[-_]",      # template-xxx
    r"^sample[-_]",        # sample-xxx
    r"^placeholder",
]


def is_placeholder_name(name: str) -> bool:
    name_lower = name.strip().lower()
    if name_lower in PLACEHOLDER_NAMES:
        return True
    for pat in PLACEHOLDER_PATTERNS:
        if re.match(pat, name_lower):
            return True
    return False


# ---------------------------------------------------------------------------
# 2. Description 质量过滤
# ---------------------------------------------------------------------------

INVALID_DESC_PATTERNS = [
    r"^#+\s",                     # Markdown heading ("## Description")
    r"^Status:\s",                # "Status: ACTIVE"
    r"^import\s",                 # Code import statement
    r"^>.*도메인",                # 韩文 domain 标记
    r"^>.*\*\*도메인",
    r"^\s*$",                     # Empty
    r"^TODO",
    r"^N/A",
    r"^TBD",
    r"^None",
]


def is_invalid_description(desc: str) -> bool:
    desc = desc.strip()
    if len(desc) < 15:
        return True
    # 检测非英文（允许少量非英文字符，但主体应该是英文）
    ascii_ratio = sum(1 for c in desc if ord(c) < 128) / max(len(desc), 1)
    if ascii_ratio < 0.5:
        return True
    for pat in INVALID_DESC_PATTERNS:
        if re.match(pat, desc, re.IGNORECASE):
            return True
    return False


# ---------------------------------------------------------------------------
# 3. 语义去重（名字相似度）
# ---------------------------------------------------------------------------

def deduplicate_by_name(skills: List[Dict], threshold: float = 0.85) -> List[Dict]:
    """
    对名字相似度 > threshold 的 skill 对，只保留 description 更长的。
    使用贪心策略：按 description 长度降序排列，逐个加入，与已有 skill 做比较。
    """
    # 按 description 长度降序排序（优先保留描述更丰富的）
    skills_sorted = sorted(skills, key=lambda s: len(s.get("description", "")), reverse=True)

    kept = []
    kept_names = []
    removed_count = 0

    for skill in skills_sorted:
        name = skill["name"].lower()
        is_dup = False
        for existing_name in kept_names:
            ratio = SequenceMatcher(None, name, existing_name).ratio()
            if ratio > threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append(skill)
            kept_names.append(name)
        else:
            removed_count += 1

    print(f"  Semantic dedup removed {removed_count} skills (threshold={threshold})")
    return kept


# ---------------------------------------------------------------------------
# 4. LLM 重新分类 general 类别
# ---------------------------------------------------------------------------

CATEGORY_LIST = [
    "web_search", "code_execution", "file_system", "api_integration",
    "database", "devops", "security", "ai_ml", "data_analysis",
    "version_control", "communication", "finance", "geospatial",
    "knowledge_retrieval", "text_processing", "browser_automation",
    "testing", "documentation", "project_management", "education",
    "creative_writing", "accessibility", "cloud_infrastructure",
]

RECLASSIFY_PROMPT = """Given a skill with the following name and description, classify it into ONE of these categories:
{categories}

If none of the categories fit well, respond with "general".

Skill name: {name}
Skill description: {description}

Respond with ONLY the category name, nothing else."""


def reclassify_general_skills(
    skills: List[Dict],
    api_base: str,
    model: str,
    api_key: str = "none",
) -> List[Dict]:
    """用 LLM 重新分类 category=general 的 skill。"""
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=api_base)

    general_skills = [s for s in skills if s.get("category") == "general"]
    print(f"  Reclassifying {len(general_skills)} 'general' skills via LLM...")

    categories_str = ", ".join(CATEGORY_LIST)
    reclassified = 0

    for skill in general_skills:
        prompt = RECLASSIFY_PROMPT.format(
            categories=categories_str,
            name=skill["name"],
            description=skill.get("description", "")[:300],
        )
        try:
            kwargs = dict(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=20,
            )
            try:
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                resp = client.chat.completions.create(**kwargs)
            except Exception:
                kwargs.pop("extra_body", None)
                resp = client.chat.completions.create(**kwargs)

            category = resp.choices[0].message.content.strip().lower()
            category = category.replace('"', '').replace("'", "").strip()
            if category in CATEGORY_LIST:
                skill["category"] = category
                reclassified += 1
        except Exception as e:
            pass  # 保持 general

    print(f"  Reclassified {reclassified}/{len(general_skills)} skills")
    return skills


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw_skills.jsonl")
    parser.add_argument("--output", default="data/raw_skills_clean.jsonl")
    parser.add_argument("--dedup_threshold", type=float, default=0.85)
    parser.add_argument("--reclassify_api_base", default=None,
                        help="vLLM API base for reclassifying general skills")
    parser.add_argument("--reclassify_model", default="Qwen3-VL-32B-Instruct")
    args = parser.parse_args()

    # Load
    skills = []
    with open(args.input) as f:
        for line in f:
            try:
                skills.append(json.loads(line))
            except Exception:
                pass
    print(f"Loaded {len(skills)} skills from {args.input}")

    # Step 1: Remove placeholders
    before = len(skills)
    skills = [s for s in skills if not is_placeholder_name(s.get("name", ""))]
    print(f"  Removed {before - len(skills)} placeholder skills → {len(skills)}")

    # Step 2: Remove invalid descriptions
    before = len(skills)
    skills = [s for s in skills if not is_invalid_description(s.get("description", ""))]
    print(f"  Removed {before - len(skills)} invalid-description skills → {len(skills)}")

    # Step 3: Remove short bodies
    before = len(skills)
    skills = [s for s in skills if len(s.get("body", "")) >= 150]
    print(f"  Removed {before - len(skills)} short-body skills → {len(skills)}")

    # Step 4: Semantic dedup by name
    skills = deduplicate_by_name(skills, threshold=args.dedup_threshold)
    print(f"  After dedup: {len(skills)} skills")

    # Step 5: Reclassify general
    if args.reclassify_api_base:
        skills = reclassify_general_skills(
            skills, args.reclassify_api_base, args.reclassify_model
        )

    # Stats
    from collections import Counter
    cats = Counter(s["category"] for s in skills)
    print(f"\nFinal: {len(skills)} skills")
    print("Category distribution:")
    for cat, count in cats.most_common(20):
        print(f"  {cat:30s} {count}")

    # Save
    with open(args.output, "w") as f:
        for s in skills:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
