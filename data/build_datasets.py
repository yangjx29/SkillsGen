"""
build_datasets.py — Construct train/val/test datasets for routing and downstream skill usage.

Inputs:
  - pairs JSONL files from generate_questions.py or synthetic generators
  - optional skills library (raw_skills.jsonl or synthetic skills.json)

Outputs in out_dir:
  - train.jsonl / val.jsonl / test.jsonl        (positive examples with downstream fields)
  - train_negatives.jsonl / ...                 (hard negatives, if present)
  - skill_dict.json
  - skill_metadata.jsonl
  - stats.json

Each positive example is normalized to include:
  {
    "query": "...",
    "skill_name": "web_search",
    "skill_key": "<web_search>",
    "skill_id": "registry:repo:web_search",
    "skill_marker": "[SKILL]",
    "category": "web_search",
    "description": "...",
    "action": "...",
    "answer": "...",
    "full_text": "Task: ...\\nAction: [SKILL]\\nAssistant: ..."
  }
"""

import os
import re
import json
import math
import random
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple


DEFAULT_SKILL_MARKER = "[SKILL]"


CATEGORY_TEMPLATES = {
    "web_search": (
        "I will gather the most relevant sources for the request, extract the key facts, and compare them before answering.",
        "Then I will return a concise answer grounded in the retrieved evidence and highlight the most actionable findings.",
    ),
    "knowledge_retrieval": (
        "I will identify the most relevant references, pull out the supporting details, and organize them around the task.",
        "Then I will produce a focused answer that reflects the retrieved knowledge rather than a generic response.",
    ),
    "summarization": (
        "I will extract the central claims, supporting details, and caveats that matter for the request.",
        "Then I will present a compact summary that keeps the essential information and removes repetition.",
    ),
    "text_processing": (
        "I will parse the request into the needed text operations and apply them in a controlled order.",
        "Then I will return the transformed content in a clean task-oriented format.",
    ),
    "translation": (
        "I will preserve the meaning and tone of the request while converting it into the target language.",
        "Then I will provide the translated result in a fluent form that stays faithful to the original intent.",
    ),
    "code_execution": (
        "I will translate the request into concrete executable steps, inspect the outputs, and verify the result before responding.",
        "Then I will explain the result in terms of what was computed and why it matters for the task.",
    ),
    "debugging": (
        "I will isolate the failure mode, inspect the likely causes, and test the most plausible fixes first.",
        "Then I will return the root cause and the smallest useful change to resolve it.",
    ),
    "code_review": (
        "I will inspect correctness, edge cases, maintainability, and test coverage in the relevant code path.",
        "Then I will summarize the main findings in priority order and explain the concrete risks.",
    ),
    "file_system": (
        "I will locate the relevant files, read the important parts, and organize the contents around the task.",
        "Then I will answer using the file-backed details rather than relying on guesswork.",
    ),
    "database": (
        "I will translate the request into the necessary data access steps and inspect the relevant records or schema details.",
        "Then I will answer using the database-backed result in a structured format.",
    ),
    "data_analysis": (
        "I will identify the relevant variables, compute the necessary comparisons, and look for patterns that answer the request.",
        "Then I will summarize the analysis with the strongest evidence and the main caveats.",
    ),
    "browser_automation": (
        "I will navigate the necessary interface steps, capture the relevant page state, and verify the requested outcome.",
        "Then I will report the result in the order a user would care about it.",
    ),
    "general": (
        "I will apply the selected capability in a task-specific way instead of giving a generic response.",
        "Then I will return an answer shaped by the information or transformation provided through that capability.",
    ),
}


KEYWORD_TO_CATEGORY = [
    ("search", "web_search"),
    ("browse", "web_search"),
    ("retriev", "knowledge_retrieval"),
    ("summar", "summarization"),
    ("translat", "translation"),
    ("execute", "code_execution"),
    ("run code", "code_execution"),
    ("debug", "debugging"),
    ("review", "code_review"),
    ("file", "file_system"),
    ("sql", "database"),
    ("database", "database"),
    ("data", "data_analysis"),
    ("analy", "data_analysis"),
    ("browser", "browser_automation"),
]


def read_records(path: str):
    if path.endswith(".jsonl"):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue
        return

    with open(path) as f:
        obj = json.load(f)

    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                yield item
    elif isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("name", key)
                yield item


def normalize_skill_name(name: str) -> str:
    return re.sub(r"\s+", "_", name.strip().strip("<>")).lower()


def skill_key_for(name: str) -> str:
    return f"<{normalize_skill_name(name)}>"


def infer_category(skill_name: str, description: str) -> str:
    text = f"{skill_name} {description}".lower()
    for keyword, category in KEYWORD_TO_CATEGORY:
        if keyword in text:
            return category
    return "general"


def load_skill_catalog(skills_files: List[str]) -> Dict[str, Dict]:
    catalog = {}

    for skills_file in skills_files:
        for item in read_records(skills_file):
            name = normalize_skill_name(item.get("name", "unknown_skill"))
            key = skill_key_for(name)
            skill_id = item.get("id") or f"local:{name}"
            description = item.get("description", "").strip()
            body = item.get("body", "").strip()
            category = item.get("category") or infer_category(name, description)

            meta = {
                "id": skill_id,
                "name": name,
                "skill_key": key,
                "description": description,
                "body": body,
                "category": category,
                "source": item.get("source", "local"),
                "url": item.get("url"),
            }
            catalog[skill_id] = meta
            catalog[name] = meta
            catalog[key] = meta

    return catalog


def shorten_query(query: str, limit: int = 120) -> str:
    query = " ".join(query.split())
    if len(query) <= limit:
        return query
    return query[: limit - 3].rstrip() + "..."


def generic_downstream_response(query: str, skill_meta: Dict) -> Tuple[str, str]:
    category = skill_meta.get("category", "general")
    action_template, answer_template = CATEGORY_TEMPLATES.get(
        category, CATEGORY_TEMPLATES["general"]
    )
    focus = shorten_query(query)
    action = f"{action_template} I will keep the work centered on: {focus}"
    answer = answer_template
    return action, answer


def replace_first_skill_marker(text: str, replacement: str) -> str:
    return re.sub(r"<[^>\n]+>", replacement, text, count=1)


def normalize_positive_example(
    pair: Dict,
    skill_catalog: Dict[str, Dict],
    skill_marker: str,
) -> Dict:
    query = pair.get("query") or pair.get("question")
    if not query and "text" in pair:
        query = pair["text"].split("\nAction:")[0].replace("Task:", "").strip()
    if not query:
        raise ValueError("Missing query/question/text in pair")

    raw_skill_name = pair.get("skill_name") or pair.get("skill_key", "").strip("<>")
    skill_name = normalize_skill_name(raw_skill_name)
    skill_key = pair.get("skill_key") or skill_key_for(skill_name)

    skill_meta = (
        skill_catalog.get(pair.get("skill_id", "")) or
        skill_catalog.get(skill_key) or
        skill_catalog.get(skill_name) or
        {
            "id": pair.get("skill_id") or f"local:{skill_name}",
            "name": skill_name,
            "skill_key": skill_key,
            "description": pair.get("description", ""),
            "body": "",
            "category": pair.get("category", infer_category(skill_name, pair.get("description", ""))),
            "source": pair.get("source", "unknown"),
            "url": None,
        }
    )

    action = pair.get("action")
    answer = pair.get("answer")
    full_text = pair.get("full_text") or pair.get("text")

    if full_text:
        full_text = replace_first_skill_marker(full_text, skill_marker)
    if action:
        action = replace_first_skill_marker(action, skill_marker)

    if not action or not answer:
        generated_action, generated_answer = generic_downstream_response(query, skill_meta)
        action = action or generated_action
        answer = answer or generated_answer

    if not full_text:
        full_text = (
            f"Task: {query}\n"
            f"Action: {skill_marker}\n"
            f"Assistant: {action} {answer}"
        ).strip()

    normalized = {
        "query": query,
        "skill_name": skill_meta["name"],
        "skill_key": skill_meta["skill_key"],
        "skill_id": skill_meta["id"],
        "skill_marker": skill_marker,
        "category": skill_meta.get("category", "general"),
        "source": pair.get("source", skill_meta.get("source", "unknown")),
        "description": skill_meta.get("description", ""),
        "action": action,
        "answer": answer,
        "full_text": full_text,
        "is_negative": False,
    }
    if skill_meta.get("url"):
        normalized["url"] = skill_meta["url"]
    return normalized


def normalize_negative_example(pair: Dict, skill_catalog: Dict[str, Dict]) -> Dict:
    query = pair.get("query") or pair.get("question") or ""
    raw_skill_name = pair.get("skill_name") or pair.get("skill_key", "").strip("<>")
    skill_name = normalize_skill_name(raw_skill_name)
    skill_key = pair.get("skill_key") or skill_key_for(skill_name)
    skill_meta = (
        skill_catalog.get(pair.get("skill_id", "")) or
        skill_catalog.get(skill_key) or
        skill_catalog.get(skill_name) or
        {"id": pair.get("skill_id") or f"local:{skill_name}", "category": pair.get("category", "general")}
    )
    return {
        "query": query,
        "skill_name": skill_name,
        "skill_key": skill_key,
        "skill_id": skill_meta["id"],
        "category": skill_meta.get("category", "general"),
        "source": pair.get("source", skill_meta.get("source", "unknown")),
        "is_negative": True,
        "neg_type": pair.get("neg_type"),
    }


def deduplicate_examples(examples: List[Dict]) -> List[Dict]:
    seen = set()
    result = []
    for ex in examples:
        key = (ex["query"].strip().lower(), ex["skill_key"], ex.get("is_negative", False))
        if key in seen:
            continue
        seen.add(key)
        result.append(ex)
    return result


def stratified_split(
    examples: List[Dict],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    rng = random.Random(seed)
    groups = defaultdict(list)
    for ex in examples:
        groups[ex["skill_key"]].append(ex)

    train, val, test = [], [], []
    for skill_key, items in sorted(groups.items()):
        rng.shuffle(items)
        n = len(items)

        if n == 1:
            train.extend(items)
            continue
        if n == 2:
            train.append(items[0])
            val.append(items[1])
            continue
        if n == 3:
            train.append(items[0])
            val.append(items[1])
            test.append(items[2])
            continue

        n_val = max(1, int(round(n * val_ratio)))
        n_test = max(1, int(round(n * test_ratio)))
        while n - n_val - n_test < 1:
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break

        train.extend(items[: n - n_val - n_test])
        val.extend(items[n - n_val - n_test: n - n_test])
        test.extend(items[n - n_test:])

    if not test and len(val) > 1:
        move_count = max(1, len(val) // 3)
        test.extend(val[:move_count])
        val = val[move_count:]

    if not val and len(test) > 1:
        move_count = max(1, len(test) // 3)
        val.extend(test[:move_count])
        test = test[move_count:]

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def write_jsonl(path: str, rows: Iterable[Dict]):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs_files", nargs="+", required=True)
    parser.add_argument("--skills_files", nargs="*", default=[])
    parser.add_argument("--out_dir", default="data/processed")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skill_marker", default=DEFAULT_SKILL_MARKER)
    parser.add_argument("--max_samples_per_skill", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    skill_catalog = load_skill_catalog(args.skills_files)

    positives = []
    negatives = []
    raw_counts = Counter()

    for pairs_file in args.pairs_files:
        for pair in read_records(pairs_file):
            if not isinstance(pair, dict):
                continue
            raw_counts["total"] += 1
            if pair.get("is_negative", False):
                negatives.append(normalize_negative_example(pair, skill_catalog))
                raw_counts["negative"] += 1
            else:
                positives.append(normalize_positive_example(pair, skill_catalog, args.skill_marker))
                raw_counts["positive"] += 1

    positives = deduplicate_examples(positives)
    negatives = deduplicate_examples(negatives)

    if args.max_samples_per_skill > 0:
        grouped = defaultdict(list)
        for ex in positives:
            grouped[ex["skill_key"]].append(ex)
        positives = []
        rng = random.Random(args.seed)
        for skill_key, items in grouped.items():
            rng.shuffle(items)
            positives.extend(items[: args.max_samples_per_skill])

    skill_keys = sorted({ex["skill_key"] for ex in positives})
    skill_dict = {skill_key: idx for idx, skill_key in enumerate(skill_keys)}

    for ex in positives:
        ex["skill_index"] = skill_dict[ex["skill_key"]]

    train, val, test = stratified_split(
        positives,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    neg_train, neg_val, neg_test = stratified_split(
        negatives,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    ) if negatives else ([], [], [])

    write_jsonl(os.path.join(args.out_dir, "train.jsonl"), train)
    write_jsonl(os.path.join(args.out_dir, "val.jsonl"), val)
    write_jsonl(os.path.join(args.out_dir, "test.jsonl"), test)
    if negatives:
        write_jsonl(os.path.join(args.out_dir, "train_negatives.jsonl"), neg_train)
        write_jsonl(os.path.join(args.out_dir, "val_negatives.jsonl"), neg_val)
        write_jsonl(os.path.join(args.out_dir, "test_negatives.jsonl"), neg_test)

    with open(os.path.join(args.out_dir, "skill_dict.json"), "w") as f:
        json.dump(skill_dict, f, indent=2, ensure_ascii=False)

    metadata_rows = []
    seen_meta = set()
    for ex in positives:
        if ex["skill_key"] in seen_meta:
            continue
        seen_meta.add(ex["skill_key"])
        metadata_rows.append({
            "skill_name": ex["skill_name"],
            "skill_key": ex["skill_key"],
            "skill_index": ex["skill_index"],
            "skill_id": ex["skill_id"],
            "category": ex["category"],
            "description": ex.get("description", ""),
            "source": ex.get("source", "unknown"),
            "url": ex.get("url"),
        })
    write_jsonl(os.path.join(args.out_dir, "skill_metadata.jsonl"), metadata_rows)

    stats = {
        "raw_total": raw_counts["total"],
        "raw_positive": raw_counts["positive"],
        "raw_negative": raw_counts["negative"],
        "positive_after_dedup": len(positives),
        "negative_after_dedup": len(negatives),
        "num_skills": len(skill_dict),
        "train_size": len(train),
        "val_size": len(val),
        "test_size": len(test),
        "train_negative_size": len(neg_train),
        "val_negative_size": len(neg_val),
        "test_negative_size": len(neg_test),
        "category_distribution": dict(Counter(ex["category"] for ex in positives)),
    }
    with open(os.path.join(args.out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"Built dataset in {args.out_dir}")
    print(f"  Skills: {len(skill_dict)}")
    print(f"  Train / Val / Test: {len(train)} / {len(val)} / {len(test)}")
    if negatives:
        print(f"  Negatives: {len(negatives)} total")
    print(f"  Example full_text:")
    if train:
        print(f"    {train[0]['full_text'][:220]}")


if __name__ == "__main__":
    main()
