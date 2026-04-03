# Data Formats

## 1. `data/raw_skills.jsonl`

One skill per line. This is the upstream skill library collected from GitHub / SkillsBench.

```json
{
  "id": "github:owner/repo:web_search",
  "name": "web_search",
  "description": "Search the web for up-to-date information on a topic.",
  "body": "# Web Search\n\n## Instructions\nUse search...",
  "category": "web_search",
  "source": "github",
  "url": "https://github.com/owner/repo/blob/main/SKILL.md"
}
```

Required fields:
- `id`
- `name`
- `description`
- `body`
- `category`
- `source`

Optional fields:
- `url`

## 2. `data/train_questions_dedup.jsonl`

One query-skill pair per line after reverse generation and deduplication.

```json
{
  "query": "Find the latest guidance on migrating a PostgreSQL database with minimal downtime.",
  "skill_name": "database_migration",
  "skill_key": "<database_migration>",
  "skill_id": "github:owner/repo:database_migration",
  "category": "database",
  "description": "Plan and execute relational database migrations safely.",
  "is_negative": false,
  "neg_type": null,
  "source": "github",
  "url": "https://github.com/owner/repo/blob/main/SKILL.md"
}
```

Required fields:
- `query`
- `skill_name`
- `skill_key`
- `skill_id`
- `category`
- `description`
- `is_negative`
- `source`

Optional fields:
- `neg_type`
- `url`

## 3. Processed splits: `data/processed/train.jsonl`, `val.jsonl`, `test.jsonl`

These are the official training and evaluation files consumed by the current training code.

```json
{
  "query": "Find the latest guidance on migrating a PostgreSQL database with minimal downtime.",
  "skill_name": "database_migration",
  "skill_key": "<database_migration>",
  "skill_id": "github:owner/repo:database_migration",
  "skill_index": 17,
  "skill_marker": "[SKILL]",
  "category": "database",
  "source": "github",
  "description": "Plan and execute relational database migrations safely.",
  "action": "I will inspect the migration constraints, identify the least disruptive migration path, and stage the rollout carefully.",
  "answer": "Then I will provide a migration plan that minimizes downtime and highlights the main operational risks.",
  "full_text": "Task: Find the latest guidance on migrating a PostgreSQL database with minimal downtime.\nAction: [SKILL]\nAssistant: I will inspect the migration constraints, identify the least disruptive migration path, and stage the rollout carefully. Then I will provide a migration plan that minimizes downtime and highlights the main operational risks.",
  "is_negative": false
}
```

Important notes:
- `skill_marker` is intentionally generic, currently `[SKILL]`.
- The actual skill identity should come from the injected skill embedding, not from literal text in `full_text`.
- `action + answer + full_text` are used for downstream supervision.

## 4. Negative splits: `train_negatives.jsonl`, `val_negatives.jsonl`, `test_negatives.jsonl`

These hold hard negatives and are not yet the main supervised training files.

```json
{
  "query": "Research the market and write a long investment report.",
  "skill_name": "stock_lookup",
  "skill_key": "<stock_lookup>",
  "skill_id": "github:owner/repo:stock_lookup",
  "category": "finance",
  "source": "github",
  "is_negative": true,
  "neg_type": "over_generalized"
}
```

## Build order

1. `python data/crawl_github_skills.py --out_file data/raw_skills.jsonl ...`
2. `python data/generate_questions.py --skills_file data/raw_skills.jsonl --out_file data/train_questions.jsonl ...`
3. This produces `data/train_questions_dedup.jsonl`
4. `python data/build_datasets.py --pairs_files data/train_questions_dedup.jsonl --skills_files data/raw_skills.jsonl --out_dir data/processed`

Or use:

```bash
bash scripts/prepare_datasets.sh
```
