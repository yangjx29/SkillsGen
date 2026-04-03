# SkillsGen: Learnable Skill Routing via Embedding Injection for LLMs

SkillsGen is a **learnable skill routing system** that enables LLMs to automatically select the most appropriate skill for a given task and inject the skill's semantic embedding into the generation sequence. Unlike tool-calling approaches that stop generation to invoke external tools, SkillsGen treats skill tokens as **soft conditioning signals** that influence downstream text generation through attention.

## Key Results

On a test set of 297 skills with 1 query per skill:

| Model | Test Accuracy |
|-------|:------------:|
| Zero-shot (no skill embedding) | 0.0% |
| Phase 1 (supervised pre-training) | **69.0%** |
| Phase 2 (RL fine-tuning) | 66.3% |

The supervised skill embedding training takes a Qwen2.5-3B model from zero skill selection ability to **69% accuracy across 297 distinct skills** — demonstrating that parameterized skill embeddings can effectively replace text-based skill matching.

## Architecture

```
SkillLM
├── model: AutoModelForCausalLM (frozen)
├── tokenizer
└── skill_embed: nn.Linear(hidden_dim, num_skills, bias=False)
    └── weight[k] = trainable embedding for skill k
```

**How it works:**
1. The vocabulary is extended: `logits = concat([token_logits (V), skill_logits (K)])`
2. When the model predicts a skill token (`id >= vocab_size`), the corresponding skill embedding is injected into the sequence
3. Generation continues with the skill embedding influencing subsequent tokens via attention
4. Only `skill_embed` is trained; the base LM remains frozen

<!-- **Key difference from ToolkenGPT:** SkillsGen does not stop generation to invoke external tools. Instead, skill embeddings act as soft conditioning signals that modulate the generation process. -->

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch >= 2.0
- A base model (e.g., `Qwen2.5-3B-Instruct`)
- An OpenAI-compatible vLLM service for data generation (e.g., `Qwen3-VL-32B-Instruct`)

```bash
pip install -r requirements.txt
```

### Full Pipeline Reproduction

The entire pipeline — from data collection to evaluation — can be reproduced in 6 steps:

#### Step 1: Crawl Skills from GitHub

Extract skill definitions from cached GitHub repositories (or crawl fresh):

```bash
python data/crawl_github_skills.py \
    --out_file data/raw_skills.jsonl \
    --max_skills 500 \
    --repo_cache_dir data/.repo_cache \
    --prefer_git_clone
```

This parses SKILL.md files (with YAML frontmatter support), applies quality filtering, and infers categories. Expected output: 200-500 skills.

#### Step 2: Generate Query-Skill Pairs

Use an LLM to reverse-generate task descriptions for each skill (requires a running vLLM service):

```bash
python data/generate_questions.py \
    --skills_file data/raw_skills.jsonl \
    --out_file data/train_questions.jsonl \
    --target_pairs 3000 \
    --model "Qwen3-VL-32B-Instruct" \
    --api_base "http://localhost:9251/v1" \
    --n_pos 5 --n_neg_per_type 1 \
    --n_workers 4 --resume
```

For each skill, generates 5 positive queries and 3 hard negatives (same-domain-different-problem, same-tech-different-use, over-generalized). Expected output: 2000-3000 deduplicated pairs.

#### Step 3: Build Train/Val/Test Splits

```bash
python data/build_datasets.py \
    --pairs_files data/train_questions_dedup.jsonl \
    --skills_files data/raw_skills.jsonl \
    --out_dir data/processed
```

Performs stratified splitting by skill, ensuring each skill appears in all splits. Outputs: `train.jsonl`, `val.jsonl`, `test.jsonl`, `skill_dict.json`.

#### Step 4: Supervised Pre-training (Phase 1)

```bash
CUDA_VISIBLE_DEVICES=0 python train_rl.py \
    --model /path/to/Qwen2.5-3B-Instruct \
    --phase supervised \
    --train_file data/processed/train.jsonl \
    --val_file data/processed/val.jsonl \
    --skill_dict_file data/processed/skill_dict.json \
    --num_epochs_supervised 10 \
    --lr 1e-3 --log_every 50 \
    --save_dir checkpoints/qwen3b \
    --supervised_objective selection
```

Trains the skill embedding layer using cross-entropy loss on skill token prediction. The base LM is frozen — only the `skill_embed` layer (~2.4MB) is updated. Expected: validation F1 0.5-0.7 within 10 epochs.

#### Step 5: RL Fine-tuning (Phase 2, Optional)

```bash
CUDA_VISIBLE_DEVICES=0 python train_rl.py \
    --model /path/to/Qwen2.5-3B-Instruct \
    --phase rl \
    --load_path checkpoints/qwen3b/phase1/best.pth \
    --train_file data/processed/train.jsonl \
    --val_file data/processed/val.jsonl \
    --skill_dict_file data/processed/skill_dict.json \
    --alpha 0.3 --beta 0.7 \
    --num_epochs_rl 5 --lr_rl 1e-4 \
    --save_dir checkpoints/qwen3b \
    --supervised_objective selection
```

Uses REINFORCE with a joint reward: `R = alpha * R_selection + beta * R_execution`. The default execution reward is embedding cosine similarity (no external API needed).

#### Step 6: Evaluation

Run three-way comparison (zero-shot vs Phase 1 vs Phase 2):

```bash
# Zero-shot baseline
python inference.py \
    --model /path/to/Qwen2.5-3B-Instruct \
    --data_dir data/processed --split test \
    --out_file outputs/zeroshot.jsonl

# Phase 1 (supervised)
python inference.py \
    --model /path/to/Qwen2.5-3B-Instruct \
    --data_dir data/processed --split test \
    --load_path checkpoints/qwen3b/phase1/best.pth \
    --out_file outputs/phase1.jsonl

# Phase 2 (RL)
python inference.py \
    --model /path/to/Qwen2.5-3B-Instruct \
    --data_dir data/processed --split test \
    --load_path checkpoints/qwen3b/phase2/best.pth \
    --out_file outputs/phase2.jsonl
```

### One-Shot Pipeline

For convenience, the full pipeline can be run with a single script:

```bash
bash scripts/run_pipeline.sh
```

## Experiment Details

### Data Statistics

| Dataset | Count |
|---------|------:|
| Crawled skills | 459 |
| Query-skill pairs (after dedup) | 3,000 |
| Positive pairs | 1,485 |
| Hard negative pairs | 1,515 |
| Skills in final dataset | 297 |
| Train split | 891 |
| Validation split | 297 |
| Test split | 297 |

**Category distribution** (17 categories):

| Category | Count | Category | Count |
|----------|------:|----------|------:|
| general | 425 | file_system | 175 |
| web_search | 125 | api_integration | 100 |
| security | 95 | code_execution | 90 |
| devops | 90 | ai_ml | 85 |
| version_control | 70 | data_analysis | 55 |
| geospatial | 55 | finance | 45 |
| database | 30 | communication | 15 |
| knowledge_retrieval | 15 | text_processing | 10 |
| browser_automation | 5 | | |

### Training Curves

**Phase 1 — Supervised Pre-training (selection objective, lr=1e-3)**:

```
Epoch  1: val F1 = 0.404    Epoch  6: val F1 = 0.667
Epoch  2: val F1 = 0.448    Epoch  7: val F1 = 0.684  <- best
Epoch  3: val F1 = 0.576    Epoch  8: val F1 = 0.684
Epoch  4: val F1 = 0.633    Epoch  9: val F1 = 0.684
Epoch  5: val F1 = 0.636    Epoch 10: val F1 = 0.684
```

**Phase 2 — RL Fine-tuning (alpha=0.3, beta=0.7, lr=1e-4)**:

```
RL Epoch 1: val accuracy = 0.640  <- best
RL Epoch 2: val accuracy = 0.596
RL Epoch 3: val accuracy = 0.620
RL Epoch 4: val accuracy = 0.586
RL Epoch 5: val accuracy = 0.613
```

### Resource Requirements

| Step | Time | Hardware |
|------|------|----------|
| Step 1: Crawl skills | ~30s | CPU only |
| Step 2: Generate pairs | ~30-60min | vLLM service (32B model on 2+ GPUs) |
| Step 3: Build datasets | ~10s | CPU only |
| Step 4: Phase 1 training | ~6min | 1 GPU (~8GB for 3B model) |
| Step 5: Phase 2 RL | ~6min | 1 GPU (~8GB for 3B model) |
| Step 6: Evaluation | ~10min per model | 1 GPU |

Total wall-clock time (excluding model loading): **~1.5 hours**. Model loading dominates when GPU memory is constrained.

<!-- ## Project Structure

```
SkillsGen/
├── model/
│   ├── __init__.py
│   └── skill_lm.py              # Core model with embedding injection
├── data/
│   ├── crawl_github_skills.py   # Step 1: Crawl skill definitions
│   ├── generate_questions.py    # Step 2: Generate query-skill pairs
│   ├── build_datasets.py        # Step 3: Build train/val/test splits
│   ├── skill_dataset.py         # Full-sequence skill injection dataset
│   ├── prepare_skillsbench.py   # SkillsBench benchmark adapter
│   └── generate_synthetic.py    # Synthetic data for smoke testing
├── scripts/
│   ├── prepare_datasets.sh      # Data-only pipeline
│   └── run_pipeline.sh          # Full pipeline (data + train + eval)
├── train_rl.py                  # Main training entry (Phase 1 + Phase 2)
├── inference.py                 # Inference and evaluation
├── requirements.txt
├── PROJECT_CONTEXT.md           # Detailed project context and experiment log
└── README.md
``` -->



