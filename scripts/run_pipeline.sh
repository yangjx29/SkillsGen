#!/bin/bash
# Full pipeline: crawl → generate → train → evaluate
# Run from skillsGen/ root directory

set -e
cd "$(dirname "$0")/.."

QWEN3_32B=/home/Dataset/Models/Qwen/Qwen3-32B
QWEN3B=/home/Dataset/Models/Qwen/Qwen2.5-3B-Instruct
VLLM_PORT=8001   # use 8001 to avoid conflict with other services

# ── Step 0: Prepare SkillsBench test set ────────────────────────────────────
echo "=== Step 0: Prepare SkillsBench ==="
python data/prepare_skillsbench.py --out_dir data/skillsbench

# ── Step 1: Crawl skills from GitHub ────────────────────────────────────────
echo "=== Step 1: Crawl GitHub skills ==="
python data/crawl_github_skills.py \
    --out_file data/raw_skills.jsonl \
    --max_skills 80000 \
    --github_token "${GITHUB_TOKEN:-}" \
    --resume

# ── Step 2: Launch Qwen3-32B vllm server ────────────────────────────────────
echo "=== Step 2: Launch Qwen3-32B vllm server ==="
python -m vllm.entrypoints.openai.api_server \
    --model "$QWEN3_32B" \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.85 \
    --port $VLLM_PORT \
    --served-model-name qwen3-32b \
    --max-model-len 4096 &
VLLM_PID=$!
echo "vllm PID: $VLLM_PID"

# Wait for server to be ready
echo "Waiting for vllm server..."
until curl -s http://localhost:$VLLM_PORT/v1/models > /dev/null; do
    sleep 5
done
echo "vllm server ready."

# ── Step 3: Generate questions ───────────────────────────────────────────────
echo "=== Step 3: Generate questions with Qwen3-32B ==="
python data/generate_questions.py \
    --skills_file data/raw_skills.jsonl \
    --out_file data/train_questions.jsonl \
    --target_pairs 40000 \
    --model qwen3-32b \
    --api_base "http://localhost:$VLLM_PORT/v1" \
    --n_workers 16 \
    --resume

# Kill vllm server (save GPU for training)
kill $VLLM_PID 2>/dev/null || true
sleep 5

# ── Step 4: Build train/val/test datasets ─────────────────────────────────────
echo "=== Step 4: Build datasets ==="
python data/build_datasets.py \
    --pairs_files data/train_questions_dedup.jsonl \
    --skills_files data/raw_skills.jsonl \
    --out_dir data/processed

# ── Step 5: Phase 1 — Supervised pre-training ────────────────────────────────
echo "=== Step 5: Supervised pre-training (Qwen2.5-3B) ==="
python train_rl.py \
    --model "$QWEN3B" \
    --phase supervised \
    --train_file data/processed/train.jsonl \
    --val_file data/processed/val.jsonl \
    --num_epochs_supervised 20 \
    --lr 1e-3 \
    --log_every 200 \
    --save_dir checkpoints/qwen3b \
    --supervised_objective mixed

# ── Step 6: Phase 2 — RL fine-tuning ─────────────────────────────────────────
echo "=== Step 6: RL fine-tuning ==="

# Re-launch vllm for LLM judge during RL
python -m vllm.entrypoints.openai.api_server \
    --model "$QWEN3_32B" \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.7 \
    --port $VLLM_PORT \
    --served-model-name qwen3-32b &
VLLM_PID=$!
until curl -s http://localhost:$VLLM_PORT/v1/models > /dev/null; do sleep 5; done

python train_rl.py \
    --model "$QWEN3B" \
    --phase rl \
    --load_path checkpoints/qwen3b/phase1/best.pth \
    --train_file data/processed/train.jsonl \
    --val_file data/processed/val.jsonl \
    --alpha 0.3 --beta 0.7 \
    --num_epochs_rl 10 \
    --lr_rl 1e-4 \
    --judge_api_base "http://localhost:$VLLM_PORT/v1" \
    --save_dir checkpoints/qwen3b

kill $VLLM_PID 2>/dev/null || true

# ── Step 7: Evaluate on in-domain test split ──────────────────────────────────
echo "=== Step 7: Evaluate on processed test split ==="
python inference.py \
    --model "$QWEN3B" \
    --data_dir data/processed \
    --load_path checkpoints/qwen3b/phase2/best.pth \
    --out_file outputs/processed_test_eval.jsonl

echo "=== Pipeline complete ==="
