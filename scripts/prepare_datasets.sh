#!/bin/bash
# Data-only pipeline: crawl skills -> generate query pairs -> build train/val/test datasets

set -e
cd "$(dirname "$0")/.."

QWEN3_32B=${QWEN3_32B:-/home/Dataset/Models/Qwen/Qwen3-32B}
VLLM_PORT=${VLLM_PORT:-8001}
RAW_SKILLS=${RAW_SKILLS:-data/raw_skills.jsonl}
TRAIN_QUESTIONS=${TRAIN_QUESTIONS:-data/train_questions.jsonl}
PROCESSED_DIR=${PROCESSED_DIR:-data/processed}
MAX_SKILLS=${MAX_SKILLS:-80000}
TARGET_PAIRS=${TARGET_PAIRS:-40000}

echo "=== Step 0: Prepare SkillsBench benchmark ==="
python data/prepare_skillsbench.py --out_dir data/skillsbench

echo "=== Step 1: Crawl skill library ==="
python data/crawl_github_skills.py \
    --out_file "$RAW_SKILLS" \
    --max_skills "$MAX_SKILLS" \
    --github_token "${GITHUB_TOKEN:-}" \
    --resume

echo "=== Step 2: Launch Qwen3-32B vLLM for reverse query generation ==="
python -m vllm.entrypoints.openai.api_server \
    --model "$QWEN3_32B" \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.85 \
    --port "$VLLM_PORT" \
    --served-model-name qwen3-32b \
    --max-model-len 4096 &
VLLM_PID=$!

echo "Waiting for vLLM server..."
until curl -s "http://localhost:$VLLM_PORT/v1/models" > /dev/null; do
    sleep 5
done

echo "=== Step 3: Generate train_questions + train_questions_dedup ==="
python data/generate_questions.py \
    --skills_file "$RAW_SKILLS" \
    --out_file "$TRAIN_QUESTIONS" \
    --target_pairs "$TARGET_PAIRS" \
    --model qwen3-32b \
    --api_base "http://localhost:$VLLM_PORT/v1" \
    --n_workers 16 \
    --resume

kill "$VLLM_PID" 2>/dev/null || true
sleep 5

echo "=== Step 4: Build train/val/test splits for training ==="
python data/build_datasets.py \
    --pairs_files "${TRAIN_QUESTIONS%.jsonl}_dedup.jsonl" \
    --skills_files "$RAW_SKILLS" \
    --out_dir "$PROCESSED_DIR"

echo "=== Dataset preparation complete ==="
echo "Raw skill library:        $RAW_SKILLS"
echo "Deduped question pairs:   ${TRAIN_QUESTIONS%.jsonl}_dedup.jsonl"
echo "Processed train dataset:  $PROCESSED_DIR/train.jsonl"
echo "Processed val dataset:    $PROCESSED_DIR/val.jsonl"
echo "Processed test dataset:   $PROCESSED_DIR/test.jsonl"
