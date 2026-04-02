"""
train_rl.py — Two-phase SkillLM training with joint RL reward.

Phase 1 (Supervised Pre-training):
  Standard cross-entropy on (question → skill_token) pairs from Qwen3-32B generation.
  Trains skill_embed to recognize skill intent from context.

Phase 2 (RL Fine-tuning with REINFORCE):
  Joint reward:
    R = alpha * R_selection + beta * R_execution

  R_selection: 1.0 if predicted skill == ground truth, else 0.0
  R_execution: LLM-as-judge score (0.0–1.0) for "does this skill help solve the task?"
               On SkillsBench tasks with verifiers: binary pass/fail.
               On synthetic data: cosine similarity to ground truth skill embedding.

  REINFORCE with baseline (running mean) to reduce variance.

Usage:
    # Phase 1 only (supervised):
    python train_rl.py --phase supervised \
        --model /home/Dataset/Models/Qwen/Qwen2.5-3B-Instruct \
        --data_dir data \
        --train_file data/train_questions_dedup.jsonl

    # Phase 2 (RL fine-tuning after Phase 1):
    python train_rl.py --phase rl \
        --model /home/Dataset/Models/Qwen/Qwen2.5-3B-Instruct \
        --load_path checkpoints/.../phase1_best.pth \
        --train_file data/train_questions_dedup.jsonl \
        --skillsbench_dir data/skillsbench \
        --alpha 0.3 --beta 0.7
"""

import os
import sys
import json
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, os.path.dirname(__file__))
from model.skill_lm import SkillLM


# ---------------------------------------------------------------------------
# Dataset for generated questions
# ---------------------------------------------------------------------------

class GeneratedSkillDataset:
    """
    Loads Qwen3-32B generated (question, skill) pairs.
    Builds input_ids + labels on the fly using the SkillLM tokenizer.
    """

    def __init__(
        self,
        data_file: str,
        skill_dict: Dict[str, int],
        tokenizer,
        vocab_size: int,
        max_length: int = 256,
        include_negatives: bool = False,
    ):
        self.skill_dict    = skill_dict
        self.tokenizer     = tokenizer
        self.vocab_size    = vocab_size
        self.max_length    = max_length

        # Build prompt template
        # Input: "Task: {question}\nSkill:"  → model should predict skill token next
        self.prompt_template = "Task: {question}\nThe appropriate skill to use is:"

        raw = []
        with open(data_file) as f:
            for line in f:
                try:
                    raw.append(json.loads(line))
                except Exception:
                    pass

        if not include_negatives:
            raw = [r for r in raw if not r.get("is_negative", False)]

        # Only keep skills that are in our skill_dict
        # Support both formats:
        #   new: {"question": ..., "skill_name": ..., "skill_key": "<skill>"}
        #   old: {"question": ..., "skill_name": ..., "difficulty": ..., "is_negative": ...}
        self.samples = []
        for r in raw:
            skill_key = r.get("skill_key") or f"<{r['skill_name']}>"
            if skill_key in skill_dict:
                r["skill_key"] = skill_key
                self.samples.append(r)

        print(f"Loaded {len(self.samples)} training examples "
              f"({len(raw) - len(self.samples)} skipped: skill not in dict)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx) -> Dict:
        sample = self.samples[idx]
        skill_key = sample["skill_key"]
        skill_id  = self.skill_dict[skill_key]

        # Support both field names: "query" (real data) and "question" (legacy)
        q = sample.get("query") or sample.get("question", "")
        prompt = self.prompt_template.format(question=q)

        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        input_ids = enc["input_ids"].squeeze(0)   # (T,)
        labels    = input_ids.clone()

        # The skill token should be predicted at the LAST position
        # (immediately after the prompt ends)
        # Set last position label to vocab_size + skill_id
        skill_pos = len(input_ids) - 1
        labels[skill_pos] = self.vocab_size + skill_id

        # skill_positions: {seq_pos → skill_id}
        # Used by _build_inputs_embeds so the forward pass injects the trainable
        # skill embedding at this position (train-inference consistency).
        skill_positions = {skill_pos: skill_id}

        q_field = sample.get("query") or sample.get("question", "")
        return {
            "input_ids":       input_ids.unsqueeze(0),
            "labels":          labels.unsqueeze(0),
            "skill_id":        skill_id,
            "skill_key":       skill_key,
            "skill_positions": skill_positions,
            "question":        q_field,
            "difficulty":      sample.get("difficulty", sample.get("neg_type", "medium")),
        }


# ---------------------------------------------------------------------------
# Reward functions
# ---------------------------------------------------------------------------

class SelectionReward:
    """R_selection: binary reward for predicting the correct skill token."""

    def __call__(self, predicted_skill_id: int, gt_skill_id: int) -> float:
        return 1.0 if predicted_skill_id == gt_skill_id else 0.0


class EmbeddingProxyReward:
    """
    R_execution proxy: cosine similarity between predicted skill embedding
    and ground truth skill embedding.
    Approximates "how useful is this skill compared to the correct one?"
    Used when real execution is not available.
    """

    def __init__(self, skill_embed_weight: torch.Tensor):
        # Normalize embeddings once
        norms = skill_embed_weight.norm(dim=1, keepdim=True).clamp(min=1e-8)
        self.normalized = (skill_embed_weight / norms).detach().cpu()

    def __call__(self, predicted_skill_id: int, gt_skill_id: int) -> float:
        if predicted_skill_id == gt_skill_id:
            return 1.0
        if predicted_skill_id < 0 or predicted_skill_id >= len(self.normalized):
            return 0.0
        sim = torch.dot(
            self.normalized[predicted_skill_id],
            self.normalized[gt_skill_id]
        ).item()
        # Map [-1,1] → [0,1] with a threshold (similarity < 0.3 → 0 reward)
        return max(0.0, (sim - 0.3) / 0.7)


class LLMJudgeReward:
    """
    R_execution via LLM-as-judge.
    Ask Qwen3-32B: "Given task X, does skill Y help solve it?"
    Returns 0.0–1.0.
    Used during RL phase for harder judgment calls.
    """

    JUDGE_PROMPT = """You are evaluating whether a chosen skill is appropriate for a given task.

Task: {task}

Chosen skill: {skill_name}
Skill description: {skill_desc}

Ground truth skill: {gt_skill_name}

Rate the appropriateness of the chosen skill on a scale of 0.0 to 1.0:
- 1.0: The chosen skill is the correct skill or equally effective
- 0.5: The chosen skill is somewhat relevant but not ideal
- 0.0: The chosen skill is wrong or irrelevant

Respond with ONLY a number between 0.0 and 1.0."""

    def __init__(self, api_base: str, model: str, api_key: str = "none"):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=api_base)
        self.model  = model
        self._cache = {}  # Simple cache to avoid re-evaluating same pairs

    def __call__(
        self,
        task: str,
        pred_skill_name: str,
        pred_skill_desc: str,
        gt_skill_name: str,
    ) -> float:
        cache_key = f"{task[:50]}:{pred_skill_name}:{gt_skill_name}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        if pred_skill_name == gt_skill_name:
            return 1.0

        prompt = self.JUDGE_PROMPT.format(
            task=task[:300],
            skill_name=pred_skill_name,
            skill_desc=pred_skill_desc[:200],
            gt_skill_name=gt_skill_name,
        )
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            score = float(resp.choices[0].message.content.strip())
            score = max(0.0, min(1.0, score))
        except Exception:
            score = 0.0

        self._cache[cache_key] = score
        return score


# ---------------------------------------------------------------------------
# REINFORCE training
# ---------------------------------------------------------------------------

class REINFORCETrainer:
    """
    Simple REINFORCE with:
    - Running mean baseline to reduce variance
    - Joint reward R = alpha * R_sel + beta * R_exec
    - Entropy bonus to encourage exploration
    """

    def __init__(
        self,
        model: SkillLM,
        alpha: float = 0.3,
        beta:  float = 0.7,
        entropy_coeff: float = 0.01,
        baseline_momentum: float = 0.99,
    ):
        self.model  = model
        self.alpha  = alpha
        self.beta   = beta
        self.entropy_coeff = entropy_coeff
        self.baseline = 0.0
        self.baseline_momentum = baseline_momentum

    def sample_skill(self, input_ids: torch.Tensor, temperature: float = 1.0) -> Tuple[int, torch.Tensor]:
        """
        Sample a skill token from the model distribution.
        Returns (skill_id, log_prob_tensor).
        """
        token_logits, h = self.model._forward_base(input_ids)
        skill_logits = self.model.skill_embed(h[:, -1, :].float())   # (1, K)
        # Use only skill logits for skill selection (don't compete with vocab)
        skill_probs = torch.softmax(skill_logits / temperature, dim=-1)  # (1, K)

        dist = torch.distributions.Categorical(probs=skill_probs)
        sampled = dist.sample()                         # (1,)
        log_prob = dist.log_prob(sampled)               # (1,)
        entropy  = dist.entropy()                       # (1,) for entropy bonus

        return sampled.item(), log_prob, entropy

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        reward: float,
        sampled_skill_id: int,
    ) -> torch.Tensor:
        """Compute REINFORCE loss: -(R - baseline) * log_prob + entropy_bonus."""
        # Update baseline (running mean)
        self.baseline = (self.baseline_momentum * self.baseline +
                         (1 - self.baseline_momentum) * reward)

        skill_id_tensor = torch.tensor([sampled_skill_id], device=self.model.device)

        token_logits, h = self.model._forward_base(input_ids)
        skill_logits = self.model.skill_embed(h[:, -1, :].float())
        skill_probs  = torch.softmax(skill_logits, dim=-1)

        dist     = torch.distributions.Categorical(probs=skill_probs)
        log_prob = dist.log_prob(skill_id_tensor)
        entropy  = dist.entropy()

        advantage = reward - self.baseline
        loss = -(advantage * log_prob).mean() - self.entropy_coeff * entropy.mean()
        return loss


# ---------------------------------------------------------------------------
# Training phases
# ---------------------------------------------------------------------------

def compute_metrics(results, skill_list):
    all_tp = all_pred = all_true = 0
    for i in range(len(skill_list)):
        tp   = sum(r[i] for r in results["tp"])
        pred = sum(r[i] for r in results["pred"])
        true = sum(r[i] for r in results["true"])
        all_tp   += tp
        all_pred += pred
        all_true += true
    p  = all_tp / (all_pred + 1e-8)
    r  = all_tp / (all_true + 1e-8)
    f1 = 2 * p * r / (p + r + 1e-8)
    return {"precision": p, "recall": r, "f1": f1,
            "tp": all_tp, "pred": all_pred, "true": all_true}


def train_supervised(args, model: SkillLM, train_dataset, val_dataset, skill_list):
    """Phase 1: Supervised cross-entropy on skill token positions."""
    print("\n=== Phase 1: Supervised Pre-training ===")

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.num_epochs * len(train_dataset)
    )

    best_f1    = 0.0
    best_path  = None
    save_dir   = os.path.join(args.save_dir, "phase1")
    os.makedirs(save_dir, exist_ok=True)

    for epoch in range(args.num_epochs_supervised):
        model.train()
        indices = list(range(len(train_dataset)))
        random.shuffle(indices)

        train_results = defaultdict(list)
        total_loss    = 0.0

        for step, idx in enumerate(tqdm(indices, desc=f"Epoch {epoch+1}")):
            batch = train_dataset[idx]
            optimizer.zero_grad()
            loss, result = model.get_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            for k, v in result.items():
                train_results[k].append(v)

            if (step + 1) % args.log_every == 0:
                m = compute_metrics(train_results, skill_list)
                print(f"  [step {step+1}] loss={total_loss/args.log_every:.4f}  "
                      f"F1={m['f1']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}")
                train_results = defaultdict(list)
                total_loss    = 0.0

        # Validation
        model.eval()
        val_results = defaultdict(list)
        val_loss = 0.0
        with torch.no_grad():
            for idx in range(len(val_dataset)):
                batch = val_dataset[idx]
                loss, result = model.get_loss(batch)
                val_loss += loss.item()
                for k, v in result.items():
                    val_results[k].append(v)

        val_m = compute_metrics(val_results, skill_list)
        print(f"\nEpoch {epoch+1} val — F1={val_m['f1']:.3f}  "
              f"P={val_m['precision']:.3f}  R={val_m['recall']:.3f}  "
              f"loss={val_loss/max(1,len(val_dataset)):.4f}")

        ckpt = os.path.join(save_dir, f"epoch_{epoch+1}_f1={val_m['f1']:.3f}.pth")
        torch.save(model.skill_embed.state_dict(), ckpt)

        if val_m["f1"] > best_f1:
            best_f1   = val_m["f1"]
            best_path = os.path.join(save_dir, "best.pth")
            torch.save(model.skill_embed.state_dict(), best_path)
            print(f"  *** New best F1={best_f1:.3f}, saved to {best_path}")

    print(f"\nPhase 1 complete. Best F1={best_f1:.3f}")
    return best_path


def train_rl(args, model: SkillLM, train_dataset, val_dataset,
             skill_list, skill_info: Dict):
    """Phase 2: REINFORCE with joint reward R = alpha*R_sel + beta*R_exec."""
    print(f"\n=== Phase 2: RL Fine-tuning (alpha={args.alpha}, beta={args.beta}) ===")

    trainer   = REINFORCETrainer(model, alpha=args.alpha, beta=args.beta)
    sel_reward = SelectionReward()
    exec_reward = EmbeddingProxyReward(model.skill_embed.weight)

    # Optional: LLM judge (only if API available)
    judge = None
    if args.judge_api_base:
        try:
            judge = LLMJudgeReward(args.judge_api_base, args.judge_model)
            print(f"  LLM judge enabled: {args.judge_model}")
        except Exception as e:
            print(f"  LLM judge unavailable: {e}, using proxy reward")

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr_rl
    )

    save_dir = os.path.join(args.save_dir, "phase2")
    os.makedirs(save_dir, exist_ok=True)

    best_sel_acc = 0.0

    for epoch in range(args.num_epochs_rl):
        model.train()
        indices = list(range(len(train_dataset)))
        random.shuffle(indices)

        stats = defaultdict(list)

        for step, idx in enumerate(tqdm(indices, desc=f"RL Epoch {epoch+1}")):
            batch = train_dataset[idx]
            input_ids = batch["input_ids"].to(model.device)
            gt_skill_id = batch["skill_id"]

            # Sample action (skill selection)
            sampled_skill_id, log_prob, entropy = trainer.sample_skill(
                input_ids, temperature=args.rl_temperature
            )

            # Compute rewards
            r_sel = sel_reward(sampled_skill_id, gt_skill_id)
            r_exec = exec_reward(sampled_skill_id, gt_skill_id)

            # LLM judge for hard examples (where r_sel = 0)
            if judge is not None and r_sel == 0 and random.random() < 0.3:
                pred_key = model.skill_list.get(sampled_skill_id, "unknown")
                gt_key   = batch["skill_key"]
                pred_info = skill_info.get(pred_key, {})
                r_exec = judge(
                    task=batch["question"],
                    pred_skill_name=pred_key,
                    pred_skill_desc=pred_info.get("description", ""),
                    gt_skill_name=gt_key,
                )

            # Joint reward
            reward = args.alpha * r_sel + args.beta * r_exec

            # REINFORCE update
            optimizer.zero_grad()
            loss = trainer.compute_loss(input_ids, reward, sampled_skill_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            stats["reward"].append(reward)
            stats["r_sel"].append(r_sel)
            stats["r_exec"].append(r_exec)
            stats["loss"].append(loss.item())

            if (step + 1) % args.log_every == 0:
                print(f"  [step {step+1}] "
                      f"reward={np.mean(stats['reward']):.3f}  "
                      f"R_sel={np.mean(stats['r_sel']):.3f}  "
                      f"R_exec={np.mean(stats['r_exec']):.3f}  "
                      f"loss={np.mean(stats['loss']):.4f}  "
                      f"baseline={trainer.baseline:.3f}")
                stats = defaultdict(list)

        # Validation: evaluate skill selection accuracy
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for idx in range(min(len(val_dataset), 500)):
                batch = val_dataset[idx]
                input_ids = batch["input_ids"].to(model.device)

                token_logits, h = model._forward_base(input_ids)
                skill_logits = model.skill_embed(h[:, -1, :].float())
                pred_skill_id = skill_logits.argmax(dim=-1).item()

                if pred_skill_id == batch["skill_id"]:
                    correct += 1
                total += 1

        sel_acc = correct / max(total, 1)
        print(f"\nRL Epoch {epoch+1} — Selection Accuracy: {sel_acc:.3f} ({correct}/{total})")

        ckpt = os.path.join(save_dir, f"epoch_{epoch+1}_acc={sel_acc:.3f}.pth")
        torch.save(model.skill_embed.state_dict(), ckpt)

        if sel_acc > best_sel_acc:
            best_sel_acc = sel_acc
            best_path = os.path.join(save_dir, "best.pth")
            torch.save(model.skill_embed.state_dict(), best_path)
            print(f"  *** New best selection accuracy={best_sel_acc:.3f}")

    print(f"\nPhase 2 complete. Best selection accuracy={best_sel_acc:.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    # Model
    parser.add_argument("--model",      default="/home/Dataset/Models/Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--load_path",  default=None, help="Pre-trained skill_embed checkpoint")
    parser.add_argument("--save_dir",   default="checkpoints/rl")

    # Data
    parser.add_argument("--train_file",      default="data/train_questions_dedup.jsonl")
    parser.add_argument("--val_split",       type=float, default=0.1)
    parser.add_argument("--skill_dict_file", default=None,
                        help="JSON mapping skill names to IDs. Auto-built from data if not provided.")
    parser.add_argument("--max_length",      type=int, default=256)

    # Phase selection
    parser.add_argument("--phase", default="supervised",
                        choices=["supervised", "rl", "both"],
                        help="Which training phase to run")

    # Supervised phase
    parser.add_argument("--num_epochs_supervised", type=int, default=20)
    parser.add_argument("--lr",                    type=float, default=1e-3)

    # RL phase
    parser.add_argument("--num_epochs_rl",  type=int,   default=10)
    parser.add_argument("--lr_rl",          type=float, default=1e-4)
    parser.add_argument("--alpha",          type=float, default=0.3,
                        help="Weight for R_selection")
    parser.add_argument("--beta",           type=float, default=0.7,
                        help="Weight for R_execution")
    parser.add_argument("--rl_temperature", type=float, default=1.0)
    parser.add_argument("--judge_api_base", default=None,
                        help="vllm API base for LLM judge (optional)")
    parser.add_argument("--judge_model",    default="qwen3-32b")

    # Misc
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--seed",      type=int, default=1)

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Base model: {args.model}")

    # Build skill dict from training data
    if args.skill_dict_file and os.path.exists(args.skill_dict_file):
        skill_dict = json.load(open(args.skill_dict_file))
    else:
        print("Building skill dict from training data...")
        skill_names = set()
        with open(args.train_file) as f:
            for line in f:
                try:
                    ex = json.loads(line)
                    skill_names.add(f"<{ex['skill_name']}>")
                except Exception:
                    pass
        skill_dict = {s: i for i, s in enumerate(sorted(skill_names))}
        print(f"  Found {len(skill_dict)} unique skills")

        # Save for reuse
        os.makedirs(args.save_dir, exist_ok=True)
        dict_path = os.path.join(args.save_dir, "skill_dict.json")
        json.dump(skill_dict, open(dict_path, "w"), indent=2)
        print(f"  Saved to {dict_path}")

    skill_list = list(skill_dict.keys())

    # Load model
    print(f"Loading SkillLM ({len(skill_dict)} skills)...")
    model = SkillLM(args.model, skill_dict, load_path=args.load_path, device=device)

    # Load and split dataset
    from model.skill_lm import SkillLM as _  # ensure imports are clean
    full_dataset = GeneratedSkillDataset(
        args.train_file, skill_dict, model.tokenizer,
        model.vocab_size, max_length=args.max_length
    )
    n_val   = max(1, int(len(full_dataset) * args.val_split))
    n_train = len(full_dataset) - n_val
    indices = list(range(len(full_dataset)))
    random.shuffle(indices)

    class SubsetDataset:
        def __init__(self, dataset, indices):
            self.dataset = dataset
            self.indices = indices
        def __len__(self): return len(self.indices)
        def __getitem__(self, i): return self.dataset[self.indices[i]]

    train_dataset = SubsetDataset(full_dataset, indices[:n_train])
    val_dataset   = SubsetDataset(full_dataset, indices[n_train:])
    print(f"Train: {len(train_dataset)}  Val: {len(val_dataset)}")

    # Run phases
    if args.phase in ("supervised", "both"):
        best_phase1 = train_supervised(args, model, train_dataset, val_dataset, skill_list)
        if args.phase == "both" and best_phase1:
            print(f"\nLoading best Phase 1 checkpoint: {best_phase1}")
            model._load_skill_embeddings(best_phase1)

    if args.phase in ("rl", "both"):
        # Build skill_info for LLM judge
        skill_info = {}
        with open(args.train_file) as f:
            for line in f:
                try:
                    ex = json.loads(line)
                    key = f"<{ex['skill_name']}>"
                    if key not in skill_info:
                        skill_info[key] = {"description": ex.get("description", "")}
                except Exception:
                    pass
        train_rl(args, model, train_dataset, val_dataset, skill_list, skill_info)


if __name__ == "__main__":
    main()
