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
from data.skill_dataset import prepare_token_indices


# ---------------------------------------------------------------------------
# Dataset for generated questions
# 数据集：加载 LLM 生成的 (query, skill) 训练对
# ---------------------------------------------------------------------------

class GeneratedSkillDataset:
    """
    加载 LLM 反向生成的 (query, skill) 对，构造模型输入。

    数据流：
      jsonl 样本 {"query": "...", "skill_key": "<xxx>"}
        → 拼 prompt: "Task: {query}\nThe appropriate skill to use is:"
        → tokenize → input_ids (1, T)
        → 附上 target_skill_id (正确 skill 的整数 ID)
      模型在 prompt 最后一个位置做 297 分类，预测 skill token。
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

        # prompt 模板：把用户 query 包装成分类 prompt
        # 模型需要在 "is:" 之后的位置，从扩展词表 (V+K) 中输出一个 skill token
        self.prompt_template = "Task: {question}\nThe appropriate skill to use is:"

        raw = []
        with open(data_file) as f:
            for line in f:
                try:
                    raw.append(json.loads(line))
                except Exception:
                    pass

        # 默认只保留正例，负例在 RL 阶段可选使用
        if not include_negatives:
            raw = [r for r in raw if not r.get("is_negative", False)]

        # 过滤：只保留 skill_dict 中存在的 skill（支持新旧字段格式）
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

    # 把样本变成模型输入。这里没有 labels 数组，没有 skill_positions。这是 selection 模式的特殊路径——整个序列只需要预测最后一个 token 是哪个 skill。
    def __getitem__(self, idx) -> Dict:
        """返回一个训练样本：input_ids (1,T) + target_skill_id (int)"""
        sample = self.samples[idx]
        skill_key = sample["skill_key"]              # 如 "<agent-ops-article-verification>"
        skill_id  = self.skill_dict[skill_key]        # 如 180（整数 ID）

        # 取 query 文本（兼容 "query" 和 "question" 两种字段名）
        q = sample.get("query") or sample.get("question", "")
        # 1. 拼模板
        prompt = self.prompt_template.format(question=q)

        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        # 2. tokenize
        input_ids = enc["input_ids"].squeeze(0)   # (T,)

        q_field = sample.get("query") or sample.get("question", "")
        # 3. 返回
        return {
            "input_ids":        input_ids.unsqueeze(0),  # (1, T) prompt 的 token 序列
            "target_skill_id":  skill_id,   # 正确 skill 的 ID，model.get_loss 用此做 CE target
            "skill_id":         skill_id,
            "skill_key":        skill_key,
            "question":         q_field,
            "prompt":           prompt,
            "difficulty":       sample.get("difficulty", sample.get("neg_type", "medium")),
        }


class SequenceSkillDataset:
    """
    Builds full-sequence supervision examples where the target text contains
    an explicit skill marker, so the injected skill embedding can be trained
    to improve downstream continuation.
    """

    def __init__(
        self,
        samples: List[Dict],
        skill_dict: Dict[str, int],
        tokenizer,
        max_length: int = 256,
        only_skilltoken: bool = False,
    ):
        self.samples = samples
        self.skill_dict = skill_dict
        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.vocab_size
        self.max_length = max_length
        self.only_skilltoken = only_skilltoken

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        skill_key = sample.get("skill_key") or f"<{sample['skill_name']}>"
        skill_id = self.skill_dict[skill_key]
        skill_marker = sample.get("skill_marker", skill_key)

        text = sample.get("text") or sample.get("full_text")
        if text is None:
            question = sample.get("query") or sample.get("question", "")
            action = sample.get("action")
            if action is None:
                action = f"{skill_marker}()"
            text = f"Task: {question}\nAction: {action}".strip()

        spans = prepare_token_indices(text, [skill_marker], self.tokenizer)
        if not spans:
            raise ValueError(f"Could not locate skill marker {skill_marker} in sample: {text[:120]}")

        start = spans[0]["start_token_idx"]
        end = spans[0]["end_token_idx"]

        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        input_ids = enc["input_ids"].squeeze(0)
        labels = input_ids.clone()

        if start < len(labels):
            labels[start] = self.vocab_size + skill_id
        for pos in range(start + 1, min(end, len(labels))):
            labels[pos] = -100

        if self.only_skilltoken:
            mask = labels < self.vocab_size
            labels[mask] = -100

        return {
            "input_ids": input_ids.unsqueeze(0),
            "labels": labels.unsqueeze(0),
            "skill_positions": {start: skill_id},
            "skill_id": skill_id,
            "skill_key": skill_key,
            "skill_marker": skill_marker,
            "text": text,
        }


# ---------------------------------------------------------------------------
# Reward functions — 奖励函数
# Phase 2 RL 使用的三种奖励信号
# ---------------------------------------------------------------------------

class SelectionReward:
    """R_selection: 选对 skill 得 1.0，选错得 0.0（最简单的 binary reward）"""

    def __call__(self, predicted_skill_id: int, gt_skill_id: int) -> float:
        return 1.0 if predicted_skill_id == gt_skill_id else 0.0


class EmbeddingProxyReward:
    """
    R_execution 的代理实现：用预测 skill 与正确 skill 的 embedding 余弦相似度近似
    "这个 skill 有多接近正确答案"。

    不需要外部 API，适合在无 LLM judge 时使用。
    缺点：Phase 1 训练后 embedding 已充分分离，此 reward 的区分度较弱。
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
    R_execution 的 LLM-as-judge 实现。
    让 Qwen3-32B 评估："给定任务 X，skill Y 是否适合？"
    返回 0.0~1.0 的连续分数。

    比 EmbeddingProxyReward 信号更丰富，但需要 vLLM 服务 + 更多计算时间。
    本次实验未启用此 reward（使用了 EmbeddingProxyReward）。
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
# REINFORCE training — RL 策略梯度训练器
# ---------------------------------------------------------------------------

class REINFORCETrainer:
    """
    REINFORCE 策略梯度训练器。

    核心公式：
      loss = -log_prob(sampled_skill) * (R - baseline) - entropy_coeff * entropy

    其中：
      R = alpha * R_selection + beta * R_execution
      baseline = 指数移动平均的历史 reward（减小方差）
      entropy bonus = 鼓励探索（防止 policy collapse 到单一 skill）

    训练循环：
      1. 从 skill 分布中按概率采样一个 skill（不是 argmax）
      2. 计算联合 reward
      3. 用 policy gradient 更新 skill_embed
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
        从模型的 skill 分布中按概率采样一个 skill。
        返回 (skill_id, log_prob, entropy)。
        注意：RL 阶段用采样（exploration），不用 argmax（exploitation）。
        """
        token_logits, h = self.model._forward_base(input_ids)
        skill_logits = self.model.skill_embed(h[:, -1, :].float())   # (1, K=297)
        # 只用 skill logits 做采样（不与普通词表竞争）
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
        """
        计算 REINFORCE 策略梯度 loss。

        loss = -log_prob(sampled_skill) * advantage - entropy_coeff * entropy
        advantage = reward - baseline
        baseline 用指数移动平均更新，减小梯度方差。
        """
        # 更新 baseline（指数移动平均）
        self.baseline = (self.baseline_momentum * self.baseline +
                         (1 - self.baseline_momentum) * reward)

        skill_id_tensor = torch.tensor([sampled_skill_id], device=self.model.device)

        token_logits, h = self.model._forward_base(input_ids)
        skill_logits = self.model.skill_embed(h[:, -1, :].float())
        skill_probs  = torch.softmax(skill_logits, dim=-1)

        dist     = torch.distributions.Categorical(probs=skill_probs)
        log_prob = dist.log_prob(skill_id_tensor)
        entropy  = dist.entropy()

        # 3. REINFORCE 梯度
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


def train_supervised(
    args,
    model: SkillLM,
    train_dataset,
    val_dataset,
    skill_list,
    sequence_train_dataset=None,
    sequence_val_dataset=None,
):
    """
    Phase 1: 监督预训练。

    在 prompt 末尾位置用 cross-entropy loss 训练 skill_embed 层。
    batch_size=1，逐样本处理，每 epoch 随机打乱 891 个训练样本。
    只有 skill_embed (3072×297) 被更新，Qwen2.5-3B 完全冻结。
    """
    print("\n=== Phase 1: Supervised Pre-training ===")

    # 只优化 requires_grad=True 的参数（即 skill_embed 层）
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )
    # 余弦退火学习率调度，T_max = 总步数
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.num_epochs_supervised * len(train_dataset))
    )

    best_f1    = -1.0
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
            batch = train_dataset[idx]       # 取一个样本 {input_ids, target_skill_id, ...}
            optimizer.zero_grad()
            # model.get_loss: forward → 扩展词表 logits → CE loss(target=vocab_size+skill_id)
            sel_loss, result = model.get_loss(batch)
            loss = sel_loss

            # sequence/mixed 模式：额外加上 skill 注入后续 token 的生成 loss
            if args.supervised_objective in ("sequence", "mixed"):
                if sequence_train_dataset is None:
                    raise ValueError(
                        f"supervised_objective={args.supervised_objective} requires sequence supervision data"
                    )
                seq_batch = sequence_train_dataset[idx]
                seq_loss, _ = model.get_loss(seq_batch)
                if args.supervised_objective == "sequence":
                    loss = args.sequence_loss_weight * seq_loss
                else:  # mixed: selection loss + sequence loss
                    loss = sel_loss + args.sequence_loss_weight * seq_loss

            loss.backward()                  # 梯度只流过 skill_embed（LM 冻结）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()                 # 每步更新学习率（余弦退火）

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
                sel_loss, result = model.get_loss(batch)
                total_eval_loss = sel_loss
                if args.supervised_objective in ("sequence", "mixed") and sequence_val_dataset is not None:
                    seq_batch = sequence_val_dataset[idx]
                    seq_loss, _ = model.get_loss(seq_batch)
                    if args.supervised_objective == "sequence":
                        total_eval_loss = args.sequence_loss_weight * seq_loss
                    else:
                        total_eval_loss = sel_loss + args.sequence_loss_weight * seq_loss
                val_loss += total_eval_loss.item()
                for k, v in result.items():
                    val_results[k].append(v)

        val_m = compute_metrics(val_results, skill_list)
        print(f"\nEpoch {epoch+1} val — F1={val_m['f1']:.3f}  "
              f"P={val_m['precision']:.3f}  R={val_m['recall']:.3f}  "
              f"loss={val_loss/max(1,len(val_dataset)):.4f}")

        # 保存 checkpoint（只保存 skill_embed 的 state_dict，约 2.4MB）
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
    """
    Phase 2: RL 微调（REINFORCE 策略梯度）。

    与 Phase 1 的区别：
      - Phase 1 用 argmax + CE loss（监督学习）
      - Phase 2 用 sample + policy gradient（强化学习）
    联合奖励：R = alpha * R_selection + beta * R_execution
    """
    print(f"\n=== Phase 2: RL Fine-tuning (alpha={args.alpha}, beta={args.beta}) ===")

    trainer   = REINFORCETrainer(model, alpha=args.alpha, beta=args.beta)
    sel_reward = SelectionReward()

    # LLM judge 优先，embedding proxy 作为 fallback
    # LLM judge 能提供更丰富的信号（"这个 skill 和正确 skill 有多相关"）
    judge = None
    if args.judge_api_base:
        try:
            judge = LLMJudgeReward(args.judge_api_base, args.judge_model)
            print(f"  LLM judge enabled: {args.judge_model}")
        except Exception as e:
            print(f"  LLM judge unavailable: {e}, using proxy reward")

    # embedding proxy 作为 fallback（注意：每个 epoch 重新构建，跟踪最新 embedding）
    exec_reward = EmbeddingProxyReward(model.skill_embed.weight)

    # 使用更小的学习率和 warmup，避免扰动已收敛的 embedding
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr_rl
    )

    save_dir = os.path.join(args.save_dir, "phase2")
    os.makedirs(save_dir, exist_ok=True)

    best_sel_acc = -1.0

    for epoch in range(args.num_epochs_rl):
        model.train()
        # 每个 epoch 重建 proxy reward（跟踪最新 embedding 状态）
        exec_reward = EmbeddingProxyReward(model.skill_embed.weight)
        indices = list(range(len(train_dataset)))
        random.shuffle(indices)

        stats = defaultdict(list)

        for step, idx in enumerate(tqdm(indices, desc=f"RL Epoch {epoch+1}")):
            batch = train_dataset[idx]
            input_ids = batch["input_ids"].to(model.device)
            gt_skill_id = batch["skill_id"]

            # Sample action (skill selection)
            # 1. 从 skill 分布中采样（不是取 argmax
            sampled_skill_id, log_prob, entropy = trainer.sample_skill(
                input_ids, temperature=args.rl_temperature
            )

            # Compute rewards
            r_sel = sel_reward(sampled_skill_id, gt_skill_id)

            # R_execution: LLM judge 优先，proxy 兜底
            if judge is not None and r_sel == 0:
                # 选错时用 LLM judge 评估"选的 skill 和正确 skill 有多相关"
                id_to_key = {v: k for k, v in model.skill_dict.items()}
                pred_key = id_to_key.get(sampled_skill_id, "unknown")
                gt_key   = batch["skill_key"]
                pred_info = skill_info.get(pred_key, {})
                r_exec = judge(
                    task=batch["question"],
                    pred_skill_name=pred_key,
                    pred_skill_desc=pred_info.get("description", ""),
                    gt_skill_name=gt_key,
                )
            else:
                r_exec = exec_reward(sampled_skill_id, gt_skill_id)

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
    parser.add_argument("--allow_skill_context_gradient", action="store_true",
                        help="Allow gradients from post-skill tokens to flow into skill embeddings")

    # Data
    parser.add_argument("--train_file",      default="data/train_questions_dedup.jsonl")
    parser.add_argument("--val_file",        default=None,
                        help="Optional explicit validation file. If omitted, split from train_file.")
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
    parser.add_argument(
        "--supervised_objective",
        default="selection",
        choices=["selection", "sequence", "mixed"],
        help="Selection trains routing; sequence trains post-skill continuation; mixed does both.",
    )
    parser.add_argument("--sequence_loss_weight", type=float, default=1.0)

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

    # 混合优化梯度路径变为：sequence_loss → 后续 token logits → attention → skill embedding position →skill_embed.weight。没有这个 flag，mixed 训练退化为纯 selection。
    if args.supervised_objective in ("sequence", "mixed") and not args.allow_skill_context_gradient:
        print("Enabling allow_skill_context_gradient for sequence-based supervision.")
        args.allow_skill_context_gradient = True

    # Build skill dict from training data
    if args.skill_dict_file and os.path.exists(args.skill_dict_file):
        skill_dict = json.load(open(args.skill_dict_file))
    else:
        print("Building skill dict from training data...")
        skill_names = set()
        for data_file in [args.train_file, args.val_file]:
            if not data_file:
                continue
            with open(data_file) as f:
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
    model = SkillLM(
        args.model,
        skill_dict,
        load_path=args.load_path,
        device=device,
        allow_skill_context_gradient=args.allow_skill_context_gradient,
    )

    # Load datasets
    from model.skill_lm import SkillLM as _  # ensure imports are clean

    class SubsetDataset:
        def __init__(self, dataset, indices):
            self.dataset = dataset
            self.indices = indices
        def __len__(self): return len(self.indices)
        def __getitem__(self, i): return self.dataset[self.indices[i]]

    def has_sequence_supervision(samples: List[Dict]) -> bool:
        return any(
            ("text" in sample) or ("full_text" in sample) or ("action" in sample)
            for sample in samples
        )

    train_source_dataset = GeneratedSkillDataset(
        args.train_file, skill_dict, model.tokenizer,
        model.vocab_size, max_length=args.max_length
    )

    if args.val_file:
        val_source_dataset = GeneratedSkillDataset(
            args.val_file, skill_dict, model.tokenizer,
            model.vocab_size, max_length=args.max_length
        )
        train_dataset = train_source_dataset
        val_dataset = val_source_dataset
        print(f"Train: {len(train_dataset)}  Val: {len(val_dataset)}")

        sequence_train_dataset = None
        sequence_val_dataset = None
        if has_sequence_supervision(train_source_dataset.samples):
            sequence_train_dataset = SequenceSkillDataset(
                train_source_dataset.samples,
                skill_dict,
                model.tokenizer,
                max_length=args.max_length,
            )
        if has_sequence_supervision(val_source_dataset.samples):
            sequence_val_dataset = SequenceSkillDataset(
                val_source_dataset.samples,
                skill_dict,
                model.tokenizer,
                max_length=args.max_length,
            )
    else:
        n_val   = max(1, int(len(train_source_dataset) * args.val_split))
        n_train = len(train_source_dataset) - n_val
        indices = list(range(len(train_source_dataset)))
        random.shuffle(indices)

        train_dataset = SubsetDataset(train_source_dataset, indices[:n_train])
        val_dataset   = SubsetDataset(train_source_dataset, indices[n_train:])
        print(f"Train: {len(train_dataset)}  Val: {len(val_dataset)}")

        sequence_train_dataset = None
        sequence_val_dataset = None
        if has_sequence_supervision(train_source_dataset.samples):
            sequence_dataset = SequenceSkillDataset(
                train_source_dataset.samples,
                skill_dict,
                model.tokenizer,
                max_length=args.max_length,
            )
            sequence_train_dataset = SubsetDataset(sequence_dataset, indices[:n_train])
            sequence_val_dataset = SubsetDataset(sequence_dataset, indices[n_train:])

    if args.supervised_objective in ("sequence", "mixed") and sequence_train_dataset is None:
        raise ValueError(
            f"supervised_objective={args.supervised_objective} requires training samples with "
            "'text', 'full_text', or 'action' fields."
        )

    # Run phases
    if args.phase in ("supervised", "both"):
        best_phase1 = train_supervised(
            args,
            model,
            train_dataset,
            val_dataset,
            skill_list,
            sequence_train_dataset=sequence_train_dataset,
            sequence_val_dataset=sequence_val_dataset,
        )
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
