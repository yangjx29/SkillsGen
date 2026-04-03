"""
SkillLM: Skill-embedding injection for the Skills domain.

Design (differs from ToolkenGPT in one critical way):
  - Each skill k has a learnable embedding e_k ∈ R^hidden_dim.
  - skill_embed: nn.Linear(hidden_dim, num_skills, bias=False)
      weight[k] = embedding for skill k
  - Extended vocabulary: concat([token_logits, skill_logits]) at every step.
  - When a skill token is predicted (id >= vocab_size):
      → its embedding skill_embed.weight[skill_id] is INJECTED into the sequence
      → generation CONTINUES — the skill embedding conditions all subsequent tokens
      → there is NO stop-execute-append (unlike ToolkenGPT)
  - Train-inference consistency: both use `inputs_embeds`, NOT `input_ids`,
    so skill positions always carry skill_embed.weight[k] (not a random token embed).
  - LLM weights are completely frozen; only skill_embed is trained.

Gradient flow during training:
  Primary path:  loss[skill_pos] → skill_logits → skill_embed.weight  (via linear projection)
  The base model forward is wrapped in no_grad for memory efficiency; if you want the
  secondary gradient path (subsequent tokens → skill embedding), remove the no_grad
  context in _forward_embeds and keep only requires_grad=False on model parameters.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict, Optional, Tuple


class SkillLM(nn.Module):
    def __init__(
        self,
        base_model_name: str,
        skill_dict: Dict[str, int],   # {"<web_search>": 0, "<calculator>": 1, ...}
        load_path: Optional[str] = None,
        device: str = "cuda",
        allow_skill_context_gradient: bool = False,
    ):
        super().__init__()
        self.device = device
        self.allow_skill_context_gradient = allow_skill_context_gradient
        self.skill_dict = skill_dict
        self.skill_list = {v: k for k, v in skill_dict.items()}   # id -> name
        self.num_skills = len(skill_dict)

        # Load tokenizer and base model
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)

        self.vocab_size = self.model.config.vocab_size
        hidden_dim = self.model.config.hidden_size

        # skill_embed.weight: shape (num_skills, hidden_dim)
        #   weight[k] is both:
        #     (a) the k-th row of the skill classification head (skill logits)
        #     (b) the embedding injected into the sequence when skill k is selected
        self.skill_embed = nn.Linear(hidden_dim, self.num_skills, bias=False).to(device)
        nn.init.normal_(self.skill_embed.weight, mean=0.0, std=0.02)

        if load_path is not None:
            self._load_skill_embeddings(load_path)

        # Freeze base model completely
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.skill_logits_bias = 0.0

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def set_bias(self, bias: float):
        self.skill_logits_bias = bias

    def _load_skill_embeddings(self, path: str):
        state = torch.load(path, map_location=self.device)
        if isinstance(state, torch.Tensor):
            state = {"weight": state}
        loaded_weight = state["weight"].to(self.skill_embed.weight.device, dtype=self.skill_embed.weight.dtype)
        current_weight = self.skill_embed.weight.data

        rows = min(current_weight.shape[0], loaded_weight.shape[0])
        cols = min(current_weight.shape[1], loaded_weight.shape[1])
        current_weight[:rows, :cols].copy_(loaded_weight[:rows, :cols])

        if current_weight.shape != loaded_weight.shape:
            print(
                "Loaded skill embeddings partially from "
                f"{path} (checkpoint={tuple(loaded_weight.shape)}, current={tuple(current_weight.shape)})"
            )
        else:
            print(f"Loaded skill embeddings from {path}")

    def _get_word_embeds(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Convert token ids to embeddings using the frozen LM embedding table."""
        with torch.no_grad():
            return self.model.get_input_embeddings()(input_ids).float()

    def _build_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        skill_positions: Dict[int, int],
    ) -> torch.Tensor:
        """
        Build an inputs_embeds tensor where skill positions are replaced with
        trainable skill embeddings. Gradient flows through skill_embed.weight
        at those positions.

        Args:
            input_ids:       (1, T) — token ids; values at skill positions are ignored
            skill_positions: {seq_pos: skill_id} — positions to inject skill embeddings

        Returns:
            inputs_embeds: (1, T, hidden_dim) in model dtype
        """
        T = input_ids.shape[1]

        # Base embeddings from frozen embedding table (no grad needed here)
        base_embeds = self._get_word_embeds(input_ids)   # (1, T, D), float32

        if not skill_positions:
            return base_embeds.to(self.model.dtype)

        # Rebuild the embedding sequence, splicing in trainable skill embeddings.
        # Using torch.cat over slices preserves the gradient path through
        # skill_embed.weight[skill_id] for positions after the skill injection.
        slices = []
        prev = 0
        for pos in sorted(skill_positions.keys()):
            # Regular tokens before this skill position
            if pos > prev:
                slices.append(base_embeds[:, prev:pos, :])     # no grad
            # Trainable skill embedding — gradient flows here
            skill_id = skill_positions[pos]
            skill_emb = self.skill_embed.weight[skill_id].float().view(1, 1, -1)  # (1,1,D)
            slices.append(skill_emb)
            prev = pos + 1
        # Remaining regular tokens
        if prev < T:
            slices.append(base_embeds[:, prev:, :])

        embeds = torch.cat(slices, dim=1)   # (1, T, D)
        return embeds.to(self.model.dtype)

    def _forward_embeds(
        self,
        inputs_embeds: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the frozen base model with an embeddings input.

        Returns:
            token_logits  : (bsz, seqlen, vocab_size)  — float32
            hidden_states : (bsz, seqlen, hidden_dim)  — float32

        Note: wrapped in no_grad for memory efficiency. The primary gradient path
        for skill_embed is through skill_logits = skill_embed(hidden_states), which
        does NOT require backprop through the frozen model. If you need the secondary
        gradient path (subsequent token losses → injected skill embedding), remove
        the no_grad context below and rely solely on requires_grad=False for the
        model parameters.
        """
        if self.allow_skill_context_gradient:
            out = self.model(
                inputs_embeds=inputs_embeds,
                output_hidden_states=True,
                return_dict=True,
            )
        else:
            with torch.no_grad():
                out = self.model(
                    inputs_embeds=inputs_embeds,
                    output_hidden_states=True,
                    return_dict=True,
                )
        h = out.hidden_states[-1].float()       # (bsz, T, D)
        token_logits = out.logits.float()       # (bsz, T, V)
        return token_logits, h

    def _forward_base(
        self,
        input_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the frozen LM on token ids without any skill injection."""
        inputs_embeds = self._get_word_embeds(input_ids).to(self.model.dtype)
        return self._forward_embeds(inputs_embeds)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def get_loss(self, batch: Dict, only_skilltoken: bool = False):
        """
        在扩展词表 (V+K) 上计算 cross-entropy loss。

        有两种输入模式：

        模式 A — Selection（batch 含 target_skill_id）:
          input_ids (1, T): prompt 的 token 序列
          target_skill_id: 正确 skill 的 ID（整数）
          → 取最后一个位置的 logits，在 V+K 维空间做 CE loss
          → 类似 297 分类任务，target = vocab_size + skill_id

        模式 B — Sequence（batch 含 labels + skill_positions）:
          input_ids (1, T): 完整文本的 token 序列
          labels (1, T): next-token targets，skill 位置标记为 vocab_size+skill_id
          skill_positions: {位置: skill_id}，用于注入 skill embedding
          → 全序列 next-token prediction，skill 和普通 token 共同计算 loss
        """
        input_ids = batch["input_ids"].to(self.device)              # (1, T)

        # ========== 模式 A: Selection（只预测最后一个位置的 skill） ==========
        if "target_skill_id" in batch:
            target_skill_id = int(batch["target_skill_id"])

            # Step 1: 冻结的 Qwen2.5-3B 做 forward
            token_logits, h = self._forward_base(input_ids)         # (1,T,V), (1,T,D)
            #   token_logits: 原始词表 logits, V=151936
            #   h: 最后一层 hidden states, D=3072

            # Step 2: skill_embed 把 hidden state 投影到 skill 空间
            skill_logits = self.skill_embed(h)                      # (1, T, K=297)

            # Step 3: 拼成扩展词表 [普通token logits | skill logits]
            concat_logits = torch.cat([token_logits, skill_logits], dim=-1)  # (1,T,V+K)

            # Step 4: 只取最后一个位置（"is:" 之后）
            next_step_logits = concat_logits[:, -1, :]              # (1, V+K=152233)

            # Step 5: target = vocab_size + skill_id（在扩展词表中的位置）
            target = torch.tensor(
                [self.vocab_size + target_skill_id],                # 如 151936+180=152116
                device=self.device,
                dtype=torch.long,
            )

            # Step 6: 标准 cross-entropy，让第 152116 维的 logit 最大
            loss = F.cross_entropy(next_step_logits, target)

            # 统计 per-skill 的 TP/pred/true（用于计算 F1）
            pred_id = torch.argmax(next_step_logits, dim=-1).item()
            tp_list, pred_list, true_list = [], [], []
            for skill_id in range(self.num_skills):
                target_token = self.vocab_size + skill_id
                tp_list.append(int(pred_id == target_token and target.item() == target_token))
                pred_list.append(int(pred_id == target_token))
                true_list.append(int(target.item() == target_token))

            return loss, {"tp": tp_list, "pred": pred_list, "true": true_list}

        # ========== 模式 B: Sequence（全序列 next-token prediction） ==========
        labels = batch["labels"].to(self.device)                    # (1, T)
        skill_positions = batch.get("skill_positions", {})          # {pos: skill_id}

        # 构建 inputs_embeds：普通位置用 token embedding，skill 位置替换为 skill_embed.weight[k]
        inputs_embeds = self._build_inputs_embeds(input_ids, skill_positions)

        # 用 inputs_embeds（而非 input_ids）过冻结 LLM，保证训推一致
        token_logits, h = self._forward_embeds(inputs_embeds)       # (1,T,V), (1,T,D)

        # skill_embed 投影到 skill 空间（梯度通过此处流向 skill_embed.weight）
        skill_logits = self.skill_embed(h)                          # (1, T, K)

        # 拼接扩展词表
        concat_logits = torch.cat([token_logits, skill_logits], dim=-1)   # (1, T, V+K)

        # 标准 next-token prediction 的 shift（logits[t] 预测 labels[t+1]）
        shift_logits = concat_logits[:, :-1, :].contiguous()        # (1, T-1, V+K)
        shift_labels = labels[:, 1:].contiguous()                   # (1, T-1)

        if only_skilltoken:
            # only_skilltoken=True: 只在 skill token 位置计算 loss（mask 掉普通 token）
            mask = (shift_labels < self.vocab_size) & (shift_labels != -100)
            shift_labels = shift_labels.clone()
            shift_labels[mask] = -100

        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            ignore_index=-100,
        )

        # Per-skill TP/pred/true counts for logging
        pred = torch.argmax(shift_logits, dim=-1).view(-1).detach().cpu()
        lbl  = shift_labels.view(-1).detach().cpu()
        tp_list, pred_list, true_list = [], [], []
        for skill_id in range(self.num_skills):
            target = self.vocab_size + skill_id
            tp_list.append(((pred == target) & (lbl == target)).sum().item())
            pred_list.append((pred == target).sum().item())
            true_list.append((lbl == target).sum().item())

        return loss, {"tp": tp_list, "pred": pred_list, "true": true_list}

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.95,
        disable_skills: List[str] = [],
        stop_after_first_skill: bool = False,
    ) -> Dict:
        """
        Autoregressive generation with skill embedding injection.

        When a skill token is predicted:
          1. Record the skill name in skill_calls.
          2. Inject skill_embed.weight[skill_id] into the embedding sequence.
          3. CONTINUE generation — the injected embedding conditions all future tokens.

        Unlike ToolkenGPT there is no stop-execute-append. The skill embedding
        acts as a soft conditioning signal that steers subsequent generation.

        Args:
            prompt:                  Input text.
            max_new_tokens:          Maximum number of new steps (tokens + skill injections).
            temperature:             Sampling temperature (0 = greedy).
            top_p:                   Nucleus sampling p (only used when temperature > 0).
            disable_skills:          List of skill names to block.
            stop_after_first_skill:  If True, stop after the first skill prediction
                                     (for classification / evaluation use).

        Returns dict:
            generated_text : decoded text of non-skill tokens (prompt + generated)
            skill_called   : last skill called, or None  (backward-compat key)
            skill_calls    : list of all skill names called, in order
        """
        self.model.eval()
        self.skill_embed.eval()

        model_dtype = next(self.model.parameters()).dtype

        # Encode prompt and build initial embedding sequence
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        # embeds shape: (1, T, D) — will grow at each generation step
        embeds = self._get_word_embeds(input_ids).to(model_dtype)   # (1, T, D)

        skill_calls: List[str] = []
        # Track generated token ids for decoding (skill positions have no text id)
        output_ids: List[int] = input_ids[0].tolist()

        for _ in range(max_new_tokens):
            # Forward through frozen LLM using the current embedding sequence
            out = self.model(
                inputs_embeds=embeds,
                output_hidden_states=True,
                return_dict=True,
            )
            last_h            = out.hidden_states[-1][:, -1, :].float()   # (1, D)
            last_token_logits = out.logits[:, -1, :].float()               # (1, V)

            # Skill logits — add bias for calibration
            last_skill_logits = self.skill_embed(last_h) + self.skill_logits_bias  # (1, K)

            # Disable specific skills by masking their logits
            for sname in disable_skills:
                if sname in self.skill_dict:
                    last_skill_logits[:, self.skill_dict[sname]] = float("-inf")

            # Extended logits over [tokens | skills]
            logits = torch.cat([last_token_logits, last_skill_logits], dim=-1)  # (1, V+K)

            # Sample or greedy
            if temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                next_id = _sample_top_p(probs, top_p).item()
            else:
                next_id = torch.argmax(logits, dim=-1).item()

            if next_id >= self.vocab_size:
                # ── Skill token predicted ────────────────────────────────────
                skill_id   = next_id - self.vocab_size
                skill_name = self.skill_list.get(skill_id, f"<skill_{skill_id}>")
                skill_calls.append(skill_name)

                # Inject the trainable skill embedding into the sequence
                skill_emb = self.skill_embed.weight[skill_id].to(model_dtype)
                next_embed = skill_emb.view(1, 1, -1)               # (1, 1, D)
                embeds = torch.cat([embeds, next_embed], dim=1)

                if stop_after_first_skill:
                    break
                # else: continue generating — the skill embedding now influences
                # all subsequent attention, conditioning future token predictions.

            else:
                # ── Regular token predicted ──────────────────────────────────
                if next_id == self.tokenizer.eos_token_id:
                    break

                output_ids.append(next_id)
                tok_tensor = torch.tensor([[next_id]], device=self.device)
                next_embed = self._get_word_embeds(tok_tensor).to(model_dtype)  # (1, 1, D)
                embeds = torch.cat([embeds, next_embed], dim=1)

        generated_text = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        return {
            "prompt":         prompt,
            "generated_text": generated_text,
            "skill_called":   skill_calls[-1] if skill_calls else None,
            "skill_calls":    skill_calls,
        }


# ---------------------------------------------------------------------------
# Nucleus sampling
# ---------------------------------------------------------------------------

def _sample_top_p(probs: torch.Tensor, p: float) -> torch.Tensor:
    """Top-p (nucleus) sampling. probs: (1, vocab)."""
    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    mask = (cumsum - sorted_probs) > p
    sorted_probs[mask] = 0.0
    sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    next_token = torch.multinomial(sorted_probs, num_samples=1)
    return torch.gather(sorted_idx, -1, next_token)
