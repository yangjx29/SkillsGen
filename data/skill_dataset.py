"""
SkillDataset: loads JSONL training data and builds (input_ids, labels) pairs.

Data format (one JSON per line):
{
  "text": "Task: Search for AI news\nAction: <web_search>(AI news)",
  "skill_name": "web_search",
  "start_token_idx": 12,   // token index where the skill token starts
  "end_token_idx":   16    // token index just after the skill name ends (exclusive)
                           // positions [start+1, end) are masked with -100
}

The label at start_token_idx is set to vocab_size + skill_id.
Positions inside the skill span (start+1 .. end-1) are set to -100 (ignored).
All other positions keep their normal token id as label.

Use prepare_token_indices() (below) to auto-compute start/end indices
given raw text with skill markers like <web_search>.
"""

import json
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer
from typing import Dict, List, Optional


class SkillDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizer,
        skill_dict: Dict[str, int],   # {"<web_search>": 0, ...}
        max_length: int = 256,
        only_skilltoken: bool = False,
    ):
        self.tokenizer = tokenizer
        self.skill_dict = skill_dict
        self.vocab_size = tokenizer.vocab_size
        self.max_length = max_length
        self.only_skilltoken = only_skilltoken

        with open(data_path) as f:
            self.samples = [json.loads(l) for l in f if l.strip()]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        # 1. 获取当前数据样本
        skill_name = sample["skill_name"]        # e.g. "web_search"
        # 魔改labels
        if "text" in sample:
            text = sample["text"]
            start = sample["start_token_idx"]
            end = sample["end_token_idx"]
        else:
            text = sample.get("full_text")
            if text is None:
                question = sample.get("question", "")
                action = sample.get("action", "")
                text = f"Task: {question}\nAction: {action}".strip()

            skill_key = f"<{skill_name}>" if not skill_name.startswith("<") else skill_name
            skill_marker = sample.get("skill_marker", skill_key)
            # 确定 start_token_idx 和 end_token_idx 的定位逻辑)
            spans = prepare_token_indices(text, [skill_marker], self.tokenizer)
            if not spans:
                raise ValueError(f"Could not locate skill marker {skill_marker} in sample: {text[:120]}")
            start = spans[0]["start_token_idx"]
            end = spans[0]["end_token_idx"]

        # Normalize skill name: strip angle brackets if present
        skill_key = f"<{skill_name}>" if not skill_name.startswith("<") else skill_name
        skill_id  = self.skill_dict[skill_key]
        # 2. 分词：把文本变成一维的 token ID 张量
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        input_ids = enc["input_ids"].squeeze(0)   # (T,)
        # 3. 标签克隆：原语言模型的标准做法，用 input_ids 作为预测的 ground truth
        labels    = input_ids.clone()
    # ============ 下面是特殊的格式构造逻辑 ============
        # Mark skill position
        # 4. 强制替换目标 ID
        # 找到标志着技能开始的那个 token 下标 (start)
        if start < len(labels):
            # 不让它预测普通的单词，而是强行把它要预测的 Label 
            # 改成“词表大小 + 这个技能特有的映射 ID”
            labels[start] = self.vocab_size + skill_id
        # Mask the rest of the skill span
        
        # 5. 屏蔽占位的无用 Token
        # 比如 "<web_search>" 拆成了 3 个 token (start, start+1, start+2)
        # start 已经变成了特殊的模型扩展 ID，剩下的几个 token 就没用了
        for i in range(start + 1, min(end, len(labels))):
            # -100 在 PyTorch CrossEntropyLoss 里代表 ignore_index（不计算梯度）
            labels[i] = -100

        if self.only_skilltoken:
            # Mask all non-skill positions
            mask = labels < self.vocab_size
            labels[mask] = -100

        return {
            "input_ids": input_ids.unsqueeze(0),   # (1, T)
            "labels":    labels.unsqueeze(0),       # (1, T)
            "skill_positions": {start: skill_id},
        }


# ------------------------------------------------------------------
# Utility: auto-compute token indices given raw text with <skill> markers
# ------------------------------------------------------------------

def prepare_token_indices(
    text: str,
    skill_markers: List[str],         # e.g. ["<web_search>", "<calculator>"]
    tokenizer: PreTrainedTokenizer,
) -> List[Dict]:
    """
    Given text containing skill markers like <web_search>,
    return a list of {skill_name, start_token_idx, end_token_idx}.

    Strategy: use tokenizer char offset mapping to locate each marker.
    """
    results = []
    for marker in skill_markers:
        char_start = text.find(marker)
        if char_start == -1:
            continue
        char_end = char_start + len(marker)

        enc = tokenizer(text, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]

        tok_start, tok_end = None, None
        for i, (cs, ce) in enumerate(offsets):
            if tok_start is None and cs <= char_start < ce:
                tok_start = i
            if tok_start is not None and ce >= char_end:
                tok_end = i + 1
                break

        if tok_start is not None and tok_end is not None:
            skill_name = marker.strip("<>")
            results.append({
                "skill_name":      skill_name,
                "start_token_idx": tok_start,
                "end_token_idx":   tok_end,
            })
    return results
