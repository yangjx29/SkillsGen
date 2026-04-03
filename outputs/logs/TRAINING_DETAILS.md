# SkillsGen 训练细节讲解

> 本文档详细解释数据如何流入模型、模型如何训练、以及训练日志的含义。

---

## 一、日志文件索引

| 文件 | 内容 | 大小 |
|------|------|------|
| `phase1_train.log` | Phase 1 监督预训练完整日志 | 217KB |
| `phase2_train.log` | Phase 2 RL 微调完整日志 | 170KB |
| `eval_zeroshot.log` | Zero-shot 评估日志（0/297） | 31KB |
| `eval_phase1.log` | Phase 1 评估日志（205/297） | 19KB |
| `eval_phase2.log` | Phase 2 评估日志（197/297） | 19KB |
| `data_generate_questions.log` | 数据生成过程摘要 | 1KB |

---

## 二、训练数据是什么样的

### 2.1 训练样本格式

`data/processed/train.jsonl` 中每行是一个 JSON 对象：

```json
{
  "query": "I just got an AI-generated draft about climate change impacts on coastal cities. I want you to break it down into individual claims and check each one for accuracy...",
  "skill_name": "agent-ops-article-verification",
  "skill_key": "<agent-ops-article-verification>",
  "skill_index": 180,
  "category": "web_search",
  "description": "Systematically deconstruct written content into verifiable claims...",
  "is_negative": false,
  ...
}
```

训练只用到两个字段：
- `query`：用户的任务描述（自然语言）
- `skill_key`：正确答案，对应哪个 skill

### 2.2 Skill 字典

`data/processed/skill_dict.json` 把 skill 名映射到整数 ID：

```json
{
  "<0-slip-box>": 0,
  "<00-build-agentic-skill>": 1,
  "<00-build-alignment-skill>": 2,
  ...
  "<xlsx>": 296
}
```

共 297 个 skill，ID 范围 0~296。

### 2.3 数据规模

| 集合 | 样本数 | 说明 |
|------|--------|------|
| train | 891 | 正例（每 skill 约 3 个 query） |
| val | 297 | 每 skill 1 个 query |
| test | 297 | 每 skill 1 个 query |

---

## 三、Dataset 如何把样本变成模型输入

`GeneratedSkillDataset.__getitem__()` 的完整流程（`train_rl.py:108-135`）：

### Step 1: 拼接 prompt 模板

```python
prompt = "Task: {query}\nThe appropriate skill to use is:"
```

具体例子：
```
Task: I just got an AI-generated draft about climate change impacts on coastal cities. I want you to break it down into individual claims and check each one for accuracy using reliable sources, especially the statistics and percentages mentioned.
The appropriate skill to use is:
```

### Step 2: Tokenize

```python
enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
input_ids = enc["input_ids"].squeeze(0)   # shape: (T,)
```

prompt 被 tokenizer 编码成 token ID 序列，例如 `[2182, 25, 358, 1101, ...]`，长度 T 大约 40~200。

### Step 3: 返回 batch dict

```python
return {
    "input_ids":       input_ids.unsqueeze(0),  # (1, T) — prompt 的 token 序列
    "target_skill_id": 180,                      # 整数 — 正确 skill 的 ID
    "skill_key":       "<agent-ops-article-verification>",
    "question":        "I just got an AI-generated draft...",
    ...
}
```

**注意**：在 `selection` 模式下，没有 `labels` 数组，没有 `skill_positions`。整个任务就是：给定 prompt，预测最后一个位置应该输出哪个 skill。

---

## 四、模型的 Forward Pass

### 4.1 模型结构

```
SkillLM
├── model: Qwen2.5-3B-Instruct (完全冻结, ~6GB)
├── tokenizer: Qwen2.5 tokenizer (vocab_size = 151936)
└── skill_embed: nn.Linear(3072, 297, bias=False)  ← 唯一被训练的部分
    └── weight: (297, 3072) — 每行是一个 skill 的 embedding
```

### 4.2 Selection 模式的 forward（`skill_lm.py:218-240`）

当 batch 包含 `target_skill_id` 时，走这条路径：

```python
# 1. 冻结的 Qwen2.5-3B 做 forward
token_logits, h = self._forward_base(input_ids)
#   token_logits: (1, T, 151936) — 原始词表的 logits
#   h:            (1, T, 3072)   — 最后一层 hidden states

# 2. skill_embed 把 hidden state 投影到 skill 空间
skill_logits = self.skill_embed(h)
#   skill_logits: (1, T, 297)
#   实际就是 h @ skill_embed.weight.T

# 3. 拼接成扩展词表
concat_logits = torch.cat([token_logits, skill_logits], dim=-1)
#   concat_logits: (1, T, 152233)
#   前 151936 维 = 普通 token logits
#   后 297 维 = skill logits

# 4. 只取最后一个 token 位置的 logits
next_step_logits = concat_logits[:, -1, :]    # (1, 152233)

# 5. 构造 target
target = tensor([151936 + 180])   # = 152116
#   target 是 vocab_size + skill_id
#   意思是：在 152233 维的空间里，第 152116 位应该得分最高

# 6. 标准 cross-entropy loss
loss = F.cross_entropy(next_step_logits, target)
```

**直觉理解**：模型在 "The appropriate skill to use is:" 之后的位置，需要从 152233 个候选（151936 个普通词 + 297 个 skill）中选出正确的那个 skill。

### 4.3 梯度流向

```
loss
  ↓ backward
F.cross_entropy(next_step_logits, target)
  ↓
next_step_logits[:, 151936:152233]  (skill logits 部分)
  ↓
skill_embed(h)  =  h @ skill_embed.weight.T
  ↓
skill_embed.weight  ← 梯度更新这里！

h (hidden states from Qwen2.5-3B)  ← 冻结，不更新
```

**只有 `skill_embed.weight` 被更新**。Qwen2.5-3B 的所有参数完全冻结。
- 可训练参数量：3072 × 297 = **912,384** 个 float32 = **3.5MB**
- checkpoint 保存的只有这个 linear 层的 state_dict，约 2.4MB

---

## 五、训练循环

### 5.1 Phase 1 — 监督预训练

```python
optimizer = Adam(skill_embed.parameters(), lr=1e-3)
scheduler = CosineAnnealingLR(optimizer, T_max=10*891)

for epoch in range(10):
    shuffle(indices)                        # 随机打乱 891 个样本
    for idx in indices:                     # batch_size = 1
        batch = dataset[idx]               # 取一个样本
        loss, metrics = model.get_loss(batch)  # forward + CE loss
        loss.backward()                    # 只更新 skill_embed
        clip_grad_norm_(1.0)               # 梯度裁剪
        optimizer.step()
        scheduler.step()                   # 每 step 更新学习率

    # 每个 epoch 结束后在 val 上评估
    val_f1 = evaluate(val_dataset)
    save_checkpoint(skill_embed.state_dict())
```

**关键参数**：
- batch_size = 1（逐样本处理）
- lr = 1e-3（较大，因为只训练一个小 linear 层）
- 每 epoch = 891 步，总共 = 8910 步
- 每 epoch 耗时 ~36s（~25 it/s）

### 5.2 Phase 1 训练日志解读

```
=== Phase 1: Supervised Pre-training ===
Train: 891  Val: 297

# ---- Epoch 1: 从随机开始 ----
[step  50] loss=21.4344  F1=0.000   ← 初始 loss 很高，完全不会选
[step 100] loss=21.7380  F1=0.062   ← 开始有极少数猜对
[step 700] loss=18.7986  F1=0.200   ← loss 缓慢下降
[step 850] loss=15.3025  F1=0.280   ← epoch 1 结束
Epoch 1 val — F1=0.404  loss=11.9395

# ---- Epoch 2: loss 骤降，学到了核心模式 ----
[step  50] loss=6.0339   F1=0.600   ← loss 从 15 跌到 6！
[step 250] loss=3.4535   F1=0.720
Epoch 2 val — F1=0.448  loss=10.4696

# ---- Epoch 3-4: 快速收敛 ----
[step 100] loss=2.3446   F1=0.780
[step 250] loss=1.8744   F1=0.840
Epoch 3 val — F1=0.576  loss=9.0353
Epoch 4 val — F1=0.633  loss=7.0827

# ---- Epoch 5+: 训练集饱和，验证集趋于稳定 ----
[step  50] loss=0.0001   F1=1.000   ← 训练集 F1=1.0，loss≈0
Epoch 7 val — F1=0.684  loss=5.3519  ← best
Epoch 10 val — F1=0.684  loss=5.2773 ← 不再提升
```

**观察**：
1. Epoch 1 是 "暖身期"，loss 从 ~21 降到 ~15，F1 从 0 涨到 0.28
2. Epoch 2 出现突破——loss 骤降到 ~6，说明 skill embedding 空间开始分离
3. Epoch 5 之后训练集完美拟合（loss=0），但验证集 F1 停在 0.684
4. 训练集与验证集的 gap（1.0 vs 0.684）说明存在过拟合——30% 的验证集样本始终预测错误

### 5.3 Phase 2 — RL 微调（REINFORCE）

```python
trainer = REINFORCETrainer(model, alpha=0.3, beta=0.7)
sel_reward = SelectionReward()           # 选对=1，选错=0
exec_reward = EmbeddingProxyReward()     # 余弦相似度

for epoch in range(5):
    for idx in indices:
        batch = dataset[idx]

        # 1. 从 skill 分布中采样（不是 argmax）
        logits = model.get_skill_logits(batch)
        probs = softmax(logits)
        sampled_skill = torch.multinomial(probs, 1)  # 按概率采样

        # 2. 计算 reward
        R_sel = 1.0 if sampled_skill == gt_skill else 0.0
        R_exec = cosine_sim(embed[sampled], embed[gt])
        R = 0.3 * R_sel + 0.7 * R_exec

        # 3. REINFORCE policy gradient
        log_p = log_softmax(logits)[sampled_skill]
        advantage = R - running_baseline
        loss = -log_p * advantage

        # 4. 更新 baseline（指数移动平均）
        running_baseline = 0.99 * baseline + 0.01 * R

        loss.backward()
        optimizer.step()
```

### 5.4 Phase 2 训练日志解读

```
=== Phase 2: RL Fine-tuning (alpha=0.3, beta=0.7) ===

# ---- RL Epoch 1 ----
[step  50] reward=1.000  R_sel=1.000  R_exec=1.000  loss=0.0000  baseline=0.395
    ← baseline 从 0 开始，reward 几乎都是 1.0
[step 200] reward=1.000  ...  baseline=0.866
    ← baseline 快速上升
[step 450] reward=0.980  ...  baseline=0.979
    ← 偶尔采样到错误 skill (2%)
[step 800] reward=1.000  ...  baseline=0.998
    ← baseline 接近 1.0

RL Epoch 1 — Selection Accuracy: 0.640  ← best

# ---- RL Epoch 2-5: 波动，未能稳定提升 ----
RL Epoch 2 — Selection Accuracy: 0.596
RL Epoch 3 — Selection Accuracy: 0.620
RL Epoch 4 — Selection Accuracy: 0.586
RL Epoch 5 — Selection Accuracy: 0.613
```

**为什么 RL 不如监督？**

1. **baseline 接近 1.0 后梯度极弱**：当 baseline=0.998、reward=1.0 时，advantage = 0.002，梯度信号微乎其微。RL 几乎没在学新东西。

2. **偶尔的错误采样造成大扰动**：当 reward=0（选错），advantage = 0 - 0.998 = -0.998，梯度突然变大。这种稀少但剧烈的更新会扰动已经收敛的 embedding。

3. **Embedding proxy reward 缺乏新信息**：余弦相似度只衡量 embedding 距离。Phase 1 已经把正确 skill 的 embedding 对齐了，这个 reward 无法告诉模型"你做得还不够好"在哪里。

---

## 六、推理过程

`inference.py` 的评估流程：

```python
for sample in test_set:
    # 1. 构造 prompt（与训练一致）
    prompt = f"Task: {query}\nThe appropriate skill to use is:"

    # 2. model.generate(prompt, stop_after_first_skill=True)
    #    内部流程：
    #    a. tokenize prompt → input_ids
    #    b. forward 得到 extended logits (V+K)
    #    c. argmax → 如果 id >= vocab_size，说明选了一个 skill
    #    d. 返回 skill_name

    # 3. 比较预测 vs GT
    correct = (predicted_skill == gt_skill)
```

推理速度：Phase 1/2 约 30 it/s（因为只需要 1 个 forward pass），zero-shot 约 0.5 it/s（因为 generate 需要多步自回归到产出 skill token 或超时）。

---

## 七、总结：一张图理解整个流程

```
训练数据:
  "I want you to check each claim..." → skill_id=180

                    ↓ tokenize

input_ids: [2182, 25, 358, 1101, ..., 25]    (T tokens)

                    ↓ Qwen2.5-3B (frozen)

hidden_states: (1, T, 3072)

                    ↓ skill_embed (trainable)

skill_logits: (1, T, 297)
token_logits: (1, T, 151936)      ← 来自冻结 LM head

                    ↓ concat

extended_logits: (1, T, 152233)   ← 取 [:, -1, :]

                    ↓ cross_entropy(target=151936+180)

loss → backward → 更新 skill_embed.weight (297×3072)
```
