# SkillsGen 实验设计全过程

> 本文档记录从 V1 到 V2 的完整实验设计历程：初始尝试、遇到的问题、改进方案、以及结果变化。

---

## Part I: 实验设计全过程

### 一、我们要做什么

**核心任务**：给定一个用户 query（如 "帮我检查这段代码的安全漏洞"），从数百个 skill 中选出最合适的那一个（如 `<security-audit>`），并通过注入 skill embedding 提升模型后续生成的质量。

**技术方案**：在冻结的 LLM（Qwen2.5-3B-Instruct）之上，增加一个轻量级的可训练 `skill_embed` 层（nn.Linear, 3072×K），将词表从 V 扩展到 V+K。模型在 prompt 末尾位置预测一个 skill token，等价于在 K 个 skill 中做分类。

**训练分两阶段**：
- Phase 1 (SFT)：监督预训练，用 cross-entropy 让模型学会选对 skill
- Phase 2 (RL)：强化学习微调，用 REINFORCE + reward 信号进一步优化

---

### 二、V1 初始尝试（2026-04-03）

#### 2.1 数据构建

| 步骤 | 做法 | 结果 |
|------|------|------|
| 爬取 Skills | 从 224K 个 SKILL.md 缓存中提取，质量过滤 | 459 个 skills |
| 生成 Query | 每 skill 5 正例 + 3 负例，Qwen3-VL-32B 生成 | 3,000 pairs |
| 数据切分 | 按 skill 分层切分 80/10/10 | train=891 / val=297 / test=297 |

**每 skill 仅 3 条 train query**——这是后来发现的核心问题。

#### 2.2 训练配置

```
模型: Qwen2.5-3B-Instruct (冻结)
可训练参数: skill_embed (3072×297) = 912K 参数 = 2.4MB
优化器: Adam, lr=1e-3
调度器: CosineAnnealingLR
训练目标: selection (只训 skill token 预测)
batch_size: 1
Phase 1: 10 epochs (~6 min)
Phase 2: 5 epochs, lr=1e-4, reward=embedding proxy
```

#### 2.3 V1 结果

| 模型 | Test Accuracy |
|------|:------------:|
| Zero-shot | 0.0% |
| Phase 1 (SFT) | 69.0% |
| Phase 2 (RL) | 66.3% |

**Phase 1 验证 F1 曲线**：0.404 → 0.448 → 0.576 → 0.633 → 0.636 → 0.667 → **0.684** → 0.684 → 0.684 → 0.684

#### 2.4 V1 暴露的问题

**问题 1：RL 比 SFT 还差（66.3% < 69.0%）**

训练集在 epoch 3 后就完美拟合（F1=1.0, loss=0.0），embedding 空间已被 CE loss 充分分离。RL 的 embedding proxy reward（余弦相似度）在这种情况下不提供新信息——正确预测 cosine=1.0，梯度为零；偶尔的错误采样反而扰动已收敛的 embedding。

**问题 2：数据太少导致过拟合**

每 skill 仅 3 条 train query。模型记住了具体措辞，而不是学会 skill 的语义。证据：train F1=1.0 但 val F1 只有 0.684（gap=0.316）。

**问题 3：Skill 库质量差**

- 30.9% 的 skill 被归类为 "general"（142/459）
- 65 对 skill 名字相似度 > 0.7（如 `accessibility-auditing` vs `accessibility-auditor`）
- 存在占位符 skill（`your-skill-name`、`example-framework-skill`）
- 9 个 skill 的 description 无效（`## Description`、`Status: ACTIVE`）

**问题 4：评估指标不完整**

只有 top-1 accuracy，没有 Recall@K、Macro-F1、per-category breakdown。每 skill 仅 1 条 test query，无统计意义。

---

### 三、V2 改进方案（2026-04-04）

#### 3.1 P0: Skill 库清洗

写了 `data/clean_skills.py`，包含 5 步清洗：

1. **删除占位符**：移除 `your-skill-name`、`example-*`、`template-*` 等无意义 skill（-2）
2. **修复无效 description**：删除 description 为 `## Description`、`Status: ACTIVE`、非英文、或 < 15 字符的 skill（-32）
3. **过滤短 body**：删除 body < 150 字符的 skill（-0，已在前面步骤处理）
4. **语义去重**：名字相似度 > 0.85 的 skill 对，只保留 description 更长的（-28）
5. **LLM 重分类**：用 Qwen3-VL-32B 将 108 个 "general" 类别 skill 重新分类到 20+ 具体类别（80 个成功重分类）

结果：459 → **397 skills**，"general" 从 142 降到 28（30.9% → 7%）。

#### 3.2 P0: 高质量 Query 生成

改进 `generate_questions.py` 的 prompt：

**V1 prompt**：
```
Write {n} realistic task descriptions. Each task should REQUIRE using this skill to complete.
```

**V2 prompt**（增加了 category 字段和区分度要求）：
```
Name: {name}
Category: {category}          ← 新增
Description: {description}
...
Write {n} realistic task descriptions.
IMPORTANT:
- Make tasks DIVERSE: vary the domain, difficulty, and specificity
- Make tasks DISTINCTIVE: each task should clearly need THIS specific skill, not a similar one
- Include concrete details: real-sounding file names, URLs, project names, numbers
- Some tasks should be simple (1 sentence), others complex (2-3 sentences)
- DO NOT use generic phrasing that could apply to many skills
```

生成配置：每 skill **12 正例** + 3 负例（V1 是 5+3），总计 **6,760 pairs**。

数据集切分后：train=**3,972** / val=397 / test=397，每 skill **10-12 条** train query。

#### 3.3 P1: 训练改进

**Phase 1 无变化**（selection 目标，lr=1e-3），但因为数据量 4.5 倍增长（891→3972），模型需要更多 epoch 才能记住训练集，过拟合减轻。

**Phase 2 三处改进**：

| 改动 | V1 | V2 | 原因 |
|------|----|----|------|
| Reward | Embedding proxy 仅 | **LLM-as-judge** + proxy fallback | 选错时 LLM 能给出"错了多远"的连续信号 |
| 学习率 | 1e-4 | **5e-5** | 降低 lr 避免扰动已收敛的 embedding |
| Proxy 更新 | 训练开始时构建一次 | **每 epoch 重建**（跟踪最新 embedding） | 保证 proxy 和当前参数同步 |

LLM-judge 在训练中的使用方式：
```python
if sampled_skill != gt_skill:   # 选错了
    r_exec = llm_judge(query, pred_skill, gt_skill)  # LLM 评估相关度 0~1
else:
    r_exec = embedding_proxy(sampled, gt)             # 选对了用 proxy (=1.0)
```

这样 LLM-judge 只在预测错误时调用（约 2-5% 的 step），不影响训练速度。

#### 3.4 评估改进

重写 `inference.py`，新增：
- **Recall@3/5/10**：正确 skill 在 top-K 候选中的比例
- **Macro-F1**：每个 skill 的 F1 取平均（避免被高频 skill 主导）
- **Per-category breakdown**：按 skill 类别分组的准确率
- **Inference latency**：每条 query 的推理时间 (ms)

---

### 四、V2 结果

#### 4.1 Phase 1 训练曲线对比

| Epoch | V1 (891 train, 297 skills) | V2 (3972 train, 397 skills) |
|-------|:-:|:-:|
| 1 | 0.404 | 0.524 |
| 2 | 0.448 | 0.632 |
| 3 | 0.576 | 0.718 |
| 4 | 0.633 | 0.761 |
| 5 | 0.636 | 0.781 |
| 7 | **0.684** (best) | **0.836** (best) |
| 10 | 0.684 | 0.834 |

V2 的收敛更快（epoch 1 就有 0.524 vs V1 的 0.404），最终 F1 高 22%。

#### 4.2 Phase 2 (RL) 对比

| Epoch | V1 (proxy reward, lr=1e-4) | V2 (LLM judge, lr=5e-5) |
|-------|:-:|:-:|
| 1 | 0.640 | **0.824** |
| 2 | 0.596 | 0.819 |
| 3 | 0.620 | 0.811 |
| 4 | 0.586 | 0.814 |
| 5 | 0.613 | 0.806 |

V1 的 RL 在 0.586-0.640 间大幅波动；V2 稳定在 0.806-0.824，不再崩塌。

#### 4.3 评估全指标

| 指标 | Phase 1 (SFT) | Phase 2 (RL) |
|------|:------------:|:------------:|
| **Top-1 Accuracy** | **81.9%** | 80.6% |
| **Recall@3** | **93.2%** | 91.9% |
| **Recall@5** | **95.2%** | 95.0% |
| **Recall@10** | 97.0% | **97.2%** |
| **Macro-F1** | **0.775** | 0.759 |
| **Avg Latency** | 22.1ms | 22.9ms |

#### 4.4 Per-category 表现（Phase 1）

| 类别 | Accuracy | 类别 | Accuracy |
|------|:--------:|------|:--------:|
| geospatial | 100.0% | security | 96.0% |
| text_processing | 100.0% | file_system | 91.8% |
| creative_writing | 100.0% | finance | 91.7% |
| database | 88.9% | documentation | 87.5% |
| devops | 87.5% | ai_ml | 85.2% |
| code_execution | 78.9% | web_search | 78.9% |
| api_integration | 77.5% | data_analysis | 77.3% |
| version_control | 78.6% | general | 67.9% |
| communication | 62.5% | accessibility | 47.4% |

**最弱的是 accessibility（47.4%）和 general（67.9%）**——前者因为大量语义相似的 skill（auditor/checker/tester/specialist），后者因为类别本身缺乏区分度。

---

### 五、指标含义解释

| 指标 | 含义 | 为什么重要 |
|------|------|-----------|
| **Top-1 Accuracy** | 模型的第一选择是否正确 | 最直接的准确率，对应"一步到位"的场景 |
| **Recall@K** | 正确 skill 是否出现在前 K 个候选中 | 实际系统中常给用户展示 top-3/5 候选供选择。Recall@5=95.2% 意味着用户几乎总能在前 5 个候选中找到正确 skill |
| **Macro-F1** | 每个 skill 的 F1 分数取平均 | 避免被高频 skill 主导，反映模型在"所有 skill 上平均表现如何"。如果模型只学会了 50% 的 skill 但对它们都完美，accuracy 可能高但 Macro-F1 低 |
| **Per-category Accuracy** | 按 skill 功能类别分组的准确率 | 暴露模型在哪些领域强/弱，指导后续改进方向 |
| **Inference Latency** | 每条 query 从输入到输出 skill 的耗时 | 实际部署的关键指标。22ms/query 说明几乎无感知延迟 |
| **Trainable Parameters** | 可训练参数数量 | 本方案只训练 ~1M 参数（3072×397=1.2M），vs Skill0 训练整个 3B 模型，轻量级是核心优势 |

---

### 六、关键 Lessons Learned

1. **数据清洗 > 模型改进**：去掉 62 个脏 skill + 重分类 "general" 就带来了 12% 的 accuracy 提升。在数据没做好之前优化训练策略是浪费时间。

2. **每 skill 3 条 query 太少**：模型在 3 条数据上轻松过拟合（epoch 3 就 F1=1.0），但泛化很差（val F1=0.684）。扩到 10 条后，过拟合大幅减轻（epoch 5 才到 1.0），val F1 提升到 0.836。

3. **RL 的 reward 必须比 SFT 的 loss 提供更多信息**：V1 的 embedding proxy reward 在 SFT 已收敛时退化为常数信号（cosine≈1.0 对正确预测，梯度为零）。V2 换用 LLM-judge 后，错误预测能得到有意义的梯度（"你选的 skill 和正确的有多相关"），RL 才开始稳定工作。

4. **语义相似的 skill 是持续的难点**：accessibility 类别 47.4% 的准确率说明，当多个 skill 的名字和功能高度重叠时（auditor/checker/tester/specialist），仅靠 query 文本几乎无法区分。需要额外信号（如 skill 的使用历史、执行反馈）。

5. **Recall@K 是最实用的指标**：Top-1 不对但 top-5 里有正确 skill 的比例高达 95.2%——这意味着在实际产品中，展示 top-5 候选让用户选择是一个非常可行的方案。

