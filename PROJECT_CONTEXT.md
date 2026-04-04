# SkillsGen — 项目上下文

> 此文件供 Claude 在新会话中快速恢复项目背景，请每次重要修改后更新。

---

## 一、项目目标

构建一个**可学习的 Skill 路由系统**：给定用户的任务描述，让 LLM 能自动选择最合适的 Skill，并将该 Skill 的语义嵌入注入到生成序列中，影响后续输出。

**核心动机**：现有 Agent 通过自然语言检索/调用 Skill，缺乏端到端可训练的路由能力。本项目用参数化的 skill embedding 代替纯文本匹配，提升路由准确率。

**参考论文**：
- [SkillRouter (arXiv 2603.22455)](https://arxiv.org/abs/2603.22455) — 阿里巴巴，2026年3月，从 ~78K Skill 库路由 Agent 任务
- [ToolkenGPT (arXiv 2305.11554)](https://arxiv.org/abs/2305.11554) — Special token + 可训练 embedding 接入 LM head（本项目架构参考，但有关键差异）

---

## 二、与 ToolkenGPT 的关键架构差异

| 维度 | ToolkenGPT | SkillsGen（本项目） |
|------|-----------|-------------------|
| Skill token 预测后行为 | **stop**，调用外部工具，append 结果 | **注入 embedding**，继续生成，不触发外部调用 |
| Skill 的作用方式 | 外部执行结果文本拼接 | skill embedding 通过 attention 软性影响后续 token |
| 训练/推理一致性 | 推理靠 input_ids，训练靠 token CE | 两者都用 `inputs_embeds`，skill 位置始终注入 `skill_embed.weight[k]` |

**一句话**：SkillsGen 的 skill token 是一个**软条件信号**，不是"停下去执行"。

---

## 三、核心模型设计（`model/skill_lm.py`）

### 结构
```
SkillLM
├── model: AutoModelForCausalLM (完全冻结，只做 forward)
├── tokenizer
└── skill_embed: nn.Linear(hidden_dim, num_skills, bias=False)
    └── weight[k] = skill k 的可训练 embedding (同时是分类头的第k行)
```

### 扩展词表
每个 step 的 logits = `concat([token_logits (V), skill_logits (K)])`，即词表大小扩展为 V+K。

### 关键方法

**`_build_inputs_embeds(input_ids, skill_positions)`**
在 skill 位置用 `skill_embed.weight[skill_id]` 替换普通 token embedding，保证梯度通路在训练时正确流过 skill_embed。

**`get_loss(batch)`**
- 用 `inputs_embeds` 而非 `input_ids` 做 forward（训练/推理一致）
- labels 中 skill 位置的 target = `vocab_size + skill_id`
- 对 extended logits (V+K) 做 cross-entropy

**`generate(prompt)`**
逐步自回归：
1. 预测到普通 token → 拼入 word embedding，继续
2. 预测到 skill token (`next_id >= vocab_size`) → 记录 skill_name，注入 `skill_embed.weight[skill_id]`，**继续生成**（不中断）
3. 支持 `stop_after_first_skill=True` 用于分类评估

### 梯度流
- 主路径：`loss[skill_pos] → skill_logits → skill_embed.weight`（Linear 投影）
- 冻结 LM 的 forward 包裹在 `no_grad`，节省显存
- 如需次级梯度路径（后续 token loss → skill embedding），去掉 `_forward_embeds` 中的 `no_grad`

---

## 四、数据 Pipeline

### 4.1 数据链路总览

```
Step 1: crawl_github_skills.py
  GitHub repo cache (224K SKILL.md) → data/raw_skills.jsonl (459 skills)

Step 2: generate_questions.py
  raw_skills.jsonl + Qwen3-VL-32B vLLM → data/train_questions_dedup.jsonl (3,000 pairs)

Step 3: build_datasets.py
  train_questions_dedup.jsonl → data/processed/{train,val,test}.jsonl + skill_dict.json
```

### 4.2 第一步：爬取 Skill 库（`data/crawl_github_skills.py`）

来源：
1. Claude Skill Registry (`majiayu000/claude-skill-registry`)，包含 224K+ SKILL.md 文件
2. SkillsBench 仓库内 `SKILL.md`
3. GitHub code search（`SKILL.md` / skill README）

**关键设计**：
- 支持 YAML frontmatter 解析（`---` 分隔的 name/description/category 字段）
- 多级质量过滤（`min_body_chars=120`, `min_desc_chars=12`，去除 HTML/空白/无名 skill）
- 基于关键词的自动类别推断（50+ 类别规则）

输出文件：`data/raw_skills.jsonl`

每条 Skill 的格式：
```json
{
  "id": "registry:majiayu000/claude-skill-registry:skill-creator",
  "name": "skill-creator",
  "description": "Guide for creating effective skills...",
  "body": "# Skill Creator\n\nThis skill provides guidance...",
  "category": "general",
  "source": "skillregistry",
  "url": "https://github.com/majiayu000/claude-skill-registry/blob/main/skills/..."
}
```

### 4.3 第二步：反向生成 query-skill 对（`data/generate_questions.py`）

使用 OpenAI-compatible vLLM 服务（Qwen3-VL-32B-Instruct），对每个 Skill 反向生成：
- 5 个正例 query
- 3 类 hard negative query（`same_domain_different_problem`, `same_tech_different_use`, `over_generalized`）

**关键设计**：
- `extra_body` 参数兼容处理：自动检测 vLLM 是否支持 `enable_thinking` 参数，不支持时自动降级
- trigram Jaccard 相似度过滤假负例
- MD5 hash 去重

输出：`data/train_questions_dedup.jsonl`

### 4.4 第三步：构造正式数据集（`data/build_datasets.py`）

将 query-skill 对转成正式训练格式，补齐 downstream supervision 字段（`skill_marker`, `action`, `answer`, `full_text`）。

按 `skill_key` 做分层切分（stratified split），保证每个 skill 的样本在 train/val/test 中出现。

输出：
- `data/processed/train.jsonl`, `val.jsonl`, `test.jsonl`
- `data/processed/train_negatives.jsonl`, `val_negatives.jsonl`, `test_negatives.jsonl`
- `data/processed/skill_dict.json`, `skill_metadata.jsonl`, `stats.json`

---

## 五、训练策略（`train_rl.py`）

### 监督目标

| 模式 | 描述 |
|------|------|
| `selection` | 只训练 prompt 末尾的 special skill token 预测 |
| `sequence` | 只训练 skill 注入后续 token 的生成表现 |
| `mixed` | 同时优化 selection + sequence |

### Phase 1 — 监督预训练

```bash
python train_rl.py \
    --model <base_model_path> \
    --phase supervised \
    --train_file data/processed/train.jsonl \
    --val_file data/processed/val.jsonl \
    --skill_dict_file data/processed/skill_dict.json \
    --num_epochs_supervised 10 \
    --lr 1e-3 --log_every 50 \
    --save_dir checkpoints/qwen3b \
    --supervised_objective selection
```

### Phase 2 — RL 微调（REINFORCE）

```bash
python train_rl.py \
    --model <base_model_path> \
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

联合奖励：`R = alpha * R_selection + beta * R_execution`

| 奖励 | 计算方式 |
|------|---------|
| `R_selection` | 预测 skill == GT → 1.0，否则 0.0 |
| `R_execution`（默认） | GT 与预测 skill embedding 的余弦相似度 → [0,1] |
| `R_execution`（可选） | Qwen3-32B LLM-as-judge，0.0~1.0 |

---

## 六、实验记录（2026-04-03 首次端到端执行）

### 6.1 实验环境

| 项目 | 详情 |
|------|------|
| 学生模型 | `Qwen2.5-3B-Instruct`（`/home/Dataset/Models/Qwen/Qwen2.5-3B-Instruct`） |
| 数据生成模型 | `Qwen3-VL-32B-Instruct`（vLLM，`http://localhost:9251/v1`） |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition × 7（训练使用 GPU 5，~21GB 空闲） |
| conda 环境 | `finer`（torch 2.8.0, transformers 4.57.5, openai 2.15.0） |
| repo cache | `data/.repo_cache/`，224,512 个 SKILL.md 预缓存 |

### 6.2 数据构建结果

| 阶段 | 输出 | 数量 |
|------|------|------|
| Step 1: 爬取 Skills | `data/raw_skills.jsonl` | **459 skills**（17 类别） |
| Step 2: 生成 Pairs | `data/train_questions_dedup.jsonl` | **3,000 pairs**（1,485 正 + 1,515 负） |
| Step 3: 数据集切分 | `data/processed/` | train=891 / val=297 / test=297（297 skills） |

**类别分布（正例 query）**：
| 类别 | 数量 | 类别 | 数量 |
|------|------|------|------|
| general | 425 | file_system | 175 |
| web_search | 125 | api_integration | 100 |
| security | 95 | code_execution | 90 |
| devops | 90 | ai_ml | 85 |
| version_control | 70 | data_analysis | 55 |
| geospatial | 55 | finance | 45 |
| database | 30 | communication | 15 |
| knowledge_retrieval | 15 | text_processing | 10 |
| browser_automation | 5 | | |

### 6.3 训练过程

#### Phase 1 — 监督预训练

- 目标：`selection`（仅训练 skill token 预测）
- 学习率：`1e-3`，调度器：CosineAnnealingLR
- 训练轮数：10 epochs
- 每 epoch 耗时：~36s（~25 it/s）

**验证 F1 曲线**：
```
Epoch  1: F1 = 0.404
Epoch  2: F1 = 0.448
Epoch  3: F1 = 0.576
Epoch  4: F1 = 0.633
Epoch  5: F1 = 0.636
Epoch  6: F1 = 0.667
Epoch  7: F1 = 0.684  ← best
Epoch  8: F1 = 0.684
Epoch  9: F1 = 0.684
Epoch 10: F1 = 0.684
```

训练 loss 在 epoch 3 后收敛至 ~0.0，训练集 F1 达到 1.0。验证集 F1 在 epoch 7 达到 0.684 后稳定。

#### Phase 2 — RL 微调

- 奖励：`R = 0.3 * R_sel + 0.7 * R_exec`（embedding proxy reward）
- 学习率：`1e-4`
- 训练轮数：5 epochs
- 每 epoch 耗时：~64s（~14 it/s）

**验证准确率曲线**：
```
RL Epoch 1: Accuracy = 0.640  ← best
RL Epoch 2: Accuracy = 0.596
RL Epoch 3: Accuracy = 0.620
RL Epoch 4: Accuracy = 0.586
RL Epoch 5: Accuracy = 0.613
```

RL 阶段训练 reward 接近 1.0（在训练集上几乎完美），但验证集上未能超越 Phase 1。

### 6.4 评估结果

在 test split（297 examples，每 skill 1 个测试样本）上的 **skill selection accuracy**：

| 模型 | 准确率 | 正确数/总数 |
|------|--------|-----------|
| **Zero-shot**（无 skill embedding） | **0.0%** | 0/297 |
| **Phase 1**（监督预训练） | **69.0%** | 205/297 |
| **Phase 2**（RL 微调） | **66.3%** | 197/297 |

### 6.5 结果分析

1. **Zero-shot → Phase 1**：从 0% 到 69%，验证了 skill embedding 路由方案的有效性。zero-shot 模型在 297 个 skill 中完全无法选择，因为没有训练过的 skill embedding 层提供的信息纯粹是噪声。

2. **Phase 1 → Phase 2**：RL 微调未带来提升（66.3% vs 69.0%），可能原因：
   - 监督阶段已将训练集 loss 压至 0，embedding 已充分分离
   - embedding proxy reward（余弦相似度）缺乏比 CE loss 更丰富的信号
   - RL 的探索（从 softmax 采样 skill）可能轻微扰动已收敛的 embedding 空间
   - 5 epoch RL 训练可能不足以稳定（accuracy 在 0.586~0.640 间波动）

3. **错误分析**：失败案例集中在语义高度相似的 skill 对，如 `accessibility-auditing` vs `accessibility-auditor` vs `a11y-checker`。这类 skill 的 query 在语义空间中几乎重叠，模型难以区分。

### 6.6 代码修改记录

本次实验需要的代码修改（2 处）：

1. **`data/crawl_github_skills.py` — `parse_skill_md()` 函数**
   新增 YAML frontmatter 解析。原函数不识别 `---` 分隔的 YAML 头部，导致大量 skill 的 `description` 字段过短被质量过滤淘汰（500 → 11）。修复后提取到 459 个高质量 skill。

2. **`data/generate_questions.py` — `QueryGenerator._call()` 方法**
   新增 `extra_body` 参数兼容处理。Qwen3-VL-32B-Instruct 的 vLLM 服务可能不支持 `chat_template_kwargs` 中的 `enable_thinking` 参数。改为类级 flag + try/except 降级方案。

---

## 七、Checkpoint 与产出物

```
checkpoints/qwen3b/
├── phase1/
│   ├── best.pth                    # F1=0.684 (epoch 7)
│   ├── epoch_1_f1=0.404.pth
│   ├── epoch_2_f1=0.448.pth
│   ├── ...
│   └── epoch_10_f1=0.684.pth
└── phase2/
    ├── best.pth                    # acc=0.640 (epoch 1)
    ├── epoch_1_acc=0.640.pth
    ├── ...
    └── epoch_5_acc=0.613.pth

outputs/
├── zeroshot.jsonl                  # 0/297 = 0.0%
├── phase1.jsonl                    # 205/297 = 69.0%
└── phase2.jsonl                    # 197/297 = 66.3%
```

---

## 八、文件结构

```
SkillsGen/
├── model/
│   ├── __init__.py
│   └── skill_lm.py              # 核心模型（embedding 注入 + 扩展词表）
├── data/
│   ├── crawl_github_skills.py   # Step 1: 爬取 Skill 库
│   ├── generate_questions.py    # Step 2: 反向生成 query-skill 对
│   ├── build_datasets.py        # Step 3: 构造 train/val/test
│   ├── skill_dataset.py         # full-sequence skill injection 数据集
│   ├── prepare_skillsbench.py   # SkillsBench benchmark 适配
│   ├── generate_synthetic.py    # synthetic smoke test
│   ├── raw_skills.jsonl         # 459 skills
│   ├── train_questions_dedup.jsonl  # 3,000 pairs
│   ├── processed/               # 正式训练/验证/测试集
│   │   ├── train.jsonl (891)
│   │   ├── val.jsonl (297)
│   │   ├── test.jsonl (297)
│   │   ├── skill_dict.json (297 skills)
│   │   ├── skill_metadata.jsonl
│   │   └── stats.json
│   └── .repo_cache/             # GitHub 仓库缓存 (224K SKILL.md)
├── scripts/
│   ├── prepare_datasets.sh      # 只准备正式数据
│   └── run_pipeline.sh          # 数据 + 训练 + RL + 测试
├── train.py                     # 旧的 synthetic 入口
├── train_rl.py                  # 当前主训练入口
├── inference.py                 # 推理评估
├── checkpoints/                 # 训练产出
├── outputs/                     # 评估结果
├── requirements.txt
├── README.md
└── PROJECT_CONTEXT.md
```

---

## 九、当前进度

- [x] 核心模型重构完成（embedding 注入 + 训推一致）
- [x] `selection / sequence / mixed` 三种监督目标已接通
- [x] `allow_skill_context_gradient` 已支持
- [x] 数据构建脚本完成并验证
- [x] **真实 Skills 爬取** — 459 skills, 17 categories
- [x] **真实 Query-Skill 对生成** — 3,000 pairs
- [x] **数据集切分** — train=891 / val=297 / test=297
- [x] **Phase 1 监督训练** — best F1 = 0.684
- [x] **Phase 2 RL 微调** — best acc = 0.640
- [x] **三组对比评估** — zero-shot 0% / Phase1 69.0% / Phase2 66.3%

### V2 改进（2026-04-04）

- [x] **P0: Skill 库清洗** — 459→397 skills（去占位符、修描述、语义去重 threshold=0.85、LLM 重分类 general→具体类别）
- [x] **P0: 高质量 Query 生成** — 每 skill 12 正例+3 负例，total 6,760 pairs（改进 prompt 加入 category+区分度要求）
- [x] **P0: 数据规模提升** — train=3972 / val=397 / test=397（每 skill 10+ train）
- [x] **P1: 重训 Phase 1** — best F1 = **0.836**（vs 旧 0.684，+22%）
- [x] **P2: RL with LLM-judge** — best acc = **0.824**（vs 旧 0.640，+29%）
- [x] **评估改进** — 新增 Recall@K, Macro-F1, per-category breakdown

### V2 结果对比

| 指标 | V1 (旧) | V2 (新) | 提升 |
|------|---------|---------|------|
| Skills | 297 | 397 | +34% |
| Train samples | 891 | 3,972 | +346% |
| Phase 1 F1 | 0.684 | 0.836 | +22% |
| Phase 2 Acc | 0.640 | 0.824 | +29% |
| Phase 1 Eval Acc | 69.0% | 81.9% | +12.9% |
| Phase 1 Recall@5 | N/A | 95.2% | — |
| Phase 1 Recall@10 | N/A | 97.0% | — |
| Phase 1 Macro-F1 | N/A | 0.775 | — |

### V2 训练曲线

**Phase 1 V2 (selection, lr=1e-3)**:
```
Epoch  1: F1=0.524    Epoch  6: F1=0.798
Epoch  2: F1=0.632    Epoch  7: F1=0.836 ← best
Epoch  3: F1=0.718    Epoch  8: F1=0.836
Epoch  4: F1=0.761    Epoch  9: F1=0.834
Epoch  5: F1=0.781    Epoch 10: F1=0.834
```

**Phase 2 V2 (RL + LLM-judge, lr=5e-5)**:
```
RL Epoch 1: Acc=0.824 ← best   RL Epoch 4: Acc=0.814
RL Epoch 2: Acc=0.819           RL Epoch 5: Acc=0.806
RL Epoch 3: Acc=0.811
```

### V2 关键改进分析

1. **数据清洗是最大贡献者**：去除占位符 skill 和语义重复后，模型不再需要在高度重叠的 skill 间做无意义区分
2. **数据规模从 3 条/skill 到 10 条/skill**：防止过拟合，提升泛化（train F1 到 epoch 5 才到 1.0）
3. **LLM-judge + 更小 lr 让 RL 稳定**：RL accuracy 在 0.806-0.824 间波动，不再像 V1 那样大幅下跌（0.586-0.640）
4. **Recall@5=95.2%** 说明即使 top-1 错了，正确 skill 大概率在前 5 里，实用性很强

### 未来改进方向

1. **扩大 Skill 规模**：当前仅用 459 skills。可从 224K 缓存中提取更多（需改进类别推断和去重逻辑）
2. **增加训练数据**：当前每 skill 仅 ~3 个正例 query。增加到 10-20 个可能显著提升泛化能力
3. **RL 改进**：引入 LLM-as-judge reward（而非 embedding proxy）、增大 RL epoch 数、调节 entropy bonus
4. **Sequence 训练**：当前仅用 `selection` 目标。接入 `mixed` 目标让 skill embedding 被下游生成 loss 联合优化
5. **跨域泛化**：在 SkillsBench 等外部 benchmark 上测试

---

## 十、实验过程问题复盘

### 问题一：YAML Frontmatter 导致 Skills 几乎全被过滤（严重）

**现象**：第一次执行 `crawl_github_skills.py`，从 224K 个 SKILL.md 中仅提取到 11 个 skill（目标 200-500）。质量过滤日志显示 `{'short_description': 487, 'short_body': 2}`——487 个 skill 因 description 太短被砍掉。

**根因**：Claude Skill Registry 中的 SKILL.md 几乎都使用 YAML frontmatter 格式：
```markdown
---
name: skill-creator
category: development-code
description: Guide for creating effective skills...
---
# Skill Creator
...
```

但 `parse_skill_md()` 完全不识别 `---` 分隔符。它把 YAML 块当成普通文本跳过，然后将第一个非标题行（往往是 `Status: ACTIVE` 之类的短文本）误认为 description。结果大量 skill 因为 `len(description) < 12` 被质量过滤淘汰。

**解决**：在 `parse_skill_md()` 开头增加 frontmatter 检测——如果内容以 `---` 开头，就用 `split("---", 2)` 分离 YAML 块，用正则逐行提取 `name`/`description`/`category` 字段，再把剩余部分交给原有的 heading/paragraph 解析逻辑。修复后：**459 skills**，17 个类别。

**启示**：
- 数据 pipeline 中，解析逻辑的小疏漏会导致下游数据量断崖式下降
- debug 时第一步应看质量过滤的 removal breakdown（代码已经打印了分类统计，直接指向了问题根源）
- 真实数据的格式远比设计时假设的多样——YAML frontmatter 在 Markdown 生态中是主流格式，不可忽略

### 问题二：`extra_body` API 参数兼容性（预防性）

**现象**：`generate_questions.py` 和 `train_rl.py` 中的 LLM API 调用硬编码了 `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`。这是给 Qwen3 文本模型设计的，用于关闭 extended thinking 模式。但实验中使用的是 Qwen3-VL-32B-Instruct（VL 模型），不确定其 vLLM 服务是否支持此参数。

**解决**：在 `QueryGenerator` 类加了一个类级 flag `_supports_extra_body = True`。首次 API 调用时带上 `extra_body`，如果因该参数报错，就将 flag 设为 False，后续所有调用自动降级。实际运行中 VL 模型恰好也支持此参数，降级逻辑未触发——但保证了换模型不会挂。

**启示**：与外部 API 交互时，永远不要假设所有参数都被支持。graceful degradation 比 crash 好，尤其是数据生成这种长时间运行的 pipeline。

### 问题三：后台训练进程输出缓冲（工程）

**现象**：Phase 1 训练用 `| head -50` 截取前 50 行输出来检查是否正常启动。结果输出文件长时间为空——进程在运行（GPU 显存已占用），但看不到任何日志。

**根因**：Python 的 stdout 缓冲 + pipe 到 `head` 时，需要凑够 50 行才会刷新。训练日志被 tqdm 进度条占据（tqdm 使用 `\r` 覆盖同一行），实际"新行"增长很慢。加上 `conda run` 默认会捕获子进程输出。

**解决**：停掉进程，改用 `python -u`（unbuffered stdout）+ `conda run --no-capture-output` 重启，去掉 `head -50`。

**启示**：长时间运行的训练任务，不要用 pipe 截断输出。直接写日志文件或用 unbuffered 模式观察。

### 问题四：RL 微调未能超越监督学习（实验发现）

**现象**：Phase 2 RL 的最佳验证准确率（64.0%）低于 Phase 1 监督结果（69.0%）。RL 训练中 reward 接近 1.0，但验证集 accuracy 在 0.586-0.640 间波动。

**分析**：

1. **监督阶段已经 overfit 到训练集**。训练集 F1=1.0、loss=0.0，skill embedding 空间已被 CE loss 充分分离。RL 的 binary selection reward（对/错）不比 CE loss 提供更多信息。

2. **Embedding proxy reward 信号太弱**。用余弦相似度做 execution reward，本质只衡量两个 embedding 向量的距离。但在 Phase 1 训练完后，正确 skill 的 embedding 和 GT 已完全对齐，余弦相似度接近 1.0，梯度信号极弱。

3. **RL 采样引入噪声**。REINFORCE 从 skill 分布中采样——即使正确率 95%+，5% 的错误采样也通过梯度更新扰动已收敛的 embedding 空间。这解释了 validation accuracy 的波动。

4. **5 epoch 可能不足以稳定**。RL 的 running baseline 需要时间热身，前几个 epoch 的梯度方差较大。

**启示**：
- RL 微调在 reward 信号不够丰富、监督基线已经很强时，不一定比纯监督更好
- 如果要让 RL 真正有价值，需要引入监督 loss 不能直接优化的指标（比如 LLM-as-judge 评估 skill 使用后的生成质量）
- 先确认 RL 的 reward 是否比 supervised loss 提供了"新信息"，再决定是否启用 RL 阶段

### 问题五：语义近似的 Skill 难以区分（数据层面）

**现象**：test set 中大量高度相似的 skill 名：`accessibility-auditing` / `accessibility-auditor` / `accessibility-compliance` / `a11y-checker` / `a11y-tester`。Phase 1 的 92 个错误预测中，很多是把 query 路由到了语义相似的 sibling skill。

**根因**：skill 库只做了名字去重，没有语义去重。从 224K SKILL.md 中提取的 skill 存在大量功能重叠——多个仓库各自定义了几乎相同功能的 skill，只是名字略有不同。一个 linear embedding 层很难在这些高度重叠的语义空间中画出清晰的决策边界。

**启示**：
- Skill 库的去重/合并策略至关重要。在实际应用中，应先对 skill 做语义聚类（如 embedding cosine > 0.9 的合并），再训练路由器
- 当前 459 → 297 的过程只做了 stratified split 中的自然筛选，没有主动的语义去重
- 这也意味着当前 69% 的准确率是在一个"困难"设置下获得的——如果合并语义重复的 skill，准确率会显著更高

### 总结

整个实验真正卡壳的只有**问题一**（frontmatter 解析）。其他问题要么是预防性修复（问题二），要么是工程细节（问题三），要么是实验发现（问题四、五）。核心结论是清晰的：**一个 2.4MB 的可训练 embedding 层就能把 297 类 skill 的路由准确率从 0% 拉到 69%**。瓶颈不在模型，在数据——更多样化的 query、更干净的 skill 分类、更丰富的 RL reward 信号，都是可以继续改进的方向。
