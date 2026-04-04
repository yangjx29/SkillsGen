# SkillsGen 实验排期与设计梳理

> 最后更新：2026-04-04

---

## 一、当前状态盘点

### 1.1 数据

| 文件 | 规模 | 说明 |
|------|------|------|
| `data/raw_skills_clean.jsonl` | 397 skills | 清洗后的 skill 库（去占位符、语义去重、LLM 重分类） |
| `data/train_questions_v2_dedup.jsonl` | 6,760 pairs | 4,766 正例 + 1,994 负例 |
| `data/processed_v2/train.jsonl` | 3,972 条 | 每 skill 10-12 条正例 |
| `data/processed_v2/val.jsonl` | 397 条 | 每 skill 1 条 |
| `data/processed_v2/test.jsonl` | **397 条** | **每 skill 仅 1 条 ← 需要扩大** |

**类别分布**（22 类）：file_system(49), api_integration(40), web_search(38), code_execution(38), general(28), ai_ml(27), security(25), devops(24), data_analysis(22), accessibility(19), version_control(14), geospatial(13), finance(12), database(9), documentation(8), text_processing(8), communication(8), knowledge_retrieval(6), creative_writing(4), testing(2), education(1), browser_automation(1)

**数据问题**：
- test set 每 skill 仅 1 条，无统计意义
- 没有专门为 generation quality 评估准备的 reference answer
- 负例没有在训练中使用（当前只用了正例）

### 1.2 模型与训练

| 项目 | 详情 |
|------|------|
| 基座模型 | Qwen2.5-3B-Instruct（冻结） |
| 可训练层 | `skill_embed`: nn.Linear(3072, 397)，1.2M 参数 |
| Phase 1 | selection 目标，10 epochs，best F1=0.836 |
| Phase 2 | RL + LLM-judge，5 epochs，best acc=0.824 |
| **未做** | **mixed 目标训练**（selection + sequence 联合优化） |

### 1.3 评估结果

| 指标 | Phase 1 (SFT) | Phase 2 (RL) |
|------|:------------:|:------------:|
| Top-1 Accuracy | 81.9% | 80.6% |
| Recall@3 | 93.2% | 91.9% |
| Recall@5 | 95.2% | 95.0% |
| Recall@10 | 97.0% | 97.2% |
| Macro-F1 | 0.775 | 0.759 |
| Latency | 22.1ms | 22.9ms |

**评估问题**：
- 没有任何 baseline 对比
- 没有 generation quality 评估（stop_after_first_skill=True，选完就停）
- 没有 scalability 实验
- 没有 ablation study
- V2 数据上没跑 zero-shot

### 1.4 可用资源

| 资源 | 状态 |
|------|------|
| vLLM 服务 | Qwen3-VL-32B-Instruct @ localhost:9251 |
| GPU 空闲 | GPU 1(37GB), GPU 2(74GB), GPU 4(57GB) 最充裕 |
| 可用模型 | Qwen2.5-{0.5B, 1.5B, 3B, 7B, 14B}-Instruct, Qwen2.5-VL-32B |
| conda env | `finer`（torch 2.8.0, transformers 4.57.5） |

### 1.5 代码

| 文件 | 功能 | 状态 |
|------|------|------|
| `data/crawl_github_skills.py` | 爬取 skill（含 frontmatter 解析） | 完成 |
| `data/clean_skills.py` | 清洗 skill 库 | 完成 |
| `data/generate_questions.py` | LLM 生成 query-skill 对 | 完成 |
| `data/build_datasets.py` | 构建 train/val/test | 完成 |
| `model/skill_lm.py` | SkillLM 模型 | 完成 |
| `train_rl.py` | 两阶段训练（SFT + RL） | 完成 |
| `inference.py` | 评估（含 Recall@K, Macro-F1） | 完成 |
| **baseline 评估脚本** | **BM25, SentBERT 等** | **缺失** |
| **generation 评估** | **生成质量 LLM-judge** | **inference.py 中有框架但未实际使用** |

---

## 二、论文 claim 与实验支撑对照

| 论文 claim | 需要的实验 | 当前状态 |
|------------|-----------|---------|
| "参数化 skill 比文本检索更精准" | vs BM25, SentBERT, E5 对比 | **缺失** |
| "比全模型内化更轻量可扩展" | vs LoRA/Full-FT 对比 + scalability 曲线 | **缺失** |
| "skill embedding 提升后续生成质量" | generation quality 评估 (LLM-judge) | **缺失** |
| "仅 1.2M 参数" | 参数量/FLOPs 对比表 | 数字有，但没做对比 |
| "推理 22ms" | latency 对比表 | 数字有，但没做对比 |
| "Recall@5=95.2%" | 和 baseline 的 Recall@K 对比 | **缺失** |
| "可扩展——新增 skill 无需重训" | 不同 skill 数量下的 accuracy 曲线 | **缺失** |
| "两阶段训练：SFT+RL 均有贡献" | ablation: Phase1 only vs Phase1+2 | 有数据但未形式化 |

---

## 三、实验排期

### Phase A: 数据补强（~2h）

**目标**：扩大 test set，为 generation 评估准备 reference answer。

| 编号 | 任务 | 详情 | 耗时 |
|------|------|------|------|
| A1 | 扩大 test set | 每 skill 生成额外 5 条 test query（用 vLLM），总计 ~2000 条 test | 40min |
| A2 | 重建数据集 | 重新切分，保证 train≥10/skill, val≥3/skill, test≥5/skill | 5min |
| A3 | 生成 reference answer | 对 test set 的每条 query，用 Qwen3-VL-32B 生成 "使用正确 skill 时的参考回答" | 30min |

### Phase B: Baseline 实验（~3h）

**目标**：建立完整的 baseline 对比。

| 编号 | 任务 | 方法 | 耗时 |
|------|------|------|------|
| B1 | Random baseline | 随机选 skill，计算 Acc/Recall@K | 1min |
| B2 | BM25 | 用 rank_bm25 对 query vs skill description 检索 | 20min |
| B3 | Sentence-BERT | all-MiniLM-L6-v2 编码 query 和 description，cosine 检索 | 20min |
| B4 | BGE / E5 | BAAI/bge-large-en-v1.5 或 intfloat/e5-large，同上 | 20min |
| B5 | LLM zero-shot | 把 skill 名+描述列表放 context，让 Qwen2.5-3B 直接选 | 30min |
| B6 | LoRA fine-tune | 用 LoRA 在 Qwen2.5-3B 上微调 (query→skill_name) 分类任务 | 1h |
| B7 | Full-text oracle | 把正确 skill 全文放 context，让 LLM 生成回答（generation 上界） | 20min |

**代码**：需要写一个 `baselines/` 目录，包含各 baseline 的评估脚本。

### Phase C: 核心实验——我们的方法（~4h）

**目标**：完整跑通我们的方法的所有配置。

| 编号 | 任务 | 详情 | 耗时 |
|------|------|------|------|
| C1 | Zero-shot（V2 数据） | 无 skill embedding 的 baseline | 15min |
| C2 | Phase 1: selection 目标 | 当前已有，需在新 test set 上重新评估 | 15min |
| C3 | Phase 1: **mixed 目标** | selection + sequence 联合训练 | 30min 训练 + 15min 评估 |
| C4 | Phase 2: RL (selection) | 在 C2 基础上 RL 微调 | 20min |
| C5 | Phase 2: RL (mixed) | 在 C3 基础上 RL 微调 | 20min |
| C6 | **Generation quality 评估** | 对 C2/C3/C4/C5 的最优模型，生成回答 + LLM-judge 评分 | 1h |
| C7 | **对比实验汇总表** | 汇总所有方法的 Acc/Recall@K/F1/GenQuality/Latency/Params | 30min |

### Phase D: 分析实验（~3h）

**目标**：Scalability + Ablation + 深度分析。

| 编号 | 任务 | 详情 | 耗时 |
|------|------|------|------|
| D1 | Scalability 实验 | 在 50/100/200/400 skills 子集上分别训练+评估，画 acc vs skill_count 曲线 | 1.5h |
| D2 | Ablation: 训练数据量 | 3/5/10 条/skill 下的 accuracy | 30min |
| D3 | Ablation: Phase 1 vs Phase 1+2 | 拆解 RL 的增量贡献 | 已有数据，整理 |
| D4 | Ablation: selection vs mixed | 拆解 sequence loss 的贡献 | 整理 C2 vs C3 |
| D5 | Error analysis | 分析错误案例的模式（语义重叠、类别混淆、query 歧义） | 30min |
| D6 | Per-category 深度分析 | 哪些类别 baseline 就够了，哪些必须用我们的方法 | 整理 |

### Phase E: 加分实验（~2h，可选）

| 编号 | 任务 | 详情 | 耗时 |
|------|------|------|------|
| E1 | 跨模型迁移 | Qwen2.5-3B 训练的 embedding 迁移到 7B 测试 | 30min |
| E2 | 不同基座模型 | 在 Qwen2.5-{1.5B, 7B} 上重复实验 | 1h |
| E3 | Embedding 可视化 | t-SNE/UMAP 展示 skill embedding 空间，用颜色标注 category | 20min |
| E4 | 新增 skill 的 zero-shot 泛化 | 训练时不见某些 skill，测试时加入，看能否基于 description 初始化 | 30min |

---

## 四、时间线

```
Day 1 (今天剩余):
  ├── Phase A: 数据补强 (A1-A3)                              ~2h
  └── Phase B: 开始写 baseline 脚本 + 跑 B1-B4              ~1.5h

Day 2:
  ├── Phase B: 完成 B5-B7                                    ~2h
  ├── Phase C: C1-C5 训练 + 评估                             ~2h
  └── Phase C: C6 generation quality 评估                    ~1h

Day 3:
  ├── Phase C: C7 汇总对比表                                 ~30min
  ├── Phase D: D1 scalability 实验                           ~1.5h
  ├── Phase D: D2-D6 ablation + 分析                         ~1.5h
  └── 汇总所有结果，更新 PROJECT_CONTEXT.md                    ~1h

Day 4 (可选):
  └── Phase E: 加分实验                                      ~2h

Day 5+:
  └── 论文写作：Method / Experiments / Results
```

---

## 五、最终论文实验表格设计（草案）

### Table 1: Main Results — Skill Selection

| Method | Type | Params | Top-1 Acc | R@3 | R@5 | R@10 | Macro-F1 | Latency |
|--------|------|--------|:---------:|:---:|:---:|:----:|:--------:|:-------:|
| Random | — | 0 | 0.25% | — | — | — | — | — |
| BM25 | Retrieval | 0 | ? | ? | ? | ? | ? | ? |
| Sentence-BERT | Retrieval | 0 | ? | ? | ? | ? | ? | ? |
| BGE-large | Retrieval | 0 | ? | ? | ? | ? | ? | ? |
| LLM zero-shot | Prompt | 0 | ? | ? | — | — | ? | ? |
| LoRA | Fine-tune | ~4M | ? | ? | ? | ? | ? | ? |
| **Ours (SFT)** | **Embedding** | **1.2M** | **81.9%** | **93.2%** | **95.2%** | **97.0%** | **0.775** | **22ms** |
| **Ours (SFT+RL)** | **Embedding** | **1.2M** | **82.4%** | ? | ? | ? | ? | **23ms** |

### Table 2: Generation Quality (选完 skill 后的回答质量)

| Method | Skill Selection | Generation (LLM-Judge 0-10) | Context Tokens |
|--------|:-:|:-:|:-:|
| No skill (vanilla LLM) | — | ? | 0 |
| BM25 + full text in context | ? | ? | ~1000 |
| Ours (selection only) | 81.9% | ? | 1 (embedding) |
| Ours (mixed objective) | ? | ? | 1 (embedding) |
| Oracle (correct skill full text) | 100% | ? | ~1000 |

### Figure: Scalability — Accuracy vs Number of Skills

```
accuracy
  |  ours ─────── 稳定
  |  BM25 ──────╲ 下降
  |  SentBERT ───╲ 下降
  |_________________ skill count
  50  100  200  400
```

### Table 3: Ablation Study

| Variant | Top-1 Acc | Gen Quality |
|---------|:---------:|:-----------:|
| Phase 1 (selection only) | 81.9% | ? |
| Phase 1 (mixed) | ? | ? |
| Phase 1 + Phase 2 (selection) | 82.4% | ? |
| Phase 1 + Phase 2 (mixed) | ? | ? |
| w/o data cleaning | ? | ? |
| 3 queries/skill | ? | ? |
| 5 queries/skill | ? | ? |
| 10 queries/skill | 81.9% | ? |

---

## 六、风险与备案

| 风险 | 概率 | 影响 | 备案 |
|------|------|------|------|
| BM25/SentBERT 意外很强(>75%) | 中 | 削弱我们的 claim | 强调 scalability 和 generation quality 的优势 |
| LoRA 比我们强 | 低 | 严重 | LoRA 参数量更大且不可热插拔——换角度比 |
| Mixed 目标训练不收敛 | 中 | 缺少 gen quality 支撑 | 只做 selection 实验，调整论文 claim |
| Generation quality 提升不显著 | 中 | 削弱核心 claim | 聚焦 routing efficiency 和 scalability |
| Scalability 曲线不如预期 | 低 | 削弱 scalability claim | 分析具体原因，可能需调整训练策略 |
