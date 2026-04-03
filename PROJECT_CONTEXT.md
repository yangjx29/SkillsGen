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

## 四、数据 Pipeline（已整理为可复现流程）

当前正式数据链路分成 4 个阶段：

1. `data/raw_skills.jsonl`：原始 Skill 库  
2. `data/train_questions_dedup.jsonl`：query-skill 训练对  
3. `data/processed/{train,val,test}.jsonl`：正式训练/验证/测试集  
4. `data/skillsbench/`：额外 benchmark 测试集

### 第一步：爬取 Skill 库（`data/crawl_github_skills.py`）

来源：
1. Claude Skill Registry / 社区 skill registry
2. SkillsBench 仓库内 `SKILL.md`
3. GitHub code search（`SKILL.md` / skill README）

输出文件：`data/raw_skills.jsonl`

每条 Skill 的正式格式：
```json
{
  "id": "github:owner/repo:web_search",
  "name": "web_search",
  "description": "Search the web for up-to-date information on a topic.",
  "body": "# Web Search\n\n## Instructions\n...",
  "category": "web_search",
  "source": "github",
  "url": "https://github.com/owner/repo/blob/main/SKILL.md"
}
```

执行命令：
```bash
python data/crawl_github_skills.py \
    --out_file data/raw_skills.jsonl \
    --max_skills 80000 \
    --github_token "$GITHUB_TOKEN" \
    --resume
```

### 第二步：反向生成 query-skill 对（`data/generate_questions.py`）

使用 **Qwen3-32B + vLLM**，对每个 Skill 反向生成：
- 5 个正例 query
- 3 类 hard negative query

原始输出：`data/train_questions.jsonl`  
去重输出：`data/train_questions_dedup.jsonl`

正式格式：
```json
{
  "query": "Find the latest guidance on migrating a PostgreSQL database with minimal downtime.",
  "skill_name": "database_migration",
  "skill_key": "<database_migration>",
  "skill_id": "github:owner/repo:database_migration",
  "category": "database",
  "description": "Plan and execute relational database migrations safely.",
  "is_negative": false,
  "neg_type": null,
  "source": "github",
  "url": "https://github.com/owner/repo/blob/main/SKILL.md"
}
```

vLLM 启动命令：
```bash
CUDA_VISIBLE_DEVICES=0,1 python -m vllm.entrypoints.openai.api_server \
    --model /home/Dataset/Models/Qwen/Qwen3-32B \
    --tensor-parallel-size 2 \
    --port 8001 \
    --served-model-name qwen3-32b \
    --max-model-len 4096
```

生成命令：
```bash
python data/generate_questions.py \
    --skills_file data/raw_skills.jsonl \
    --out_file data/train_questions.jsonl \
    --target_pairs 40000 \
    --model qwen3-32b \
    --api_base http://localhost:8001/v1 \
    --n_workers 16 \
    --resume
```

### 第三步：构造正式 train / val / test（`data/build_datasets.py`）

`data/train_questions_dedup.jsonl` 还只是 query-skill 对，不够直接用于“skill 使用表现”训练。  
`data/build_datasets.py` 会把它转成正式训练格式，并补齐 downstream supervision 字段：

- `skill_marker`
- `action`
- `answer`
- `full_text`

正式输出文件：
- `data/processed/train.jsonl`
- `data/processed/val.jsonl`
- `data/processed/test.jsonl`
- `data/processed/skill_dict.json`
- `data/processed/skill_metadata.jsonl`
- `data/processed/stats.json`

正式训练样本格式：
```json
{
  "query": "Find the latest guidance on migrating a PostgreSQL database with minimal downtime.",
  "skill_name": "database_migration",
  "skill_key": "<database_migration>",
  "skill_id": "github:owner/repo:database_migration",
  "skill_index": 17,
  "skill_marker": "[SKILL]",
  "category": "database",
  "source": "github",
  "description": "Plan and execute relational database migrations safely.",
  "action": "I will inspect the migration constraints, identify the least disruptive migration path, and stage the rollout carefully.",
  "answer": "Then I will provide a migration plan that minimizes downtime and highlights the main operational risks.",
  "full_text": "Task: ...\nAction: [SKILL]\nAssistant: ...",
  "is_negative": false
}
```

关键设计：
- `skill_marker` 统一使用通用占位符 `[SKILL]`
- 真实 skill 身份应由 injected skill embedding 决定，而不是靠 `full_text` 中的字面 skill 名
- 这样可以更直接优化“用了 skill 后，后续生成是否更好”

执行命令：
```bash
python data/build_datasets.py \
    --pairs_files data/train_questions_dedup.jsonl \
    --skills_files data/raw_skills.jsonl \
    --out_dir data/processed
```

### 第四步：SkillsBench benchmark（`data/prepare_skillsbench.py`）

这一步不参与正式训练集切分，只用于额外 benchmark。

输出目录：
- `data/skillsbench/test.jsonl`
- `data/skillsbench/skill_dict.json`
- `data/skillsbench/domain_skill_dict.json`

执行命令：
```bash
python data/prepare_skillsbench.py --out_dir data/skillsbench
```

### 一键执行数据构建

如果只想把正式数据准备好，不训练模型，直接运行：
```bash
bash scripts/prepare_datasets.sh
```

它会依次执行：
1. `prepare_skillsbench.py`
2. `crawl_github_skills.py`
3. 启动 vLLM
4. `generate_questions.py`
5. `build_datasets.py`

---

## 五、训练策略（`train_rl.py`）

当前训练分三种监督目标：

1. `selection`
   只训练 prompt 末尾的 special skill token 预测。
2. `sequence`
   只训练 skill 注入后续 token 的生成表现。
3. `mixed`
   同时优化 selection + sequence。

默认建议：
- Phase 1 用 `mixed`
- Phase 2 再做 RL 微调

### Phase 1 — 监督预训练

当前推荐命令：
```bash
python train_rl.py \
    --model /home/Dataset/Models/Qwen/Qwen2.5-3B-Instruct \
    --phase supervised \
    --train_file data/processed/train.jsonl \
    --val_file data/processed/val.jsonl \
    --save_dir checkpoints/qwen3b \
    --supervised_objective mixed \
    --allow_skill_context_gradient
```

说明：
- `selection` 让模型学会选择正确 special token
- `sequence` / `mixed` 让 injected skill embedding 被后续 token loss 更新
- `allow_skill_context_gradient` 打开后，后续 token loss 可以回流到 skill embedding

### Phase 2 — RL 微调（REINFORCE）

```bash
python train_rl.py \
    --model /home/Dataset/Models/Qwen/Qwen2.5-3B-Instruct \
    --phase rl \
    --train_file data/processed/train.jsonl \
    --val_file data/processed/val.jsonl \
    --load_path checkpoints/qwen3b/phase1/best.pth \
    --alpha 0.3 \
    --beta 0.7 \
    --judge_api_base http://localhost:8001/v1
```

联合奖励：`R = alpha * R_selection + beta * R_execution`

| 奖励 | 计算方式 |
|------|---------|
| `R_selection` | 预测 skill == GT → 1.0，否则 0.0 |
| `R_execution`（默认） | GT 与预测 skill embedding 的余弦相似度 → [0,1] |
| `R_execution`（可选） | Qwen3-32B LLM-as-judge，0.0~1.0 |

### 推理 / 评估

当前主评估集是 `data/processed/test.jsonl`（与训练 skill space 完全一致）。

in-domain 测试集：
```bash
python inference.py \
    --model /home/Dataset/Models/Qwen/Qwen2.5-3B-Instruct \
    --data_dir data/processed \
    --load_path checkpoints/qwen3b/phase2/best.pth
```

SkillsBench 目前仍保留为**额外 benchmark**，但它的 domain skill space 和训练阶段的 skill space 不天然一一对应。  
因此当前不要直接把 `data/skillsbench/test.jsonl` 当作主测试集；若要正式评测，需要单独做 skill remapping / domain projection。

---

## 六、完整可复现执行顺序

### 方案 A：只准备正式数据

```bash
bash scripts/prepare_datasets.sh
```

执行后应得到：
- `data/raw_skills.jsonl`
- `data/train_questions.jsonl`
- `data/train_questions_dedup.jsonl`
- `data/processed/train.jsonl`
- `data/processed/val.jsonl`
- `data/processed/test.jsonl`

### 方案 B：数据 + 训练 + RL + in-domain 测试

```bash
bash scripts/run_pipeline.sh
```

执行后应得到：
- 数据：同上
- checkpoint：`checkpoints/qwen3b/phase1/`, `checkpoints/qwen3b/phase2/`
- 推理结果：`outputs/processed_test_eval.jsonl`

---

## 七、文件结构（更新后）

```
skillsGen/
├── model/
│   ├── __init__.py
│   └── skill_lm.py              # 核心模型（支持 selection / sequence / mixed）
├── data/
│   ├── __init__.py
│   ├── skill_dataset.py         # full-sequence skill injection 数据集
│   ├── crawl_github_skills.py   # Step 1: 爬取 Skill 库
│   ├── generate_questions.py    # Step 2: 反向生成 query-skill 对
│   ├── build_datasets.py        # Step 3: 构造正式 train/val/test
│   ├── prepare_skillsbench.py   # SkillsBench benchmark 适配
│   ├── generate_synthetic.py    # synthetic smoke test
│   └── DATA_FORMATS.md          # 数据文件格式说明
├── scripts/
│   ├── prepare_datasets.sh      # 只准备正式数据
│   └── run_pipeline.sh          # 数据 + 训练 + RL + 测试
├── train.py                     # 旧的 synthetic / ToolkenGPT-style 入口
├── train_rl.py                  # 当前主训练入口
├── inference.py                 # 推理评估
├── requirements.txt
└── PROJECT_CONTEXT.md
```

---

## 八、环境信息

| 项目 | 详情 |
|------|------|
| 学生模型 | `Qwen2.5-3B-Instruct`，路径：`/home/Dataset/Models/Qwen/Qwen2.5-3B-Instruct` |
| 教师/Judge 模型 | `Qwen3-32B`，路径：`/home/Dataset/Models/Qwen/Qwen3-32B` |
| Python 依赖 | PyTorch / transformers / vllm / openai SDK |
| 备注 | 数据构建阶段需要 GitHub 访问与本地 vLLM；训练阶段推荐单独 GPU 资源 |

---

## 九、当前进度

- [x] 核心模型重构完成（embedding 注入 + 训推一致）
- [x] `selection / sequence / mixed` 三种监督目标已接通
- [x] `allow_skill_context_gradient` 已支持，后续 token loss 可更新 skill embedding
- [x] `data/raw_skills.jsonl` 构建脚本完成
- [x] `data/train_questions_dedup.jsonl` 构建脚本完成
- [x] `data/processed/train|val|test.jsonl` 构建脚本完成
- [x] synthetic 数据 smoke test 通过（selection loss / sequence loss / mixed loss 均能计算）
- [ ] 真实 `raw_skills.jsonl` —— **尚未实际执行**
- [ ] 真实 `train_questions_dedup.jsonl` —— **尚未实际执行**
- [ ] 真实 `data/processed/train|val|test.jsonl` —— **尚未实际执行**
- [ ] 正式监督训练 —— **尚未实际执行**
- [ ] RL 微调 —— **尚未实际执行**

### 当前结论

代码层面，正式数据构建逻辑已经完成。  
想得到真正可训练的正式数据，只需要在具备：
- GitHub 访问
- 本地 Qwen3-32B vLLM 服务

的机器上执行：

```bash
bash scripts/prepare_datasets.sh
```

如果还要继续完整训练：

```bash
bash scripts/run_pipeline.sh
```

### 额外说明

数据字段的权威说明已整理在：
- `data/DATA_FORMATS.md`

新会话如果需要恢复项目状态，优先阅读：
1. 本文件 `PROJECT_CONTEXT.md`
2. `data/DATA_FORMATS.md`
3. `scripts/prepare_datasets.sh`
4. `scripts/run_pipeline.sh`
