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

### 第一步：爬取 Skill 库（`data/crawl_github_skills.py`）

来源：
1. Claude Skill Registry（~78K skills，51 类）
2. SkillsBench 仓库内 SKILL.md 文件
3. GitHub code search（SKILL.md 文件名搜索）

每条 Skill 格式：
```json
{
  "id": "source:repo:skill_name",
  "name": "skill_name",
  "description": "≤300 chars",
  "body": "full markdown body",
  "category": "web_search | ...",
  "source": "skillregistry|skillsbench|github",
  "url": "https://..."
}
```
目标：~80K skills → `data/raw_skills.jsonl`

### 第二步：反向生成查询（`data/generate_questions.py`）

用 **Qwen3-32B**（本地 vllm 部署，2×A800）：
- 每个 Skill 生成 **5 个正例**（真实需要该 Skill 的任务描述）
- 生成 **3 类 hard negative**（同领域不同问题 / 同技术不同用途 / 过度泛化）

输出格式：
```json
{
  "query": "用户任务描述",
  "skill_name": "finance_data",
  "skill_id": "registry:owner/repo:finance_data",
  "is_negative": false,
  "neg_type": null,
  "source": "registry"
}
```
目标：~40K 训练对 → `data/train_questions_dedup.jsonl`

vllm 启动命令：
```bash
CUDA_VISIBLE_DEVICES=0,1 python -m vllm.entrypoints.openai.api_server \
    --model /home/Dataset/Models/Qwen/Qwen3-32B \
    --tensor-parallel-size 2 --port 8001 \
    --served-model-name qwen3-32b --max-model-len 4096
```

### 第三步：测试集（`data/prepare_skillsbench.py`）

SkillsBench 86 个任务作为评估集，已下载到 `data/skillsbench/`。

---

## 五、训练策略（`train_rl.py`）

### Phase 1 — 监督预训练

```bash
python train_rl.py --phase supervised \
    --model /home/Dataset/Models/Qwen/Qwen2.5-3B-Instruct \
    --train_file data/train_questions_dedup.jsonl
```

- 纯 cross-entropy，target = 正确 skill token
- Prompt 模板：`"Task: {question}\nThe appropriate skill to use is:"`
- Skill token label 设在 prompt 最后一个位置
- 优化器：Adam，lr=1e-3，CosineAnnealing
- 评估指标：Precision / Recall / F1（按 skill token 预测）

### Phase 2 — RL 微调（REINFORCE）

```bash
python train_rl.py --phase rl \
    --load_path checkpoints/phase1/best.pth \
    --alpha 0.3 --beta 0.7
```

联合奖励：`R = alpha * R_selection + beta * R_execution`

| 奖励 | 计算方式 |
|------|---------|
| `R_selection` | 预测 skill == GT → 1.0，否则 0.0 |
| `R_execution`（默认） | GT 与预测 skill embedding 的余弦相似度 → [0,1] |
| `R_execution`（可选）| Qwen3-32B LLM-as-judge，0.0~1.0 |

- Running mean baseline 减方差
- 熵奖励系数 `entropy_coeff=0.01` 防 collapse

---

## 六、文件结构

```
skillsGen/
├── model/
│   ├── __init__.py
│   └── skill_lm.py          # 核心模型
├── data/
│   ├── __init__.py
│   ├── skill_dataset.py     # SkillDataset（通用格式，有 start/end token idx）
│   ├── crawl_github_skills.py   # Step 1: 爬取 Skills
│   ├── generate_questions.py    # Step 2: Qwen3-32B 出题
│   ├── generate_synthetic.py    # 合成小数据（smoke test 用）
│   ├── prepare_skillsbench.py   # SkillsBench 测试集适配
│   └── skillsbench/         # 已下载的测试集
├── train_rl.py              # 两阶段训练入口
├── inference.py             # 推理评估
├── requirements.txt
├── scripts/
│   └── run_pipeline.sh      # 完整 pipeline 编排
└── PROJECT_CONTEXT.md       # 本文件
```

---

## 七、环境信息

| 项目 | 详情 |
|------|------|
| 学生模型 | `Qwen2.5-3B-Instruct`，路径：`/home/Dataset/Models/Qwen/Qwen2.5-3B-Instruct` |
| 教师/Judge 模型 | `Qwen3-32B`，路径：`/home/Dataset/Models/Qwen/Qwen3-32B` |
| GPU | 2×A800 80GB（训练 + vllm 出题） + 2×RTX A6000 49GB |
| Python 环境 | Python 3.10，PyTorch，transformers，vllm，openai SDK |

---

## 八、当前进度

- [x] 项目架构设计
- [x] `model/skill_lm.py` 完成（含架构重写：embedding 注入 + 训推一致性）
- [x] 数据 pipeline 脚本全部完成
- [x] 训练脚本（Phase 1 + Phase 2 RL）完成
- [x] 合成数据 smoke test 通过
- [ ] 真实数据爬取（80K Skills）—— **未执行**
- [ ] Qwen3-32B 反向出题（40K pairs）—— **未执行**
- [ ] 实际模型训练 —— **未执行**
- [ ] SkillsBench 评估 —— **未执行**

**下一步**：启动 vllm，跑 `crawl_github_skills.py` + `generate_questions.py`，得到真实训练数据后开始 Phase 1 训练。
