# StudyPilot 学习 Agent 项目蓝图

> 用于 2027 秋招 AI 应用开发 / AI Agent 岗位
> 当前形态：纯 Python + CLI，不开发前端，不开发 FastAPI
> 核心技术：LangGraph、RAG、Milvus、PostgreSQL、学习者模型、长期记忆、自动评测

---

## 1. 文档状态与使用方式

这是当前项目唯一有效的产品和工程蓝图。旧的 `PROJECT_BLUEPRINT.md` 公共服务方向已经废弃。

项目按阶段开发。每次只让 Codex 实施一个阶段：

```text
请完整阅读 outputs/STUDYPILOT_PROJECT_BLUEPRINT.md，只实施阶段 N。
开始前检查仓库现状并给出简短计划；不要实现后续阶段。
完成后运行本阶段测试、lint、类型检查和验收命令，生成阶段报告，说明：
1. 完成内容；2. 核心设计理由；3. 测试结果；4. 失败与限制；
5. 我需要亲自理解的代码；6. 下一阶段开始前我应该掌握什么。
```

执行原则：

1. 先建立可运行、可测试的最小闭环，再扩展能力。
2. 数据理解、检索、生成、工作流、记忆依次加入，不同时开工。
3. 每种“智能”能力都需要可观察输入、输出和评测指标。
4. 项目作者必须能解释核心算法与状态变化，不能只会运行 Codex 生成的代码。

---

## 2. 项目定位

### 2.1 一句话介绍

StudyPilot 是一个具有长期学习记忆的 AI 学习 Agent：它根据用户目标和已有水平制定学习计划，使用公开教材进行有依据的讲解，通过提问和测验诊断掌握程度，并持续调整后续教学与复习安排。

### 2.2 核心闭环

```text
设定学习目标
    ↓
评估已有水平
    ↓
生成学习计划
    ↓
检索教材并教学
    ↓
提问或生成练习
    ↓
评价用户回答
    ↓
诊断知识缺口与误解
    ↓
更新知识掌握状态
    ↓
安排复习或进入下一知识点
```

### 2.3 MVP 学习领域

第一版只服务 AI、机器学习、Python 和 Agent 开发相关知识，不做覆盖所有学科的通用教育平台。

示例目标：

- 两周学习 LangGraph 基础。
- 掌握 RAG 的检索和评测。
- 复习 Python 异步编程。
- 理解 embedding、BM25 和混合检索。

### 2.4 面试表达

```text
我实现了一个基于 LangGraph 的个性化学习 Agent。它不是普通教材问答机器人，
而是完成“规划—教学—练习—评估—诊断—记忆—复习”的闭环。
系统使用 Milvus 检索教材和相关学习经历，PostgreSQL保存学习计划、知识掌握度、
误解、LangGraph Checkpoint、运行轨迹与评测结果，并通过公开检索 Benchmark 和
自建教学案例分别评测 RAG、工作流和长期记忆。
```

### 2.5 项目目标

- 理解原始教材进入 RAG 系统的完整数据链路。
- 掌握 BM25、Dense、Hybrid 与 Reranker 的差异和评测。
- 使用 LangGraph 构建显式、有界、可恢复的学习工作流。
- 设计结构化学习者模型与跨会话长期记忆。
- 让 Agent 根据学习状态改变下一步行为，而不是只在 Prompt 中声称“个性化”。
- 形成稳定 CLI 演示、量化实验和面试材料。

### 2.6 明确不做

- 前端和 FastAPI。
- Multi-Agent。
- 覆盖所有学科。
- 模型训练或微调。
- 自动抓取大量版权不明教材。
- 复杂排课、社交、支付和教师管理。
- 用知识图谱数据库替代第一版 PostgreSQL 概念关系表。
- 使用 pgvector、FAISS 或其他系统替代 Milvus 主向量库。
- 用“把全部聊天历史塞进 Prompt”冒充记忆系统。

---

## 3. 核心用户故事

### 3.1 建立学习目标

用户：

```text
我会 Python 基础，想在两周内学会 LangGraph，每天一小时。
```

系统应得到结构化目标：

```json
{
  "topic": "LangGraph",
  "current_level": "python_basics",
  "target_level": "build_a_small_agent",
  "deadline": "two_weeks",
  "daily_minutes": 60
}
```

### 3.2 生成可执行计划

Agent 将目标拆成具有依赖顺序的知识点，例如：

```text
State → Node → Edge → Conditional Routing → Checkpoint → Interrupt
```

计划必须关联概念、顺序、预计时长和完成条件，不能只生成一段自然语言建议。

### 3.3 有依据的教学

Agent 从教材中检索相关内容，生成适合当前水平的解释，并保留 `chunk_id` 引用。没有可靠材料时应说明不足，不能将模型参数知识伪装成教材来源。

### 3.4 苏格拉底式提问

用户选择引导模式时，Agent优先通过逐步问题帮助用户推理，而不是立刻给完整答案。

### 3.5 测验与诊断

Agent不仅判断对错，还要区分：

- 完全不了解。
- 记住定义但不会应用。
- 概念混淆。
- 推理过程正确但表达不完整。
- 已经掌握。

### 3.6 跨会话连续学习

用户第二天使用新的 `thread_id`继续学习时，系统应知道：

- 当前学习目标。
- 已完成概念。
- 哪些概念掌握较弱。
- 最近出现的误解。
- 到期复习任务。

### 3.7 记忆更新

如果用户最初每天可以学习一小时，后来改为三十分钟，旧偏好需要失效，后续计划使用新值，并保留变更来源。

---

## 4. 公开数据与评测集

数据角色必须分开：

```text
教材语料：产品真正检索和教学的知识来源
检索 Benchmark：评测 Retriever 的标准查询、语料和 qrels
产品评测集：评测 StudyPilot 的教学、引用、工作流和记忆
```

### 4.1 主教材候选：UltraTextbooks-2.0

- 数据集：`Locutusque/UltraTextbooks-2.0`
- 页面：<https://huggingface.co/datasets/Locutusque/UltraTextbooks-2.0>
- 当前数据卡标注：CC BY-SA 4.0。
- 当前数据卡描述约 322 万条、6.14 GB，包含机器学习、数学和编程内容。
- 内容混合人工与合成文本，必须抽样质检。

第一版不下载完整数据集。目标是筛选 3,000～5,000 条高质量、主题明确的记录，建立可重复的样本清单。

筛选原则：

- 主题属于 Python、ML、RAG 或 Agent 开发。
- 文本不是目录、广告或明显残缺片段。
- 语言和格式适合分块。
- 保留 `source` 和原始 row 标识。
- 不把合成内容默认视为正确，必须人工抽查。

### 4.2 检索 Benchmark：T2Retrieval

- 数据集：`mteb/T2Retrieval`
- 页面：<https://huggingface.co/datasets/mteb/T2Retrieval>
- 当前数据卡标注：Apache-2.0。
- 中文 Passage Retrieval，提供 corpus、queries 和 qrels。

它只用于验证检索实现，不能直接代表 StudyPilot 教材效果。初期可抽取约 1,000 个 query 进行本地实验，最终配置再扩大。

### 4.3 产品评测集

从实际纳入知识库的教材中人工制作 50～100 条案例：

```text
case_id
learning_goal
learner_level
question
expected_document_ids
expected_chunk_ids
answer_key_points
forbidden_claims
expected_action
```

`expected_action`可包括：

- `teach`
- `ask_clarification`
- `quiz`
- `remediate`
- `advance`
- `refuse`

### 4.4 暂不使用的数据

CMRC2018 可作为中文阅读理解补充，但当前 Hugging Face 数据卡的许可证信息不够明确，因此不作为第一版默认依赖。只有完成来源和许可证核验后再加入。

### 4.5 数据纪律

- 固定 dataset revision。
- 原始数据只读。
- 保存来源、许可证、下载时间和 checksum。
- 训练/开发、验证、最终测试严格分开。
- 不使用最终测试集调参。
- 每个实验保存数据版本和样本清单。

---

## 5. 总体架构

```text
                              CLI
                               │
                               ▼
                     LangGraph Learning Agent
        ┌──────────────────────┼──────────────────────┐
        │                      │                      │
        ▼                      ▼                      ▼
  Knowledge RAG         Learner Model          Tracing / Evals
        │                      │                      │
   ┌────┴────┐            ┌────┴────┐                 │
   ▼         ▼            ▼         ▼                 ▼
PostgreSQL  Milvus     PostgreSQL  Milvus          PostgreSQL
教材事实    教材向量    学习状态    经历向量         运行与评测
   ▲         │            ▲         │
   └── ID ───┘            └── ID ───┘

LangGraph Checkpoint ─────────────────────────────► PostgreSQL
```

不变约束：

1. PostgreSQL 是事实源。
2. Milvus 是可重建的语义索引。
3. Milvus 返回 ID，权威文本、状态和权限由 PostgreSQL确定。
4. `thread_id`表示一次会话，`user_id`表示学习者，不能混用。
5. 学习掌握度等核心状态使用结构化表，不只存在自然语言记忆里。

---

## 6. 技术栈

- Python 3.12；如果依赖兼容性要求，可固定 3.11 并记录原因。
- `uv`：依赖与锁文件。
- LangGraph：学习工作流、条件路由、中断和恢复。
- PostgreSQL：事实、事务、Checkpoint、学习状态、轨迹和评测。
- Milvus Standalone：知识和学习经历向量索引。
- PyMilvus：Milvus SDK。
- Psycopg 3、SQLAlchemy 2.x、Alembic。
- Pydantic：配置、领域模型、LLM 结构化输出。
- Typer：CLI。
- Hugging Face Datasets：公开数据加载。
- Python BM25 实现：建立可理解的词法基线。
- pytest、Ruff、mypy 或 pyright。
- Docker Compose：本地 PostgreSQL 和 Milvus。

第一版使用同步 Python，避免同时学习异步数据库和并发运行时。

---

## 7. PostgreSQL 与 Milvus 分工

| 数据 | PostgreSQL | Milvus |
|---|---|---|
| 教材来源、许可证和版本 | 权威保存 | 不保存 |
| Chunk 原文和 offset | 权威保存 | 可选冗余 |
| Chunk embedding | 不作为主检索 | 保存并检索 |
| 用户、目标和计划 | 保存 | 不保存 |
| 概念掌握度 | 保存 | 不保存 |
| 测验与答题记录 | 保存 | 不保存 |
| 误解、学习事件原文 | 权威保存 | 建立语义索引 |
| LangGraph Checkpoint | 保存 | 不保存 |
| 运行轨迹和评测 | 保存 | 不保存 |

### 7.1 双库写入

```text
PostgreSQL 写事实，index_status=pending
→ 生成 embedding
→ Milvus 幂等 upsert
→ PostgreSQL 更新 indexed
→ 失败更新 failed，并允许 CLI 重试
```

读取时：

```text
Milvus 返回 chunk_id / memory_id
→ PostgreSQL 批量读取
→ 校验 user_id、状态、有效期和权限
→ 返回 Agent
```

第一版使用显式状态和重试命令。只有实际证明需要时，后续才引入 Outbox Pattern。

---

## 8. 核心数据模型

以下为逻辑模型，具体字段调整必须记录 ADR。

### 8.1 用户 `users`

```text
user_id
display_name
preferred_language
timezone
created_at
updated_at
```

### 8.2 学习目标 `learning_goals`

```text
goal_id
user_id
topic
current_level
target_level
deadline
daily_minutes
status              active / completed / paused / abandoned
source_thread_id
created_at
updated_at
```

### 8.3 概念目录 `concepts`

```text
concept_id
canonical_name
description
domain
difficulty
status
created_at
updated_at
```

### 8.4 概念依赖 `concept_edges`

```text
parent_concept_id
child_concept_id
relation_type       prerequisite / related / part_of
weight
```

第一版只使用 PostgreSQL 邻接关系，不增加图数据库。

### 8.5 学习计划 `study_plans` 与 `study_plan_items`

计划保存版本、生成依据和状态；每个 item 关联概念、顺序、预计时间、完成条件和当前状态。

### 8.6 掌握度 `mastery_records`

```text
user_id
concept_id
mastery_score       0 到 1
confidence          当前分数可信程度
evidence_count
correct_count
incorrect_count
last_practiced_at
next_review_at
version
updated_at
```

掌握度更新必须由确定性函数完成。LLM负责提供结构化诊断信号，不能直接任意写一个最终分数。

### 8.7 学习会话 `learning_sessions`

```text
session_id
user_id
thread_id
goal_id
started_at
ended_at
summary
status
```

### 8.8 测验 `quiz_items` 与 `quiz_attempts`

题目保存来源 Chunk、目标概念、参考答案、评分规则和版本。Attempt 保存用户回答、结构化评分、诊断、耗时与模型版本。

### 8.9 误解 `misconception_records`

```text
misconception_id
user_id
concept_id
statement
diagnosis
source_attempt_id
status              active / corrected / uncertain
confidence
first_seen_at
last_seen_at
corrected_at
index_status
```

### 8.10 长期记忆 `memory_records`

保存不适合放入掌握度表的用户偏好、稳定事实和学习事件摘要：

```text
memory_id
user_id
memory_type         preference / profile / event / session_summary
content
source_thread_id
source_message_id
confidence
importance
status              active / superseded / expired / deleted
superseded_by
valid_from
valid_until
index_status
created_at
updated_at
```

### 8.11 Agent 与评测

- `agent_runs`
- `agent_steps`
- `eval_runs`
- `eval_results`

保存 Graph、Prompt、模型、embedding、检索配置、节点耗时、Token、结果和错误。

---

## 9. Milvus Collection

### 9.1 `knowledge_chunk_vectors`

```text
chunk_id             主键
document_id
domain
source_type
embedding
```

### 9.2 `learning_memory_vectors`

```text
memory_id            主键
user_id              必须用于过滤
memory_type
embedding
```

### 9.3 `misconception_vectors`（后续可选）

第一版可以将误解作为 memory type 放入统一学习记忆 collection。只有评测证明分开有价值时才创建独立 collection。

索引要求：

- embedding 模型、维度、距离类型和索引参数进入配置。
- 不同 embedding 空间不能混用。
- 小数据先验证 ID 和准确性，再优化近似索引。
- PostgreSQL删除后必须同步删除 Milvus；即使同步延迟，读取过滤仍应生效。

---

## 10. RAG 设计

### 10.1 摄取流程

```text
加载固定数据 revision
→ 主题筛选和质量过滤
→ PostgreSQL保存文档事实
→ 分块并保留 offset
→ PostgreSQL保存 Chunk
→ 生成 embedding
→ Milvus upsert
→ 更新 index_status
→ 随机检查原文、ID和向量对应关系
```

### 10.2 检索流程

```text
学习问题 / 当前概念
→ 查询规范化
→ BM25 召回
→ Milvus Dense 召回
→ RRF 融合
→ 可选 Reranker
→ PostgreSQL 回查权威文本
→ 过滤失效来源
→ 构造有引用的教学上下文
```

### 10.3 基线顺序

1. BM25。
2. Dense Retrieval。
3. Hybrid Retrieval。
4. Hybrid + Reranker，可选。

先完成 `query → top-k chunks`，再接 LLM 教学。

### 10.4 检索指标

- Recall@1/3/5/10。
- MRR@10。
- nDCG@10。
- P50/P95 延迟。
- 索引构建时间。

### 10.5 教学生成约束

模型输出包含：

```json
{
  "teaching_response": "...",
  "citations": ["chunk-id"],
  "key_concepts": ["..."],
  "check_question": "...",
  "status": "grounded"
}
```

- 教材事实必须有引用。
- 解释难度必须参考学习者状态。
- 证据不足时返回 `insufficient_evidence`。
- 上下文长度和引用数量受配置限制。
- 所有结构化输出通过 Pydantic 校验。

---

## 11. LangGraph 学习工作流

### 11.1 State

```python
class LearningState(TypedDict, total=False):
    messages: list
    user_id: str
    thread_id: str
    run_id: str
    intent: str
    active_goal_id: str | None
    current_concept_id: str | None
    learner_context: dict
    due_reviews: list[dict]
    query: str
    retrieved_evidence: list[dict]
    teaching_strategy: str
    teaching_response: str | None
    quiz_item: dict | None
    learner_answer: str | None
    assessment: dict | None
    misconception: dict | None
    next_action: str | None
    attempts: int
    error: str | None
```

State优先保存稳定 ID 和原始结构，不只保存展示文本。

### 11.2 意图

- `create_goal`
- `create_plan`
- `learn_concept`
- `ask_question`
- `take_quiz`
- `review_due`
- `show_progress`

### 11.3 节点

```text
route_intent
load_learner_context
select_goal
select_concept
assess_prior_knowledge
retrieve_material
analyze_evidence
judge_evidence
review_judgment
choose_teaching_strategy
teach_concept
generate_check_question
wait_for_answer
evaluate_answer
diagnose_gap
update_mastery
save_learning_memory
schedule_review
show_progress
```

每个节点只负责一件事，并具有独立测试。

### 11.4 最小教学图

```text
START
  ↓
route_intent
  ↓
load_learner_context
  ↓
select_concept
  ↓
retrieve_material
  ↓
analyze_evidence
  ↓
judge_evidence
  ↓
review_judgment
  ├── 需修正且未超限 → revise_judgment → review_judgment
  ├── Judge 选择继续检索 → retrieve_material
  ├── Judge 选择拒答或来源冲突 → END
  └── Judge 选择回答
        ↓
choose_teaching_strategy
  ↓
teach_concept
  ↓
generate_check_question
  ↓
interrupt: wait_for_answer
  ↓
evaluate_answer
  ↓
diagnose_gap
  ├── 未掌握 → remediate → 再次检查（有界）
  └── 已掌握 → update_mastery
                    ↓
              schedule_review
                    ↓
                   END
```

证据是否足够由 Evidence Judge Agent 进行语义判断，Consistency Critic 负责检查范围扩张和
结论矛盾；程序只执行 Agent 动作并限制检索、裁决修正和补救循环次数。

### 11.5 Checkpoint

- 使用 PostgreSQL Checkpointer。
- 初始化/迁移按实际安装版本的官方 API 执行。
- 测试 CLI 进程结束后从提问处恢复。
- Checkpoint 表是 LangGraph内部表，业务代码不得直接修改。

---

## 12. 学习者模型与记忆系统

### 12.1 三层记忆

1. 工作记忆：当前 LangGraph State。
2. 会话记忆：同一 `thread_id` 的消息和 Checkpoint。
3. 长期记忆：跨 thread 的目标、偏好、学习事件和误解。

结构化掌握度不是普通自然语言记忆，它是独立业务状态。

### 12.2 记忆写入

```text
对话或答题事件
→ 提取候选信息
→ 判断是否与学习相关且允许保存
→ 区分 mastery / misconception / preference / event
→ 去重和冲突检查
→ PostgreSQL事务写入
→ Milvus索引需要语义检索的内容
→ 更新 index_status
```

第一版允许保存：

- 明确学习目标与时间偏好。
- 明确表达的讲解偏好。
- 学习会话摘要。
- 可复现的知识误解。

不允许静默保存：

- 第三人的信息。
- 模型推测的身份或能力。
- 与学习无关的敏感内容。
- 没有来源的“用户事实”。

### 12.3 掌握度更新

建议使用可解释的确定性更新规则作为第一版：

```text
旧分数
+ 回答正确性信号
+ 是否需要提示
+ 问题难度
+ 近期重复证据
→ 新分数与 confidence
```

更新函数必须有单元测试和边界值测试。后续可以比较不同规则，但不在第一版引入复杂教育测量模型。

### 12.4 记忆读取

```text
当前意图与概念
→ 先读取 PostgreSQL 结构化目标和掌握度
→ 必要时 Milvus 按 user_id 召回相关经历或误解
→ PostgreSQL过滤 active、有效期和权限
→ 只注入少量高相关记忆
```

### 12.5 更新、过期和删除

- 新偏好可替代旧偏好。
- 纠正后的 misconception 标记 `corrected`，不直接物理消失。
- 用户可以列出、删除学习记忆。
- 删除后 Milvus 不得继续返回有效内容。
- 跨用户泄漏率必须为 0。

---

## 13. 学习计划与复习

### 13.1 计划生成

计划生成输入：

- 学习目标。
- 截止日期和每日时间。
- 已掌握概念。
- 概念依赖。
- 教材覆盖情况。

LLM提出计划草案，确定性代码验证：

- 前置概念顺序。
- 总时间不超过预算。
- 概念 ID 存在。
- 每项有完成条件。

### 13.2 复习调度

第一版使用简单可解释规则：

- 掌握低：较快复习。
- 掌握中：短期复习。
- 掌握高：延长间隔。
- 再次错误：缩短间隔。

暂时不声称实现完整 FSRS 或认知科学最优算法。后续如实现，必须有单独 ADR 和实验。

---

## 14. 评测体系

### 14.1 检索

- T2Retrieval：Recall@K、MRR@10、nDCG@10。
- 产品知识库：人工案例的 evidence Recall@K。

### 14.2 教学回答

- 答案关键点覆盖。
- Faithfulness / groundedness。
- 引用准确率与覆盖率。
- 难度匹配。
- 证据不足拒答准确率。

### 14.3 题目质量

- 是否能由引用材料回答。
- 是否对应目标概念。
- 参考答案是否正确。
- 难度标签是否合理。
- 是否泄漏答案。

### 14.4 评估与诊断

- 明确对错题的确定性准确率。
- 关键点评分一致性。
- misconception 分类准确率。
- 相同输入的稳定性。

### 14.5 记忆

- 相关记忆 Recall@K。
- 新事实替代旧事实准确率。
- 时间信息正确率。
- 应拒答时拒答准确率。
- 跨用户泄漏率。

### 14.6 完整工作流

- 正确路由率。
- 任务完成率。
- 平均节点数。
- 无界循环发生次数，必须为 0。
- P50/P95 延迟。
- Token 与估算成本。

LLM-as-a-Judge 不能作为唯一指标；必须结合确定性检查、标准答案和人工抽检。

---

## 15. CLI 目标

按阶段逐步加入：

```bash
# 基础设施
studypilot health
studypilot db migrate

# 数据和索引
studypilot dataset inspect
studypilot dataset sample
studypilot ingest textbooks
studypilot index knowledge
studypilot index retry

# 检索和教学
studypilot retrieve "What is LangGraph state?" --top-k 5
studypilot goal create --user-id u1
studypilot learn --user-id u1 --thread-id t1
studypilot resume --user-id u1 --thread-id t1
studypilot progress --user-id u1

# 记忆
studypilot memory list --user-id u1
studypilot memory search --user-id u1 "checkpoint misconception"
studypilot memory delete --user-id u1 --memory-id <id>

# 评测
studypilot eval retrieval --config configs/retrieval/hybrid.yaml
studypilot eval tutor --config configs/tutor/default.yaml
studypilot eval memory --config configs/memory/default.yaml
studypilot eval report --run-id <id>
```

不允许在阶段 0 创建全部空壳命令。

---

## 16. 推荐目录

```text
.
├── README.md
├── pyproject.toml
├── uv.lock
├── compose.yaml
├── .env.example
├── Makefile
├── migrations/
├── configs/
│   ├── retrieval/
│   ├── tutor/
│   └── memory/
├── data/
│   ├── raw/                  # gitignore
│   ├── processed/            # gitignore
│   └── samples/
├── docs/
│   ├── adr/
│   ├── stages/
│   ├── data_report.md
│   ├── architecture.md
│   └── interview_notes.md
├── src/studypilot/
│   ├── cli.py
│   ├── config.py
│   ├── db/
│   ├── datasets/
│   ├── ingestion/
│   ├── retrieval/
│   ├── rag/
│   ├── agent/
│   ├── learner/
│   ├── memory/
│   ├── tracing/
│   └── evals/
└── tests/
    ├── unit/
    ├── integration/
    └── fixtures/
```

---

## 17. 分阶段实施

## 阶段 0：项目骨架和基础设施

### 目标

建立可重复的 Python、PostgreSQL、Milvus 和 CLI 环境，不实现 RAG、LangGraph 或学习业务。

### 内容

- 初始化 `src` 项目和 `uv` 锁文件。
- 配置 pytest、Ruff 和一种静态类型检查。
- `.env.example`与 Pydantic 配置。
- Docker Compose 启动 PostgreSQL 与 Milvus Standalone。
- SQLAlchemy、Alembic基础配置。
- `studypilot health`检查 PostgreSQL 和 Milvus。
- Makefile或统一命令入口。

### 测试

- 配置成功和缺失路径。
- 两个基础设施健康检查的成功和失败路径。
- 连接信息不进入日志。
- Compose 配置可解析。

### 验收

- 新环境可以按 README 启动。
- 一条命令运行测试、lint和类型检查。
- 一条命令启动/停止基础设施。
- 不存在后续业务模块空壳。
- 生成 `docs/stages/00-scaffold.md`。

### 本阶段禁止

- 下载教材。
- 创建学习业务表。
- 实现检索、LangGraph或记忆。

---

## 阶段 1：教材数据理解与小样本

### 目标

获得一个经过分析和质检的小型教材语料，不调用 LLM，不接 Milvus。

### 内容

- 固定 UltraTextbooks revision。
- 流式读取，避免下载完整 6GB 数据。
- 按主题筛选候选数据。
- 生成 3,000～5,000 条样本清单。
- 统计来源、长度、主题和质量问题。
- 人工抽检至少 100 条并记录规则。
- 建立文档与 Chunk 表迁移。
- 分块并保留 offset、source、hash。

### 测试

- Loader和筛选器。
- 稳定 ID。
- Chunk边界与原文还原。
- 重复导入幂等。
- 数据版本记录。

### 验收

- `docs/data_report.md`。
- 样本清单可复现。
- 能通过 document ID 打印来源、原文和 chunks。
- 记录至少 10 类质量问题或拒绝原因。
- 生成 `docs/stages/01-data.md`。

### 本阶段禁止

- Embedding和Milvus索引。
- LLM教学。
- LangGraph和记忆。

---

## 阶段 2：可评测检索

### 目标

理解并比较 BM25、Dense 和 Hybrid Retrieval。

### 内容

- Python BM25基线。
- embedding批处理、缓存和版本记录。
- Milvus知识 collection和幂等索引。
- Dense Retrieval。
- RRF Hybrid Retrieval。
- PostgreSQL权威文本回查。
- T2Retrieval子集评测。
- 产品知识库人工 evidence cases。

### 测试

- BM25排序固定样例。
- RRF手算样例。
- Milvus ID与PostgreSQL文本一致。
- 无效文档过滤。
- 重复索引幂等。
- schema/维度错误快速失败。

### 验收

- BM25、Dense、Hybrid的Recall@K、MRR、nDCG和延迟报告。
- 至少分析20个检索案例和5个失败案例。
- 能解释每种检索的优势和失败原因。
- 生成 `docs/stages/02-retrieval.md`。

### 本阶段禁止

- 教学生成。
- LangGraph和长期记忆。

---

## 阶段 3：有引用且具备时效评估的 Agentic RAG

### 目标

让独立 RAG 子 Agent 基于教材生成可核验回答，并用 LangGraph 显式实现证据评估、
时效评估、有界改写、引用校验和拒答。此阶段不实现上层 Learning Agent。

### 内容

- 可替换模型客户端和测试 Fake。
- Prompt版本化。
- 阿里云百炼千问 OpenAI-compatible 接入，默认固定模型快照。
- 结构化模型输出和最终 RAG 输出。
- 检索固定为 Hybrid+Reranker Top-5。
- 最多两次检索（一次查询改写）和两次回答生成（一次引用修复）。
- 引用验证。
- 证据不足拒答。
- 面向静态教材的时效适用性、正文明确版本和冲突评估；不推测缺失的发布日期。
- 第一版只使用本地教材；需要最新或特定版本但证据无法验证时拒答，不使用 Web fallback。
- 回答质量、引用和拒答评测。

### 基线

- 无RAG直接回答。
- BM25 RAG。
- Dense RAG。
- Hybrid RAG。

### 测试

- 引用必须真实存在。
- Prompt只包含允许的Chunk。
- 结构化输出错误处理。
- 无证据不进入正常教学路径。
- 当前或版本问题无法由教材正文核验、或者证据冲突时，走有界改写或拒答。
- 非法引用只允许修复一次，仍失败则不输出回答。
- Fake LLM下测试不产生费用。

### 验收

- CLI可生成“回答＋引用＋时效状态”，也可输出结构化拒答。
- 输出groundedness、引用准确率、关键点覆盖、时效判断与延迟。
- 至少分析5个幻觉或题目质量失败案例。
- 生成 `docs/stages/03-agentic-rag.md`。

---

## 阶段 4：LangGraph学习闭环

### 目标

将已验证模块组合成显式、可恢复的“教—问—评—补救”工作流。

### 内容

- LearningState、单一职责节点和条件边。
- 教学意图路由。
- 有界检索改写。
- 教学策略选择。
- interrupt等待用户回答。
- 结构化评分和误解诊断。
- 有界补救循环。
- PostgreSQL Checkpointer。
- agent_runs和agent_steps。

### 测试

- 节点与所有路由分支。
- 最大循环次数。
- 中断和进程重启恢复。
- 不同thread隔离。
- 已完成非幂等步骤不重复执行。

### 验收

- 演示：教学→提问→退出→恢复→评分→补救/进入下一步。
- 运行轨迹能够解释每个决策。
- 与单次Tutor RAG比较收益、延迟和Token代价。
- 生成 `docs/stages/04-langgraph.md`。

### 本阶段禁止

- 自动长期记忆。
- Multi-Agent。

---

## 阶段 5：学习者模型与长期记忆

### 目标

实现跨会话个性化，以及可解释的掌握度、误解和复习状态。

### 实现顺序

1. users、goals、concepts和mastery结构化表。
2. 手工创建学习目标和计划。
3. 确定性掌握度更新函数。
4. 误解记录和状态变化。
5. 长期记忆手工写入/读取。
6. Milvus学习记忆检索。
7. Agent读取学习者上下文。
8. 自动候选记忆提取。
9. 记忆更新、删除和索引重试。

### 测试

- 相同user跨thread读取。
- 不同user完全隔离。
- 掌握度函数边界。
- 新偏好替代旧偏好。
- misconception纠正流程。
- 过期/删除内容不能注入。
- Milvus残留向量被PostgreSQL过滤。
- PostgreSQL成功、Milvus失败后幂等重试。
- “我的朋友不会Python”不能写成用户能力。

### 验收

- CLI查看目标、计划、掌握度、误解和记忆。
- 新会话根据旧掌握度改变教学策略。
- 展示一个偏好更新和一个误解纠正案例。
- 无记忆、全部历史、结构化记忆三种方案有对比。
- 跨用户泄漏率为0。
- 生成 `docs/stages/05-memory.md`。

---

## 阶段 6：计划、复习、可靠性与最终包装

### 目标

完成最小规划与复习能力，冻结主要功能并形成可复现项目。

### 内容

- 学习目标解析与计划草案。
- 确定性计划校验。
- 简单复习调度。
- 双库失败恢复。
- 端到端测试。
- 固定最终数据、模型和Prompt版本。
- 一键演示。
- README、ADR、架构图和面试笔记。

### 最终实验

- BM25 vs Dense vs Hybrid。
- 无RAG vs Tutor RAG。
- 单次RAG vs LangGraph学习闭环。
- 无记忆 vs 全历史 vs 结构化记忆。
- Milvus正常 vs 暂时不可用。

### 验收

- 新环境可复现核心实验。
- 默认测试不调用付费模型。
- 真模型评测有独立命令和费用提示。
- 3分钟CLI演示稳定。
- 最终报告包含指标、失败案例和限制。
- 项目作者可以独立解释核心代码。
- 生成 `docs/stages/06-final.md`和`docs/interview_notes.md`。

---

## 18. 测试策略

### 单元测试

- 数据筛选、分块和ID。
- BM25、RRF、过滤和排序。
- 掌握度更新和复习规则。
- LangGraph节点和路由。
- 记忆去重、冲突、过期和删除。

### 集成测试

- PostgreSQL repositories和迁移。
- Milvus upsert/search/delete。
- 双库ID一致性。
- LangGraph PostgreSQL Checkpoint。
- 双写失败和重试。

### 端到端测试

- 创建目标。
- 教学和引用。
- 提问与评分。
- 中断恢复。
- 补救教学。
- 跨会话个性化。
- 证据不足拒答。

测试约束：

- 默认不调用付费模型。
- 使用Fake LLM测试确定性逻辑。
- 真模型评测显式运行并保存配置。
- 测试只使用小型fixtures。

---

## 19. 配置与可复现性

```yaml
dataset:
  name: Locutusque/UltraTextbooks-2.0
  revision: pinned_revision
  sample_manifest: data/samples/textbook_manifest.jsonl

chunking:
  strategy: paragraph_aware
  max_tokens: 350
  overlap_tokens: 50

embedding:
  provider: configured_provider
  model: pinned_model
  dimensions: explicit_dimensions

retrieval:
  bm25_top_k: 20
  dense_top_k: 20
  fusion: rrf
  rrf_k: 60
  final_top_k: 5

agent:
  max_retrieval_attempts: 2
  max_remediation_attempts: 2
  prompt_version: v1
```

每次评测保存完整配置快照，不能只保存配置文件路径。

---

## 20. 安全和隐私

- 密钥和连接密码不进入Git或日志。
- 长期记忆在Milvus搜索和PostgreSQL读取阶段都按user_id校验。
- 用户可以查看和删除自己的记忆。
- 不从第三人称内容或模型猜测中保存用户事实。
- 记录教材来源和许可证。
- 合成教材内容不能被默认视为权威事实。
- StudyPilot明确是学习辅助工具，不声称替代正式课程或教师。

---

## 21. ADR清单

至少记录：

1. 为什么MVP聚焦AI/编程学习。
2. 为什么教材、Retriever Benchmark和产品评测集分开。
3. 为什么只抽样UltraTextbooks。
4. 为什么选择Milvus。
5. 为什么PostgreSQL是事实源。
6. 为什么BM25、Dense和Hybrid分别评测。
7. 为什么使用单Agent显式工作流。
8. Checkpoint、掌握度和长期记忆的区别。
9. 为什么掌握度由确定性代码更新。
10. 为什么双库一致性先用状态和重试。

---

## 22. Codex实施约束

Codex必须：

- 修改前检查仓库和未提交改动。
- 一次只做当前阶段。
- 不建立未来模块空壳。
- 数据库变更使用Alembic。
- 外部调用有超时、错误和测试替身。
- 双库写入可重试且幂等。
- LLM结构化输出必须校验。
- Prompt版本化。
- 运行测试、lint和类型检查。
- 阶段报告列出失败和限制。
- 解释作者需要亲自掌握的代码。

Codex不得擅自：

- 开发前端或FastAPI。
- 换掉Milvus。
- 改成Multi-Agent。
- 引入Redis、Kafka、Celery、Kubernetes或图数据库。
- 下载整个UltraTextbooks数据集。
- 用测试集调参。
- 用LLM Judge作为唯一指标。
- 隐藏失败样例。
- 让LLM直接决定最终掌握度。

---

## 23. Definition of Done

- 有经过质检、可复现的小型教材语料。
- BM25、Dense、Hybrid有定量对比。
- Tutor RAG回答有引用并支持拒答。
- LangGraph包含条件路由、有界循环和interrupt/resume。
- PostgreSQL Checkpoint可跨进程恢复。
- Agent完成教、问、评、诊断、更新状态闭环。
- 掌握度与误解有结构化、可解释状态。
- 长期记忆支持来源、更新、过期和删除。
- Milvus是可重建索引，PostgreSQL是事实源。
- 双库部分失败可恢复。
- 跨用户记忆泄漏率为0。
- 有质量、延迟、Token和成本指标。
- 至少分析5个失败案例。
- README可复现Demo。
- 3分钟CLI演示稳定。
- 项目作者能独立解释架构与核心实现。

---

## 24. 面试重点问题

- 为什么它是Agent，而不是教材聊天机器人？
- 学习闭环中哪些决策由LLM做，哪些由确定性代码做？
- 怎样判断用户真正掌握而不只是答对一次？
- 为什么掌握度、误解和自然语言记忆要分开？
- 为什么使用LangGraph？中断和有界循环解决了什么？
- BM25、Dense和Hybrid各自失败在哪里？
- 如何保证生成题目可以由教材回答？
- 为什么Milvus不是事实源？
- PostgreSQL成功但Milvus失败时怎么办？
- 如何防止学习记忆跨用户泄漏？
- 用户偏好改变时怎样更新历史记忆？
- 如何证明个性化确实改变了Agent行为？
- 如何评测教学质量，而不是只评测回答流畅度？
- 数据扩大100倍后瓶颈在哪里？

---

## 25. 当前第一步

现在只执行阶段0。交给Codex：

```text
请完整阅读 outputs/STUDYPILOT_PROJECT_BLUEPRINT.md，只实施“阶段0：项目骨架和基础设施”。
不要下载教材，不要创建学习业务表，不要实现RAG、LangGraph、Checkpoint或长期记忆。
开始前检查当前目录和Git状态并给出实施计划。完成后运行阶段0全部测试、lint、
类型检查和验收命令，生成docs/stages/00-scaffold.md。最后向我逐项解释Python项目结构、
配置层、PostgreSQL、Milvus、Alembic和CLI健康检查的职责，并列出我应亲自阅读的核心文件。
```
