# 阶段 3：有引用且具备时效评估的 Agentic RAG

## 目标与边界

本阶段交付一个可独立调用的教材 RAG 子 Agent。它负责检索、证据评估、时效评估、
有限次数的检索修正、回答生成、引用校验和证据不足拒答。它不保存对话状态，也不包含
上层 Learning Agent、学习者模型、Checkpoint、长期记忆或 Web 检索。

第一版模型供应商为阿里云百炼，使用 OpenAI-compatible Chat Completions 接口。默认模型
固定为 `qwen3.7-plus-2026-05-26`，关闭 thinking，并要求每个模型节点返回严格 JSON
Schema。模型客户端通过小型协议隔离，单元测试使用 Fake，不产生 API 费用。

## 工具契约

Agent 只有一个知识工具 `SearchTextbookKnowledgeTool`。输入为查询文本和可选学科过滤，
输出最多五条结构化证据。工具内部固定复用阶段 2 的检索漏斗：

```text
Dense Top-20 + Milvus BM25 Top-20
              ↓
          RRF Top-10
              ↓
   BGE reranker Top-5
              ↓
 PostgreSQL 回填权威原文与来源元数据
```

Milvus 只负责候选召回与排序；PostgreSQL 保存完整文档、Chunk 原文、结构路径和数据集来源。
送给模型的证据别名是请求内的 `C1` 至 `C5`，最终引用再映射为真实 `chunk_id`，因此模型
不能自行编造数据库标识。

## 工作流

```text
问题
  → 时效需求分类
  → Hybrid+Reranker 检索
  → Evidence Analyst Agent：拆解明确问题并逐项分析证据
  → Evidence Judge Agent：自主选择回答、继续检索、拒答或来源冲突
  → Consistency Critic：检查范围扩张和结论—理由矛盾
      ├─ 需修正且尚未修正 → Judge 重新裁决一次
      ├─ 继续检索 → Judge 提供完整检索句 → 再检索
      ├─ 拒答/冲突 → 结构化结束
      └─ 回答 → 时效/版本评估
                    ├─ Temporal Agent 请求一次定向检索 → 再检索
                    ├─ 时效不足/冲突 → 结构化拒答
                    └─ 可用 → 生成回答 → 引用校验
                                             ├─ 失败一次 → 重新生成
                                             └─ 再失败 → 失败，不泄露草稿
```

检索最多两次，Judge 裁决最多修正一次，回答最多生成两次。Evidence Judge 而不是 Python
规则负责证据是否足以回答的语义判断，并在拒答时选择 `no_results`、
`insufficient_relevance` 或 `insufficient_coverage`，必要时自主给出下一次检索查询；Temporal Agent
负责时效适用性和时效检索判断。程序只执行 Agent 动作，并验证检索预算、证据别名、查询
长度和引用等机械契约；问题范围是否被扩大由 Critic 判断，程序不要求 Agent 的问题片段必须
逐字匹配。Critic 第二次仍判定矛盾时返回显式
`INVALID_MODEL_OUTPUT`，不会把失败伪装成证据不足。

## 时效语义

时效需求分为与时间无关、低敏感、高敏感、版本特定和日期特定。输出状态为：

- `not_applicable`：问题本质上不依赖时间。
- `valid`：证据日期或版本满足问题要求。
- `unknown_acceptable`：时效信息未知，但对低风险回答仍可接受，回答中必须说明限制。
- `insufficient`：无法证明证据满足所需日期或版本，拒答。
- `conflicting`：证据之间存在影响结论的时间或版本冲突，拒答。

UltraTextbooks 当前只可靠记录数据集 revision 和下载时间，用于复现语料批次；系统不保存
没有可靠来源的逐文档发布时间、更新时间或软件版本，也绝不把下载时间当作内容新鲜度。
第一版没有 Web fallback，因此“截至今天”“最新版 API”等问题只有在教材正文明确给出所需
日期或版本时才能通过，否则 Temporal Agent 最多发起一次补充教材检索，仍无法核验时拒答。
MobileNet V2、ResNet-50 等固定算法或架构名称
本身不构成时效版本要求；问题答案不随日期变化时使用 `not_applicable`，只有来源新旧可能
轻微影响实践或建议时才使用 `low`。Temporal Agent 若在可回答的终止状态中附带搜索建议，
系统只把它记录为审计信息，不执行也不覆盖 Agent 的最终时效判断。

## 输出与失败契约

成功输出包含回答、引用列表、时效状态、时效说明、实际查询和尝试次数。回答正文中的每个
`[C#]` 必须：

1. 出现在模型声明的引用列表中；
2. 属于证据评估选中的 Chunk；
3. 在时效评估中可用；
4. 能映射为检索结果中的真实 Chunk。

任何条件不成立都会触发一次回答修复；再次失败时返回 `INVALID_CITATION`，不把未验证回答
交给用户。证据不足的具体错误码由 Evidence Judge 的结构化拒答原因映射；检索不可用和
模型结构化输出错误也有独立错误码，程序不根据证据数量猜测语义拒答原因。

普通 RAG 请求默认不返回内部轨迹。评测请求会显式开启 `decision_trace`，只记录 Analyst 的
支持状态、Judge 的动作、Critic 的通过/修正结论、Temporal Agent 的状态、证据编号和必要的
搜索查询；模型生成的自由文本理由不会写入轨迹，也不保存或暴露隐藏思维过程。这使真实模型
失败可以定位到具体 Agent 和轮次。

## 配置与运行

`.env` 中配置真实密钥（该文件不得提交）：

```dotenv
DASHSCOPE_API_KEY=...
STUDYPILOT_LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
STUDYPILOT_LLM_MODEL=qwen3.7-plus-2026-05-26
STUDYPILOT_LLM_ENABLE_THINKING=false
```

运行：

```bash
studypilot rag ask "Why can bagging reduce prediction variance?" \
  --subject machine_learning
studypilot rag ask "Why can bagging reduce prediction variance?" \
  --subject machine_learning --json
```

## 当前验收范围

离线单元测试覆盖成功回答、Judge 主动追加检索、跨轮证据合并、Critic 一次受控修正、
二次不一致显式失败、问题范围保护、时效未知拒答、来源冲突、非法引用的单次修复、Qwen
请求参数以及 CLI JSON 输出。完整质量门为 `make check`。

真实模型与数据库联调是显式的集成检查，会调用本地 BGE 模型、PostgreSQL、Milvus Lite 和
付费的 Qwen API；只有本地配置了真实 `DASHSCOPE_API_KEY` 时才执行。
