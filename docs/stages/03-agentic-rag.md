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
  → 相关性与覆盖度评估
      ├─ 不足且未重试 → 改写查询 → 再检索
      └─ 足够 → 时效/版本/冲突评估
                    ├─ 不足且未重试 → 改写查询 → 再检索
                    ├─ 不足且已重试 → 结构化拒答
                    └─ 可用 → 生成回答 → 引用校验
                                             ├─ 失败一次 → 重新生成
                                             └─ 再失败 → 失败，不泄露草稿
```

检索最多两次，回答最多生成两次。所有循环都有代码级上限，不由 Prompt 自由决定。
检索本身是确定性工作流节点，Qwen 不负责选择是否调用检索工具。

## 时效语义

时效需求分为与时间无关、低敏感、高敏感、版本特定和日期特定。输出状态为：

- `not_applicable`：问题本质上不依赖时间。
- `valid`：证据日期或版本满足问题要求。
- `unknown_acceptable`：时效信息未知，但对低风险回答仍可接受，回答中必须说明限制。
- `insufficient`：无法证明证据满足所需日期或版本，拒答。
- `conflicting`：证据之间存在影响结论的时间或版本冲突，拒答。

UltraTextbooks 当前记录的数据集 revision 和下载时间只说明语料获取批次，不等于原文发布
或更新时间。系统将二者分别传递，绝不把下载时间当作内容新鲜度。第一版没有 Web
fallback，因此“截至今天”“最新版 API”等问题若本地证据无法核验，最多改写检索一次后拒答。

## 输出与失败契约

成功输出包含回答、引用列表、时效状态、时效说明、实际查询和尝试次数。回答正文中的每个
`[C#]` 必须：

1. 出现在模型声明的引用列表中；
2. 属于证据评估选中的 Chunk；
3. 在时效评估中可用；
4. 能映射为检索结果中的真实 Chunk。

任何条件不成立都会触发一次回答修复；再次失败时返回 `INVALID_CITATION`，不把未验证回答
交给用户。证据不足、检索不可用和模型结构化输出错误均有独立错误码。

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

离线单元测试覆盖成功回答、证据不足后的单次改写、时效未知拒答、非法引用的单次修复、
Qwen 请求参数以及 CLI JSON 输出。完整质量门为 `make check`。

真实模型与数据库联调是显式的集成检查，会调用本地 BGE 模型、PostgreSQL、Milvus Lite 和
付费的 Qwen API；只有本地配置了真实 `DASHSCOPE_API_KEY` 时才执行。
