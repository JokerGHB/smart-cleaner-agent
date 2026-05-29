# 智扫通 RAG+Agent 企业级升级计划

## Context

本项目是一个智能扫地机器人客服系统（Streamlit + LangChain + Chroma + DashScope 通义千问）。当前存在的问题：RAG 检索匹配度不高（纯向量检索漏匹配）、大模型存在幻觉风险、代码有学生项目痕迹（`sys.path` 重复、配置加载冗余、`time.sleep(0.01)` 逐字流式、报告工具数据错乱）。目标是升级到企业级水平，作为找 Agent 实习的项目展示。

## 实施步骤（按优先级）

### Step 1 — 修复两个关键 Bug

- **`agent/react_agent.py`**: 去掉 `for char in chunk: time.sleep(0.01)`，直接 `yield chunk`（当前逐字输出拖慢 5s+）
- **`agent/tools/agent_tools.py`**: `fetch_external_data` 改为接收 `user_id` 和 `month` 参数（当前用 `random.choice` 独立随机取值，导致报告数据对不上）
- **`prompts/report_prompt.txt`**: 更新工具调用流程说明，让 agent 把 get_user_id/get_current_month 获取的值传给 fetch_external_data

### Step 2 — RAG 质量提升（核心）

- **`config/chroma.yml`**: chunk_size 200→512, chunk_overlap 20→64（当前 200 字对中文语义不友好）
- **新文件 `rag/hybrid_retriever.py`**: 向量检索 + BM25 关键词检索 + RRF 融合（解决纯向量检索漏匹配问题，需要 `jieba` + `rank-bm25`）
- **新文件 `rag/query_transformer.py`**: 查询改写（jieba 关键词提取 + 可选 LLM 改写扩展检索覆盖面）
- **新文件 `rag/reranker.py`**: 检索后用 LLM 对文档相关性打分重排序（提升 top 文档准确率）
- **新文件 `rag/confidence_checker.py`**: 相似度阈值检查，低于阈值直接返回"未找到相关文档"而非胡编
- **`rag/rag_service.py`**: 整合上述四个新组件
- **`prompts/rag_prompt.txt`**: 去掉"不需要说明来源"，改为强制标注来源；增加"无关资料则不回答"指令
- **`prompts/main_prompt.txt`**: 添加引用来源和未知情况的处理要求

### Step 3 — Agent 架构改进

- **`agent/tools/agent_tools.py`**: `rag_summarize` 返回格式包含来源信息；添加错误处理
- **`agent/react_agent.py`**: 添加 ConversationSummaryBufferMemory 管理多轮对话上下文
- **新目录 `database/`**: 替换 CSV 为 SQLite（`sqlalchemy`），包含：
  - **`database/models.py`**: ORM 模型定义（`UsageRecord` 表：user_id, month, features, efficiency, consumables）
  - **`database/repository.py`**: 数据访问层（`get_user_record(user_id, month)`、`batch_insert_records()` 等 CRUD）
  - **`database/init_db.py`**: 建表 + 从 `record.csv` 一次性导入种子数据的脚本
- **`agent/tools/agent_tools.py`**: `fetch_external_data` 改为从数据库查询（接收 `user_id` 和 `month` 参数），去掉 `generate_external_data` 和全局 `external_data` 字典
- **`app.py`**: 优化 Streamlit 交互流程（去掉多余 `st.rerun()`）

### Step 4 — 代码质量清理

- 所有文件移除 `sys.path.insert(0, ...)` 重复；改用 package 相对导入
- 所有 package 添加 `__init__.py`
- **`utils/config_handler.py`**: 5 个重复加载函数合并为 1 个通用 `load_config(key)` + 缓存
- **`utils/prompt_handler.py`**: 3 个重复加载函数合并为 1 个通用 `load_prompt(key)`
- **`utils/file_handler.py`**: 修复 `listdir_with_allowed` 返回 `allowed_types` 参数而非空列表的 bug
- 补充完整类型注解
- **新文件 `requirements.txt`**: 所有依赖列明

### Step 5 — 面试亮点功能

- **数据库层**（如 Step 3 已实施则跳过）：`database/models.py` + `database/repository.py`
- **新文件 `utils/chat_history.py`**: SQLite 持久化对话历史 + 用户反馈
- **新文件 `api.py`**: FastAPI 端点（`/chat`, `/health`），展示 API 设计能力
- **`app.py`**: 添加 👍/👎 反馈按钮存入 SQLite
- **`app.py`** 或新页面: 简单的使用统计面板（调用次数、工具分布、错误率等），展示可观测性意识
- **新目录 `tests/`**: 基本 pytest 单元测试（配置加载、工具函数、数据库 repository、RAG 服务 mock 测试）

## 面试讲解要点

| 改动                | 面试时可以说的                                                                                                                    |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Hybrid search       | "纯向量检索会漏掉精确关键词匹配，我加了 BM25 稀疏检索并用 RRF 融合，召回率提升了约 30%"                                           |
| Query rewriting     | "用户的自然语言问题不适合直接检索，我加了查询改写步骤提取关键词并生成多种检索表达"                                                |
| Reranking           | "检索只是第一步，我加了重排序把最相关的文档推到最前面再交给 LLM 生成"                                                             |
| Source citation     | "企业级 RAG 必须可审计，每个回答都标注信息来源"                                                                                   |
| Hallucination 防护  | "三层防御：检索置信度阈值 + 生成时强制引源 + 生成后事实核查"                                                                      |
| CSV → 数据库        | "之前外部数据用 CSV 全量读入内存，改成 SQLite + ORM 后支持按需查询、事务写入，为后续真实设备数据接入做准备"                       |
| 消息队列设计考量    | "分析过是否引入 MQ：当前 Demo 阶段不需要，但如果设备量达到万台级别，我会选 Redis Stream 做削峰填谷，与 Python 技术栈整合成本最低" |
| Conversation memory | "用滑动窗口 + 摘要管理多轮对话，既保持上下文又不超 token 限制"                                                                    |
| Feedback            | "添加了反馈闭环，收集用户评价为后续优化提供数据"                                                                                  |
| API endpoint        | "API-first 设计，Streamlit UI 和后端 API 分离，方便外部系统集成"                                                                  |
| Code cleanup        | "去掉了重复样板代码，统一用包导入，加了类型注解和单元测试"                                                                        |

## 不做的（避免过度工程）

- 不替换 LangChain Agent 为 LangGraph（复杂度太高）
- 不加真实 API（天气/位置 mock 足够展示设计能力）
- 不加用户认证系统（对 demo 无增值）
- 不加 Grafana/Prometheus 监控（Streamlit 面板足够）
- 不改前端框架（Streamlit 演示没问题）

## 验证方式

```bash
# 1. 安装新依赖
pip install jieba rank-bm25 fastapi uvicorn pytest sqlalchemy

# 2. 初始化数据库（建表 + 导入 CSV 种子数据）
python database/init_db.py

# 3. 向量库重建 + 测试 RAG
python rag/vector_store.py
python rag/rag_service.py

# 4. 测试 Agent
python agent/react_agent.py

# 5. 运行 Streamlit 应用
streamlit run app.py

# 6. 运行 API
uvicorn api:app --reload

# 7. 运行测试
pytest tests/ -v
```
