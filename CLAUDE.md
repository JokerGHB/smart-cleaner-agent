# CLAUDE.md

本文档为 Claude Code（claude.ai/code）在本仓库中操作代码时提供指引。

## 项目概述

**智扫通机器人智能客服** — 一款智能扫地机器人客服助手。基于 Streamlit + LangChain + Chroma 向量数据库构建，由阿里云 DashScope（通义千问）驱动。

## 架构

```
app.py                        # Streamlit 入口（聊天界面）
agent/
  react_agent.py              # ReactAgent — LangChain 智能体，包含工具与中间件
  tools/
    agent_tools.py            # 7 个工具定义（RAG 查询、天气、用户/位置、
                              #   月份、获取外部数据、填报上下文生成报告）
    middleware.py              # 3 个中间件：monitor_tool、log_before_model、
                              #   report_prompt_switch（动态提示词切换）
rag/
  rag_service.py              # RAGSummarizeService — 检索文档 + LLM 链
  vector_store.py             # VectorStoreService — Chroma 初始化、文档加载（含
                              #   MD5 去重）、文本分割
model/
  factory.py                  # ChatModelFactory (ChatTongyi), EmbeddingModelFactory
                              #   (DashScopeEmbeddings)
config/
  agent.yml                   # 外部数据文件路径
  model.yml                   # chat_model_name: qwen3-max, embedding_model_name: text-embedding-v4
  chroma.yml                  # Chroma 设置：collection_name, chunk_size (200),
                              #   overlap (20), k (3), data_path
  prompts.yml                 # main/rag/report 提示词模板路径
  rag.yml                     #（空，预留）
utils/
  config_handler.py           # 加载所有 YAML 配置到模块级字典
  path_tool.py                # get_abs_path(), get_project_root()
  prompt_handler.py           # load_system_prompt(), load_rag_prompt(), load_report_prompt()
  file_handler.py             # get_file_md5_hex(), listdir_with_allowed(), pdf_loader(), txt_loader()
  logger_handler.py           # 每日轮转的文件 + 控制台日志
data/
  *.txt                       # 知识库（扫地机器人 FAQ、维护指南等）
  external/record.csv         # 10 个用户 × 12 个月的使用数据（模拟）
prompts/
  main_prompt.txt             # 默认系统提示词（问答模式）
  rag_prompt.txt              # RAG 链提示词
  report_prompt.txt           # 报告生成提示词
chroma_db/                    # Chroma 向量存储持久化目录（自动填充）
logs/                         # 智能体每日日志（agent_YYYYMMDD.log）
```

## 关键设计细节

- **智能体模式**：使用 LangChain 的 `create_agent()`，配合工具与中间件。工具是用 `@tool` 装饰的普通 Python 函数。中间件包装器（`@wrap_tool_call`、`@before_model`、`@dynamic_prompt`）提供横切关注点。
- **动态提示词切换**：当智能体调用 `fill_context_for_report()` 时，中间件将 `runtime.context["report"]` 设为 `True`，触发 `report_prompt_switch` 将系统提示词从问答模式（`main_prompt.txt`）切换到报告生成模式（`report_prompt.txt`）。
- **向量存储去重**：加载到 Chroma 的文件通过存储在 `md5.text` 中的 MD5 哈希值进行追踪，重复加载会被跳过。
- **模拟工具**：`get_weather`、`get_user_location`、`get_user_id`、`get_current_month`、`fetch_external_data` 返回随机/模拟数据，并非真实 API 调用。

## 运行应用

```bash
# 安装依赖（无 requirements.txt — 逐个安装）：
pip install streamlit langchain langchain-community langchain-chroma langchain-core pyyaml dashscope

# 启动 Streamlit 应用
streamlit run app.py
```

## 常见操作

```bash
# 填充/更新向量存储（使用知识库文件）
python rag/vector_store.py

# 测试 RAG 检索
python rag/rag_service.py

# 直接测试智能体（非 Streamlit 环境）
python agent/react_agent.py
```

## 环境变量

本项目需要将 DashScope API 密钥设置为环境变量：

```bash
export DASHSCOPE_API_KEY=your_api_key
```

## 配置文件

所有 YAML 配置均位于 `config/` 目录下。每个配置文件对应一个由 `utils/config_handler.py` 加载的模块级字典：

- `model_conf` — 模型名称
- `chroma_conf` — 向量存储参数
- `agent_conf` — 智能体设置
- `prompts_conf` — 提示词模板路径
