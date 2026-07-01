# 🤖 智扫通机器人智能客服 — Smart Cleaner Agent

> 基于 LangChain + RAG 的扫地机器人智能客服系统，支持产品知识问答、售后咨询、故障排查建议等功能。

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3+-green)](https://www.langchain.com/)

---

## ✨ 功能

- 🧠 **产品知识问答** — RAG 架构，基于产品文档精准回答
- 🔧 **故障排查** — 智能诊断扫地机器人常见故障
- 🛠️ **售后咨询** — 保修政策、配件购买等咨询
- 🌤️ **天气查询** — 结合用户位置的天气信息查询
- 💬 **流式对话** — SSE 流式输出，体验流畅

## 🏗️ 架构

```
┌───────────────────────────────────────────┐
│        Streamlit 前端 (app.py)              │
│        聊天界面 · 历史记录 · 流式显示        │
└──────────────────┬────────────────────────┘
                   │
┌──────────────────▼────────────────────────┐
│         ReactAgent (LangChain)             │
│  ┌─────────────────────────────────────┐   │
│  │     7 个业务工具 + 3 个中间件        │   │
│  │  RAG 查询 · 天气 · 用户信息 · 等     │   │
│  └─────────────────────────────────────┘   │
│                    │                        │
│  ┌─────────────────▼───────────────────┐   │
│  │     RAGSummarizeService             │   │
│  │  ChromaDB · BGE Embedding · LLM     │   │
│  └─────────────────────────────────────┘   │
└───────────────────────────────────────────┘
```

## 🛠️ 技术栈

| 类别 | 技术 |
|------|------|
| **前端** | Streamlit |
| **AI 框架** | LangChain |
| **向量库** | ChromaDB |
| **LLM** | 通义千问 (DashScope API) |
| **嵌入模型** | text-embedding-v4 |
| **代码质量** | Ruff + pytest |

## 🚀 快速开始

### 前置要求

- Python 3.11+
- DashScope API Key（[阿里云百炼平台](https://bailian.console.aliyun.com/)申请）

### 启动

```bash
# 1. 克隆仓库
git clone https://github.com/JokerGHB/smart-cleaner-agent.git
cd smart-cleaner-agent

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置环境变量
export DASHSCOPE_API_KEY="your-api-key-here"

# 4. 启动应用
streamlit run app.py
```

## 📁 项目结构

```
├── app.py                    # Streamlit 入口
├── agent/
│   ├── react_agent.py        # ReactAgent 核心逻辑
│   └── tools/
│       ├── agent_tools.py    # 7 个业务工具定义
│       └── middleware.py     # 3 个安全中间件
├── rag/
│   ├── rag_service.py        # RAG 检索服务
│   └── vector_store.py       # ChromaDB 向量库
├── model/
│   └── factory.py            # 模型工厂 (LLM + Embedding)
├── config/                   # YAML 配置文件
├── prompts/                  # Prompt 模板文件
├── utils/                    # 工具模块
│   ├── config_handler.py     # 配置加载
│   ├── prompt_handler.py     # Prompt 加载
│   ├── file_handler.py       # 文件处理
│   └── logger_handler.py     # 日志配置
├── data/                     # 业务数据
└── tests/                    # 测试用例
```

## 📄 License

MIT
