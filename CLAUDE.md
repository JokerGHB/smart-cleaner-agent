# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**智扫通机器人智能客服** — A smart customer service agent for robotic vacuum cleaners. Built with Streamlit + LangChain + Chroma vector database, powered by Alibaba Cloud DashScope (通义千问).

## Architecture

```
app.py                        # Streamlit entry point (chat UI)
agent/
  react_agent.py              # ReactAgent — LangChain agent with tools + middleware
  tools/
    agent_tools.py            # 7 tool definitions (RAG query, weather, user/location,
                              #   month, fetch external data, fill context for report)
    middleware.py              # 3 middleware: monitor_tool, log_before_model,
                              #   report_prompt_switch (dynamic prompt switching)
rag/
  rag_service.py              # RAGSummarizeService — retrieve docs + LLM chain
  vector_store.py             # VectorStoreService — Chroma init, doc loading with
                              #   MD5 dedup, text splitting
model/
  factory.py                  # ChatModelFactory (ChatTongyi), EmbeddingModelFactory
                              #   (DashScopeEmbeddings)
config/
  agent.yml                   # External data file path
  model.yml                   # chat_model_name: qwen3-max, embedding_model_name: text-embedding-v4
  chroma.yml                  # Chroma settings: collection_name, chunk_size (200),
                              #   overlap (20), k (3), data_path
  prompts.yml                 # Paths to main/rag/report prompt templates
  rag.yml                     # (empty, reserved)
utils/
  config_handler.py           # Loads all YAML configs into module-level dicts
  path_tool.py                # get_abs_path(), get_project_root()
  prompt_handler.py           # load_system_prompt(), load_rag_prompt(), load_report_prompt()
  file_handler.py             # get_file_md5_hex(), listdir_with_allowed(), pdf_loader(), txt_loader()
  logger_handler.py           # Daily-rotating file + console logger
data/
  *.txt                       # Knowledge base (cleaning robot FAQ, maintenance guides, etc.)
  external/record.csv         # 10 users × 12 months of usage data (simulated)
prompts/
  main_prompt.txt             # Default system prompt (Q&A mode)
  rag_prompt.txt              # RAG chain prompt
  report_prompt.txt           # Report generation prompt
chroma_db/                    # Persisted Chroma vector store (auto-populated)
logs/                         # Daily agent logs (agent_YYYYMMDD.log)
```

## Key Design Details

- **Agent pattern**: Uses LangChain's `create_agent()` with tools and middleware. Tools are plain Python functions decorated with `@tool`. Middleware wrappers (`@wrap_tool_call`, `@before_model`, `@dynamic_prompt`) provide cross-cutting concerns.
- **Dynamic prompt switching**: When the agent calls `fill_context_for_report()`, middleware sets `runtime.context["report"] = True`, which triggers `report_prompt_switch` to swap the system prompt from Q&A mode (`main_prompt.txt`) to report generation mode (`report_prompt.txt`).
- **Vector store dedup**: Files loaded into Chroma are tracked via MD5 hashes stored in `md5.text`. Repeated loads are skipped.
- **Simulated tools**: `get_weather`, `get_user_location`, `get_user_id`, `get_current_month`, `fetch_external_data` return random/mock data — not real API calls.

## Running the App

```bash
# Install dependencies (no requirements.txt — install individually):
pip install streamlit langchain langchain-community langchain-chroma langchain-core pyyaml dashscope

# Start the Streamlit app
streamlit run app.py
```

## Common Operations

```bash
# Populate/update the vector store with knowledge base files
python rag/vector_store.py

# Test RAG retrieval
python rag/rag_service.py

# Test agent directly (non-Streamlit)
python agent/react_agent.py
```

## Environment Variables

The project requires DashScope API key set as environment variable:
```bash
export DASHSCOPE_API_KEY=your_api_key
```

## Config Files

All YAML configs live in `config/`. Each config file maps to a module-level dict loaded by `utils/config_handler.py`:
- `model_conf` — model names
- `chroma_conf` — vector store parameters
- `agent_conf` — agent settings
- `prompts_conf` — prompt template paths
