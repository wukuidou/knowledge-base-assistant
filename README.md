# Knowledge Base AI Assistant

[![CI](https://github.com/wukuidou/knowledge-base-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/wukuidou/knowledge-base-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688?logo=fastapi&logoColor=white)

面向个人与技术文档的模块化 **RAG（检索增强生成）与工具调用（Tool-Calling Agent）** 知识库问答系统。  
采用 **Okapi BM25 + ChromaDB 向量检索 + RRF 倒数排名融合 + 可选 Cross-Encoder 精排** 的混合检索架构，提供 FastAPI 流式（SSE）接口、轻量 Web UI 与 CLI。

---

## 系统架构

```mermaid
flowchart TB
    UI[Web UI / CLI] -->|HTTP POST /ask & SSE /ask/stream| API[FastAPI Server]
    UI -->|Multipart Upload / Delete| API

    subgraph Ingestion [文档入库流水线]
        Loader[多格式解析器<br/>PDF / DOCX / MD / HTML / Code / TXT]
        Chunker[结构感知分块器<br/>Markdown 标题上下文保留 · 代码小窗口切分]
        Loader --> Chunker
    end

    API --> Store[KnowledgeStore 统一存储层]
    Chunker --> Store
    Store --> Chroma[(ChromaDB 向量库)]
    Store --> BM25[(Okapi BM25 倒排索引)]

    subgraph Engine [Agent & RAG 引擎]
        Agent[OpenAI Tool Calling<br/>自动回退 ReAct 文本协议]
        Tools[工具注册中心<br/>search_knowledge_base · AST 安全计算器 · clock]
        Hybrid[HybridRetriever<br/>BM25 + Dense -> RRF 融合 -> 可选 Rerank]
        Agent <--> Tools
        Tools --> Hybrid
    end

    API --> Engine
    Hybrid --> Chroma
    Hybrid --> BM25
```

---

## 核心特性

- **双路混合检索（BM25 + Dense + RRF）**：
  - 手写标准 **Okapi BM25**（支持中英文混合分词：优先 `jieba`，零依赖环境自动降级为中文 Unigram+Bigram + 英文词元）；
  - 结合 **ChromaDB** 余弦相似度向量召回，使用 **Reciprocal Rank Fusion（RRF, `k=60`）** 融合排序，回避稀疏/稠密分数尺度不一致问题；
  - 预留 **Cross-Encoder Reranker** 二阶段精排接口（配置 `RERANK_MODEL` 即可开启，如 `BAAI/bge-reranker-base`）。
- **工具调用 Agent 与 SSE 流式服务**：
  - 主链路使用 OpenAI-compatible 原生 Function Calling，遇到不支持 `tools` 参数的模型端点时自动回退至 ReAct 文本协议；
  - 通过 `/ask/stream`（`text/event-stream`）实时推送推理状态、工具调用轨迹、引用来源（附 BM25/Dense 排名）与增量回答；
  - 内置数学工具采用 **Python `ast` 白名单求值器**，彻底替代 `eval()`，阻断任意代码执行与超大指数 DoS。
- **结构感知分块与索引一致性**：
  - 支持 PDF（PyMuPDF）、Word（python-docx）、HTML（BeautifulSoup）、Markdown、源代码及纯文本；
  - Markdown 按标题分节并在跨块时保留章节标题前缀；代码文件采用更小的 `chunk_size` 降低噪声；
  - 服务启动时自动从 ChromaDB 恢复 BM25 索引；上传异步索引、删除文档时原子同步清理磁盘、向量库与倒排索引，并校验路径穿越。
- **可插拔模型与可测试工程设计**：
  - 支持 DeepSeek / OpenAI / Ollama / vLLM 等任意 OpenAI 兼容接口；
  - Embedding 支持本地 `HuggingFace`、远程 `OpenAI` 兼容 API 及离线 `Hash`（用于 CI 与无网单测）；
  - 配备完整 `pytest` 单元测试与 GitHub Actions CI。

---

## 目录结构

```text
knowledge-base-assistant/
├── kb_assistant/
│   ├── config.py        # 环境变量与运行参数集中管理
│   ├── chunking.py      # 多格式文档解析与结构感知分块
│   ├── retrieval.py     # 中英分词、Okapi BM25、RRF 融合、HybridRetriever 与 Reranker
│   ├── store.py         # ChromaDB + BM25 同步封装、可插拔 Embedding、会话 TTL 管理
│   ├── tools.py         # AST 安全计算器与 OpenAI ToolRegistry
│   ├── agent.py         # Tool Calling / ReAct 引擎与流式事件生成器
│   ├── api.py           # FastAPI 服务（lifespan、/ask、/ask/stream、文档管理、Web 托管）
│   ├── cli.py           # 命令行入口（ingest / chat / serve）
│   └── evaluate.py      # 检索对比评测脚本（BM25 vs Dense vs Hybrid RRF）
├── web/
│   └── index.html       # 零构建依赖的流式聊天与文档管理界面
├── data/                # 示例技术文档（RAG 架构笔记、Python 并发要点）
├── tests/               # 单元测试与 FastAPI 端到端测试（pytest）
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## 快速开始

### 1. 本地运行

```bash
# 1. 创建虚拟环境并安装依赖
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env，填入 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL

# 3. 将 data/ 下的文档导入向量库与 BM25 索引
python -m kb_assistant.cli ingest

# 4. 启动服务（同时托管 API 与 Web UI）
python -m kb_assistant.cli serve --port 8000
```

启动后直接浏览器访问 `http://localhost:8000` 即可使用聊天界面和文档上传面板；也可以使用命令行交互模式：

```bash
python -m kb_assistant.cli chat --mode agent --retrieval hybrid
```

### 2. Docker Compose 启动

```bash
cp .env.example .env
docker compose up --build
```

---

## API 概览

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | 托管内置 Web 聊天与文档管理界面 |
| `GET` | `/health` | 返回已索引分块数、BM25 文档数、活跃会话数与精排状态 |
| `POST` | `/ask` | 同步问答（支持 `mode: agent/rag` 与 `retrieval_mode: hybrid/bm25/dense`） |
| `POST` | `/ask/stream` | SSE 流式问答，按序推送 `status` / `tool_call` / `tool_result` / `sources` / `delta` / `done` |
| `DELETE` | `/session/{session_id}` | 清除指定会话的上下文记忆 |
| `POST` | `/upload` | 批量上传文档并触发后台异步解析与建索引 |
| `GET` | `/upload/status` | 查询后台索引任务进度 |
| `GET` | `/documents` | 列出知识库已上传文档 |
| `DELETE` | `/documents/{filename}` | 同步删除源文件、ChromaDB 向量分块与 BM25 索引 |

---

## 测试与检索评测

项目的所有核心逻辑均可离线测试（无需消耗 LLM API 额度）：

```bash
# 运行全部单元测试与 FastAPI 端到端测试
pytest -v

# 在内置样例文档上对比 BM25 / Dense / Hybrid(RRF) 的 Hit@3、Hit@5 与 MRR
# 离线零下载模式（Hash Embedding）：
python -m kb_assistant.evaluate --data-dir data --embedding hash

# 使用真实语义模型评测（需首次拉取 BAAI/bge-small-zh-v1.5）：
python -m kb_assistant.evaluate --data-dir data --embedding huggingface
```

---

## License

MIT
