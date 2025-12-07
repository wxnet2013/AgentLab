# 五天上手 LlamaIndex - 技术规范

> 本文档定义项目的技术标准，确保每天的代码独立可运行

---

## 1. 项目总体结构

```
LlamaIndex/
├── README.md                    # 系列介绍
├── plan.md                      # 学习大纲
├── SPEC.md                      # 技术规范（本文档）
│
├── day1/                        # Day 1：快速入门
│   ├── README.md                # 当日学习指南
│   ├── pyproject.toml           # 依赖配置
│   ├── uv.lock                  # 依赖锁定
│   ├── src/
│   │   └── day1/
│   │       ├── __init__.py
│   │       ├── 01_quickstart.py
│   │       ├── 02_local_model.py
│   │       └── 03_chat.py
│   ├── data/                    # 测试数据
│   │   └── sample.txt
│   └── notebooks/               # 可选：Jupyter 笔记本
│       └── tutorial.ipynb
│
├── day2/                        # Day 2：数据加载
│   ├── README.md
│   ├── pyproject.toml
│   ├── src/
│   │   └── day2/
│   │       ├── __init__.py
│   │       ├── 01_pdf_loader.py
│   │       ├── 02_web_loader.py
│   │       ├── 03_api_loader.py
│   │       └── 04_multi_source.py
│   ├── data/
│   └── storage/                 # 持久化索引
│
├── day3/                        # Day 3：检索优化
│   ├── README.md
│   ├── pyproject.toml
│   ├── src/
│   │   └── day3/
│   │       ├── __init__.py
│   │       ├── 01_debug_retrieval.py
│   │       ├── 02_hybrid_search.py
│   │       ├── 03_reranker.py
│   │       └── 04_evaluation.py
│   ├── data/
│   └── storage/
│
├── day4/                        # Day 4：智能代理
│   ├── README.md
│   ├── pyproject.toml
│   ├── src/
│   │   └── day4/
│   │       ├── __init__.py
│   │       ├── 01_first_agent.py
│   │       ├── 02_custom_tools.py
│   │       ├── 03_rag_as_tool.py
│   │       └── 04_multi_agent.py
│   ├── data/
│   └── storage/
│
├── day5/                        # Day 5：综合实战
│   ├── README.md
│   ├── pyproject.toml
│   ├── src/
│   │   └── day5/
│   │       ├── __init__.py
│   │       ├── config/
│   │       │   └── settings.py
│   │       ├── loaders/
│   │       │   ├── __init__.py
│   │       │   └── ...
│   │       ├── indexing/
│   │       │   ├── __init__.py
│   │       │   └── ...
│   │       ├── agents/
│   │       │   ├── __init__.py
│   │       │   └── ...
│   │       ├── ui/
│   │       │   └── gradio_app.py
│   │       └── main.py
│   ├── data/
│   └── storage/
│
└── shared/                      # 共享资源（可选）
    ├── data/                    # 公共测试数据
    └── utils/                   # 公共工具函数
```

---

## 2. 依赖管理规范

### 2.1 使用 uv 管理依赖

每天的项目使用 [uv](https://github.com/astral-sh/uv) 进行依赖管理。

**安装 uv：**
```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# 或使用 pip
pip install uv
```

**项目初始化：**
```bash
cd day1
uv init
uv add llama-index
```

### 2.2 pyproject.toml 模板

每天的 `pyproject.toml` 基础模板：

```toml
[project]
name = "llamaindex-day1"
version = "0.1.0"
description = "LlamaIndex Day 1 - 快速入门"
readme = "README.md"
requires-python = ">=3.10"
dependencies = []

[tool.uv]
dev-dependencies = [
    "pytest>=8.0.0",
    "ipython>=8.0.0",
]
```

### 2.3 各天依赖清单

| Day | 核心依赖 |
|-----|---------|
| Day 1 | llama-index, llama-index-llms-ollama, llama-index-embeddings-ollama |
| Day 2 | + llama-index-readers-file, llama-index-readers-web, requests |
| Day 3 | + llama-index-retrievers-bm25, llama-index-postprocessor-flag-embedding-reranker |
| Day 4 | + (无新增核心依赖，Agent 在 core 中) |
| Day 5 | + gradio |

### 2.4 共享依赖

所有 day 都需要的基础依赖：

```toml
[project]
dependencies = [
    "llama-index>=0.11.0",
    "llama-index-llms-ollama>=0.3.0",
    "llama-index-embeddings-ollama>=0.3.0",
    "python-dotenv>=1.0.0",
]
```

---

## 3. 代码规范

### 3.1 文件命名
- 使用数字前缀表示学习顺序：`01_xxx.py`, `02_xxx.py`
- 使用小写字母和下划线：`api_loader.py`
- 模块包含 `__init__.py`

### 3.2 代码结构

每个脚本应包含：
```python
"""
Day X - 模块名称
================
描述：xxx
运行：uv run python -m day1.01_quickstart
"""

# 导入
from llama_index.core import ...

# 配置
def setup():
    """初始化配置"""
    pass

# 核心逻辑
def main():
    """主函数"""
    pass

# 入口
if __name__ == "__main__":
    main()
```

### 3.3 运行方式

```bash
# 进入当天目录
cd day1

# 同步依赖
uv sync

# 运行脚本
uv run python -m day1.01_quickstart

# 或直接运行
uv run python src/day1/01_quickstart.py
```

---

## 4. 环境配置规范

### 4.1 环境变量

在 `LlamaIndex/` 根目录创建 `.env` 文件，所有 day 共享（已加入 .gitignore）：

```bash
# .env - 本地模型配置（必需）
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:8b
OLLAMA_EMBED_MODEL=bge-m3:latest

# 可选：备用模型
# OLLAMA_MODEL=qwen:7b
# OLLAMA_EMBED_MODEL=nomic-embed-text:latest

# 可选：在线服务（如需使用）
# OPENAI_API_KEY=sk-xxx
# COHERE_API_KEY=xxx
```

> ⚠️ **注意**：本系列全程使用本地 Ollama 模型，无需配置任何在线 API Key

### 4.2 配置加载

```python
# config.py
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载根目录的 .env 文件
env_path = Path(__file__).resolve().parents[3] / ".env"  # LlamaIndex/.env
load_dotenv(env_path)

class Config:
    # Ollama 配置
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3:latest")

    # 可选：在线服务
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    COHERE_API_KEY = os.getenv("COHERE_API_KEY")
```

### 4.3 LlamaIndex Settings 配置

```python
# settings.py - 统一的 LlamaIndex 配置
from llama_index.core import Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from config import Config

def init_settings():
    """初始化 LlamaIndex 全局设置（使用本地 Ollama 模型）"""

    # LLM: 使用 Ollama
    Settings.llm = Ollama(
        model=Config.OLLAMA_MODEL,
        base_url=Config.OLLAMA_BASE_URL,
        request_timeout=120.0
    )

    # Embedding: 使用 Ollama
    Settings.embed_model = OllamaEmbedding(
        model_name=Config.OLLAMA_EMBED_MODEL,
        base_url=Config.OLLAMA_BASE_URL
    )

    print(f"✅ LLM: {Config.OLLAMA_MODEL}")
    print(f"✅ Embedding: {Config.OLLAMA_EMBED_MODEL}")
```

### 4.4 .gitignore 模板

```gitignore
# Python
__pycache__/
*.py[cod]
.venv/
.env

# uv
.python-version

# 索引存储
storage/

# IDE
.idea/
.vscode/
*.swp

# 数据（大文件）
*.pdf
data/*.json
```

---

## 5. 测试数据规范

### 5.1 数据目录结构

```
data/
├── documents/           # 文档类
│   ├── sample.txt
│   ├── manual.md
│   └── guide.pdf
├── api_responses/       # API 模拟数据
│   ├── products.json
│   └── customers.json
└── test_queries/        # 测试查询
    └── queries.json
```

### 5.2 测试数据要求

- 每天提供 **可直接使用** 的示例数据
- 数据量适中（便于快速测试）
- 包含中英文示例
- 敏感信息脱敏处理

---

## 6. 文档规范

### 6.1 每日 README.md 结构

```markdown
# Day X：标题

## 🎯 学习目标
> 一句话描述

## ⏰ 预计时长
约 X 小时

## 🛠️ 环境准备
- [ ] 依赖安装
- [ ] 模型下载

## 📚 内容导航
1. [模块1](src/dayX/01_xxx.py)
2. [模块2](src/dayX/02_xxx.py)

## 🚀 快速开始
\`\`\`bash
cd dayX
uv sync
uv run python -m dayX.01_quickstart
\`\`\`

## 📝 核心知识点
...

## ❓ 常见问题
...

## 🔗 下一步
...
```

---

## 7. 版本要求

| 组件 | 版本要求 |
|------|---------|
| Python | >= 3.10 |
| uv | >= 0.4.0 |
| llama-index | >= 0.11.0 |
| Ollama | >= 0.3.0 |

---

## 8. 本地模型配置（已安装）

> 本系列使用 Ollama 本地模型，以下为当前环境已安装的模型

### 8.1 LLM 模型

| 模型 | 大小 | 说明 | 状态 |
|------|-----|------|------|
| `qwen3:8b` | 5.2 GB | 最新 Qwen3，**推荐使用** | ✅ 已安装 |
| `qwen:7b` | 4.5 GB | Qwen 7B，备选 | ✅ 已安装 |

### 8.2 Embedding 模型

| 模型 | 大小 | 说明 | 状态 |
|------|-----|------|------|
| `bge-m3:latest` | 1.2 GB | 多语言，**推荐使用** | ✅ 已安装 |
| `nomic-embed-text:latest` | 274 MB | 轻量级，备选 | ✅ 已安装 |

### 8.3 默认配置

本系列五天代码统一使用以下配置：

```bash
# .env
OLLAMA_MODEL=qwen3:8b
OLLAMA_EMBED_MODEL=bge-m3:latest
```

### 8.4 Reranker 模型（Day3）

| 模型 | 说明 |
|------|-----|
| BAAI/bge-reranker-base | HuggingFace 本地模型，推荐 |
| BAAI/bge-reranker-v2-m3 | 多语言版本，备选 |

> Day3 的 Reranker 使用 HuggingFace 本地模型，首次运行会自动下载

---

## 9. 质量检查清单

每天代码提交前检查：

- [ ] `uv sync` 能正常安装依赖
- [ ] 所有脚本能独立运行
- [ ] 包含必要的示例数据
- [ ] README 说明完整
- [ ] 代码有适当注释
- [ ] 无硬编码的 API Key
- [ ] .gitignore 配置正确

