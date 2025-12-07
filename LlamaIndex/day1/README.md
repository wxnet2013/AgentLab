# Day 1：快速入门 - 2小时构建你的第一个AI问答机器人

> 🎯 **目标**：零基础跑通 LlamaIndex，理解 RAG 核心原理，使用本地模型构建问答系统

---

## 📖 前言

欢迎来到「五天上手 LlamaIndex」系列的第一天！

今天我们将从零开始，用 **2-3 小时** 完成：
1. 环境搭建与本地模型配置
2. 理解 RAG（检索增强生成）的核心原理
3. 用 5 行代码实现第一个问答机器人
4. 实现带记忆的多轮对话

**为什么选择本地模型？**
- 🔒 数据隐私：所有数据留在本地
- 💰 零成本：无需 API 付费
- 🚀 低延迟：无网络往返
- 🛠️ 可定制：可微调私有模型

---

## 🛠️ 环境准备

### 前置条件

| 要求 | 说明 |
|------|------|
| Python | >= 3.10 |
| Ollama | 已安装并运行 |
| 模型 | `qwen3:8b`（LLM）、`bge-m3:latest`（Embedding） |
| uv | Python 包管理器 |

### 1. 安装 Ollama 和模型

```bash
# 检查 Ollama 版本
ollama --version

# 下载所需模型
ollama pull qwen3:8b
ollama pull bge-m3

# 验证已安装模型
ollama list
```

### 2. 安装项目依赖

```bash
# 进入 day1 目录
cd LlamaIndex/day1

# 使用 uv 安装依赖
uv sync
```

### 3. 配置环境变量

项目根目录 `LlamaIndex/.env` 已配置好：

```bash
# Ollama 服务地址（使用 127.0.0.1 避免 IPv6 问题）
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen3:8b
OLLAMA_EMBED_MODEL=bge-m3:latest
```

---

## 📚 内容导航

| 序号 | 文件 | 内容 | 时长 |
|:---:|------|------|:---:|
| 01 | [01_quickstart.py](src/day1/01_quickstart.py) | 最简示例，5行代码体验 RAG | 30min |
| 02 | [02_local_model.py](src/day1/02_local_model.py) | 本地模型配置详解 | 45min |
| 03 | [03_chat.py](src/day1/03_chat.py) | 多轮对话功能 | 45min |

---

## 🚀 快速开始

```bash
# 运行第一个示例
uv run python src/day1/01_quickstart.py

# 运行本地模型配置示例
uv run python src/day1/02_local_model.py

# 运行多轮对话示例
uv run python src/day1/03_chat.py
```

---

## 📝 核心知识点

### 1. 什么是 RAG？

**RAG (Retrieval-Augmented Generation)** = 检索增强生成

```
┌─────────────────────────────────────────────────────────────┐
│                         RAG 流程                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  用户问题 ──▶ 向量检索 ──▶ 获取相关文档 ──▶ LLM 生成回答     │
│      │           │              │               │          │
│      ▼           ▼              ▼               ▼          │
│  "LlamaIndex   在向量库中     返回最相关      结合文档和     │
│   是什么？"    搜索相似内容    的文档片段     问题生成答案    │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**为什么需要 RAG？**
- LLM 的知识有时效性（训练数据截止日期）
- LLM 不了解你的私有数据
- RAG 让 LLM 能够基于最新、私有的数据回答问题

### 2. LlamaIndex 核心概念

| 概念 | 说明 | 类比 |
|------|------|------|
| **Document** | 原始数据的容器，包含文本和元数据 | 一本书 |
| **Node** | Document 切分后的文本块 | 书中的一页 |
| **Index** | 可检索的数据结构（如向量索引） | 书的目录 |
| **Embedding** | 文本的向量表示 | 内容的数字指纹 |
| **Query Engine** | 单次查询引擎，无对话记忆 | 图书管理员（健忘） |
| **Chat Engine** | 多轮对话引擎，保持上下文 | 图书管理员（记忆好） |

### 3. 最简 RAG 代码

```python
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader

# 1. 加载文档
documents = SimpleDirectoryReader("./data").load_data()

# 2. 创建向量索引
index = VectorStoreIndex.from_documents(documents)

# 3. 创建查询引擎并查询
query_engine = index.as_query_engine()
response = query_engine.query("LlamaIndex 是什么？")
print(response)
```

### 4. Query Engine vs Chat Engine

| 特性 | Query Engine | Chat Engine |
|------|-------------|-------------|
| 对话记忆 | ❌ 无 | ✅ 有 |
| 上下文理解 | 每次独立查询 | 理解"它"、"这个"等指代 |
| 适用场景 | 单次问答 | 多轮对话 |
| 创建方式 | `index.as_query_engine()` | `index.as_chat_engine()` |

---

## 📁 项目结构

```
day1/
├── pyproject.toml          # uv 项目配置
├── README.md               # 本文档
├── data/
│   └── sample.txt          # 测试数据
└── src/day1/
    ├── __init__.py         # 模块导出
    ├── config.py           # 环境变量配置
    ├── settings.py         # LlamaIndex 全局设置
    ├── 01_quickstart.py    # 最简 RAG 示例
    ├── 02_local_model.py   # 本地模型配置
    └── 03_chat.py          # 多轮对话功能
```

---

## ❓ 常见问题

### Q1: Ollama 连接失败

```
❌ 无法连接到 Ollama 服务: http://127.0.0.1:11434
```

**解决方案**：
```bash
# 启动 Ollama 服务
ollama serve
```

### Q2: 模型未找到

**解决方案**：
```bash
# 下载所需模型
ollama pull qwen3:8b
ollama pull bge-m3
```

### Q3: 首次运行很慢

这是正常的！首次运行需要：
1. 下载 Python 依赖
2. 加载模型到内存
3. 计算文档的向量嵌入

后续运行会快很多。

### Q4: macOS 上出现 502 Bad Gateway 错误

**原因**：httpx 库默认优先使用 IPv6，但 Ollama 服务只监听 IPv4。

**解决方案**：确保 `.env` 中使用 `127.0.0.1` 而不是 `localhost`：
```bash
OLLAMA_BASE_URL=http://127.0.0.1:11434
```

本项目代码已内置 IPv4 修复，无需额外配置。

---

## 📦 今日收获

完成 Day 1 后，你已经：

- ✅ **理解 RAG 原理**：知道为什么需要 RAG，以及它如何工作
- ✅ **掌握核心概念**：Document、Node、Index、Embedding
- ✅ **配置本地模型**：使用 Ollama + qwen3 + bge-m3
- ✅ **构建问答系统**：用 5 行代码实现 RAG
- ✅ **实现多轮对话**：Query Engine vs Chat Engine 的区别

---

## 🔗 下一步

[Day 2：数据加载 - 处理 PDF、网页、API 和数据库](../day2/README.md)

在 Day 2，我们将学习：
- 从 PDF 文件加载数据
- 抓取网页内容
- 调用 REST API
- 连接数据库
- 多数据源整合

