# Day 2：数据加载 - 多源数据处理

> 🎯 **目标**：掌握多种数据源的加载，构建整合多系统数据的知识库

---

## 📖 前言

欢迎来到「五天上手 LlamaIndex」系列的第二天！

今天我们将学习如何从各种数据源加载数据，包括：
- 📄 PDF 文档和本地文件
- 🌐 网页内容抓取
- 🗄️ 数据库连接
- ✂️ 文档切分策略
- 🏷️ 元数据管理
- 💾 索引持久化

完成今天的学习后，你将能够构建一个整合多种数据源的企业级知识库。

---

## 🛠️ 环境准备

### 安装依赖

```bash
cd LlamaIndex/day2
uv sync
```

### 生成测试数据

```bash
uv run python data/init_test_data.py
```

这将创建 SQLite 数据库和其他测试数据。

---

## 📚 内容导航

| 序号 | 文件 | 内容 | 时长 |
|:---:|------|------|:---:|
| 01 | [01_pdf_loader.py](src/day2/01_pdf_loader.py) | PDF 文档加载 | 35min |
| 02 | [02_web_loader.py](src/day2/02_web_loader.py) | 网页内容抓取 | 30min |
| 03 | [03_database_loader.py](src/day2/03_database_loader.py) | 数据库连接 | 30min |
| 04 | [04_chunking.py](src/day2/04_chunking.py) | 文档切分策略 | 35min |
| 05 | [05_metadata.py](src/day2/05_metadata.py) | 元数据管理 | 30min |
| 06 | [06_persistence.py](src/day2/06_persistence.py) | 索引持久化 | 25min |
| 07 | [07_multi_source.py](src/day2/07_multi_source.py) | 多源知识库实战 | 40min |

---

## 🚀 快速开始

```bash
# 生成测试数据
uv run python data/init_test_data.py

# 运行各示例
uv run python src/day2/01_pdf_loader.py
uv run python src/day2/02_web_loader.py
uv run python src/day2/03_database_loader.py
uv run python src/day2/04_chunking.py
uv run python src/day2/05_metadata.py
uv run python src/day2/06_persistence.py
uv run python src/day2/07_multi_source.py
```

---

## 📝 核心知识点

### 1. 数据加载器（Readers）

```
┌─────────────────────────────────────────────────────────────┐
│                    LlamaIndex 数据加载器                     │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  SimpleDirectoryReader ──▶ 本地文件 (TXT, PDF, MD, JSON)    │
│                                                             │
│  WebPageReader ──────────▶ 网页内容                          │
│                                                             │
│  DatabaseReader ─────────▶ 数据库 (SQLite, PostgreSQL)      │
│                                                             │
│  自定义 Reader ──────────▶ API, 特殊格式                     │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 2. 文档切分

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| chunk_size | 每个块的最大字符数 | 256-1024 |
| chunk_overlap | 相邻块的重叠字符数 | chunk_size 的 10-20% |

```python
from llama_index.core.node_parser import SentenceSplitter

splitter = SentenceSplitter(
    chunk_size=512,
    chunk_overlap=50,
)
nodes = splitter.get_nodes_from_documents(documents)
```

### 3. 元数据管理

```python
# 创建带元数据的文档
doc = Document(
    text="文档内容...",
    metadata={
        "source": "pdf",
        "category": "技术",
        "author": "张三",
        "created_at": "2024-01-01",
    }
)

# 按元数据过滤检索
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter

filters = MetadataFilters(
    filters=[
        MetadataFilter(key="source", value="pdf"),
    ]
)
retriever = index.as_retriever(filters=filters)
```

### 4. 索引持久化

```python
# 保存索引
index.storage_context.persist(persist_dir="./storage")

# 加载索引
from llama_index.core import StorageContext, load_index_from_storage

storage_context = StorageContext.from_defaults(persist_dir="./storage")
index = load_index_from_storage(storage_context)
```

---

## 📁 项目结构

```
day2/
├── pyproject.toml              # uv 项目配置
├── README.md                   # 本文档
├── data/
│   ├── sample.txt              # 测试文档
│   ├── sample.db               # SQLite 数据库（运行 init 生成）
│   ├── init_test_data.py       # 测试数据生成脚本
│   └── articles/               # 文章目录
│       ├── article1.txt
│       └── article2.txt
├── storage/                    # 持久化索引目录
└── src/day2/
    ├── __init__.py
    ├── config.py               # 环境变量配置
    ├── settings.py             # LlamaIndex 设置
    ├── 01_pdf_loader.py
    ├── 02_web_loader.py
    ├── 03_database_loader.py
    ├── 04_chunking.py
    ├── 05_metadata.py
    ├── 06_persistence.py
    └── 07_multi_source.py
```

---

## ❓ 常见问题

### Q1: 数据库文件不存在

**解决方案**：
```bash
uv run python data/init_test_data.py
```

### Q2: PDF 加载中文乱码

**解决方案**：
- 确保 PDF 内嵌中文字体
- 使用 `pypdf` 的中文支持
- 复杂 PDF 考虑使用 LlamaParse

### Q3: 网页抓取失败

**可能原因**：
- 网络问题
- 网站反爬虫机制
- 动态渲染页面

**解决方案**：
- 检查网络连接
- 添加合适的 User-Agent
- 动态页面使用 Playwright/Selenium

### Q4: 索引加载失败

**解决方案**：
- 确保 persist_dir 路径正确
- 检查存储文件是否完整
- 确保 LlamaIndex 版本一致

---

## 📦 今日收获

完成 Day 2 后，你已经：

- ✅ **多源数据加载**：PDF、网页、数据库、API
- ✅ **文档切分**：理解 chunk_size 和 chunk_overlap
- ✅ **元数据管理**：添加和使用元数据过滤
- ✅ **索引持久化**：保存和加载索引
- ✅ **综合实战**：构建多源知识库

---

## 🔗 下一步

[Day 3：检索优化 - 提升回答准确率](../day3/README.md)

在 Day 3，我们将学习：
- 检索参数调优
- 混合检索策略
- Reranker 重排序
- 查询转换技术
- 检索效果评估

