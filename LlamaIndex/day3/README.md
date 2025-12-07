# Day 3：检索优化 - 提升回答准确率

## 🎯 学习目标

掌握 RAG 优化技巧，解决"检索不准、回答不对"的问题

## ⏱️ 预计时长

约 4 小时

## 📋 前置要求

1. 完成 Day 1 和 Day 2 的学习
2. Ollama 服务运行中（qwen3:8b, bge-m3:latest）
3. 了解基本的 RAG 流程

## 🚀 快速开始

```bash
# 进入 day3 目录
cd LlamaIndex/day3

# 安装依赖
uv sync

# 运行示例
uv run python src/day3/01_debug_retrieval.py
```

## 📚 内容导航

| 序号 | 文件 | 内容 | 时长 |
|-----|------|------|------|
| 01 | debug_retrieval.py | 检索调试与参数调优 | 30min |
| 02 | hybrid_search.py | 混合检索策略 | 45min |
| 03 | reranker.py | 重排序优化 | 40min |
| 04 | query_transform.py | 查询转换技术 | 35min |
| 05 | response_synthesis.py | 响应合成优化 | 30min |
| 06 | evaluation.py | 效果评估 | 40min |

## 🔑 核心知识点

### 1. 检索调试三板斧

```python
# 1. 查看检索结果
retriever = index.as_retriever(similarity_top_k=5)
nodes = retriever.retrieve(query)
for node in nodes:
    print(f"分数: {node.score}, 内容: {node.text[:100]}")

# 2. 调整 top_k
# top_k=1-3: 精确问答
# top_k=3-5: 一般问答  
# top_k=5-10: 复杂问题

# 3. 判断问题类型
# 检索问题：结果不包含答案 → 优化检索
# 生成问题：结果正确但回答错 → 优化生成
```

### 2. 混合检索

```python
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.retrievers.bm25 import BM25Retriever

# 向量检索 + BM25 关键词检索
fusion_retriever = QueryFusionRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    mode="reciprocal_rerank",
)
```

### 3. 重排序

```python
from llama_index.core.postprocessor import SentenceTransformerRerank

reranker = SentenceTransformerRerank(
    model="cross-encoder/ms-marco-MiniLM-L-6-v2",
    top_n=3,
)

query_engine = index.as_query_engine(
    similarity_top_k=10,  # 召回更多
    node_postprocessors=[reranker],
)
```

### 4. 查询转换 (HyDE)

```python
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.query_engine import TransformQueryEngine

hyde = HyDEQueryTransform(include_original=True)
hyde_engine = TransformQueryEngine(base_engine, query_transform=hyde)
```

### 5. 响应模式

```python
from llama_index.core.response_synthesizers import ResponseMode

# COMPACT: 默认，速度和效果平衡
# REFINE: 逐步精炼，更准确但较慢
# TREE_SUMMARIZE: 适合大量检索结果
query_engine = index.as_query_engine(
    response_mode=ResponseMode.REFINE
)
```

## 📁 项目结构

```
day3/
├── pyproject.toml
├── README.md
├── data/
│   ├── knowledge_base.txt
│   ├── faq.txt
│   └── best_practices.txt
├── storage/
└── src/day3/
    ├── __init__.py
    ├── config.py
    ├── settings.py
    ├── 01_debug_retrieval.py
    ├── 02_hybrid_search.py
    ├── 03_reranker.py
    ├── 04_query_transform.py
    ├── 05_response_synthesis.py
    └── 06_evaluation.py
```

## 💡 优化策略总结

| 问题 | 优化方法 | 效果 |
|------|----------|------|
| 检索不相关 | 混合检索 | ⭐⭐⭐⭐ |
| 排名不准 | Reranker | ⭐⭐⭐⭐⭐ |
| 查询模糊 | 查询转换 | ⭐⭐⭐ |
| 回答不完整 | REFINE 模式 | ⭐⭐⭐⭐ |
| 回答冗长 | 自定义模板 | ⭐⭐⭐ |

## ❓ 常见问题

**Q: Reranker 模型下载慢？**
A: 首次运行需下载模型，可配置镜像或提前下载

**Q: 混合检索后分数怎么理解？**
A: 融合后的分数是归一化的相对分数，不同策略的分数不能直接比较

**Q: 如何选择优化策略？**
A: 先调试定位问题，然后针对性选择。推荐组合：混合检索 + Reranker

## 📈 今日收获

完成 Day 3 后，你将掌握：

- ✅ 检索问题诊断与调试技巧
- ✅ 混合检索策略（向量 + BM25）
- ✅ Reranker 重排序技术
- ✅ 查询转换（改写、HyDE、分解）
- ✅ 响应合成模式选择
- ✅ RAG 效果评估方法

## ➡️ 下一步

Day 4 将学习 **智能代理（Agent）**：
- Agent 概念与能力
- 自定义工具开发
- RAG as Tool
- Workflow 编排

