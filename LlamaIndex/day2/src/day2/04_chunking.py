"""
Day 2 - 04_chunking.py
======================
文档切分策略

运行方式：
    cd LlamaIndex/day2
    uv run python src/day2/04_chunking.py

学习要点：
    1. 为什么需要文档切分
    2. chunk_size 和 chunk_overlap 参数
    3. 不同切分器的对比
    4. 如何选择合适的参数
"""

from llama_index.core import Document, Settings
from llama_index.core.node_parser import (
    SentenceSplitter,
    TokenTextSplitter,
    SimpleNodeParser,
)

from day2.config import Config
from day2.settings import init_settings, check_ollama_connection


# 测试用的长文本
SAMPLE_TEXT = """
# LlamaIndex 完整指南

## 第一章：入门基础

LlamaIndex 是一个用于构建大语言模型（LLM）应用的数据框架。它的核心理念是让开发者能够轻松地将私有数据与 LLM 连接起来，构建智能的问答系统、聊天机器人和数据分析工具。

### 1.1 核心概念

在开始使用 LlamaIndex 之前，你需要了解几个核心概念：

1. **Document（文档）**：原始数据的容器。可以是一段文本、一个 PDF 文件的内容、或者从 API 获取的数据。

2. **Node（节点）**：Document 切分后的文本块。这是检索的基本单位。Node 保持了与原始 Document 的关联。

3. **Index（索引）**：可检索的数据结构。最常用的是 VectorStoreIndex，它将文本转换为向量并存储。

4. **Embedding（嵌入）**：将文本转换为高维向量的过程。相似的文本会有相似的向量表示。

### 1.2 工作流程

典型的 LlamaIndex 应用包含以下步骤：

1. 数据加载：从各种来源加载数据，转换为 Document
2. 数据切分：将长文档切分为适当大小的 Node
3. 向量化：使用 Embedding 模型将 Node 转换为向量
4. 索引构建：将向量存储到索引中
5. 查询：用户输入问题，系统检索相关 Node，生成回答

## 第二章：数据加载

LlamaIndex 支持多种数据源的加载，包括本地文件、网页、数据库、API 等。

### 2.1 本地文件

SimpleDirectoryReader 是最常用的文件加载器，支持多种格式。

### 2.2 网页数据

可以使用 WebPageReader 从网页抓取内容。

### 2.3 数据库

支持 SQLite、PostgreSQL、MySQL 等主流数据库。

## 第三章：检索优化

RAG 系统的效果很大程度上取决于检索的准确性。本章介绍几种优化方法。
"""


def demo_why_chunking():
    """演示为什么需要切分"""
    
    print("\n【1. 为什么需要文档切分】")
    print("-" * 40)
    
    print(f"""
原始文档长度: {len(SAMPLE_TEXT)} 字符

为什么要切分？

1. **LLM 上下文限制**
   - 大多数 LLM 有 token 数量限制（如 4K、8K、128K）
   - 需要将长文档切分成小块，选择相关的发送给 LLM

2. **提高检索精度**
   - 长文档可能包含多个主题
   - 切分后可以更精确地匹配用户查询

3. **控制向量表示**
   - Embedding 模型对输入长度有限制
   - 太长的文本会丢失细节信息

4. **优化内存使用**
   - 小块文本更容易处理和缓存
""")


def demo_sentence_splitter():
    """演示 SentenceSplitter"""
    
    print("\n【2. SentenceSplitter - 按句子切分】")
    print("-" * 40)
    
    doc = Document(text=SAMPLE_TEXT)
    
    # 不同的 chunk_size 设置
    configs = [
        {"chunk_size": 256, "chunk_overlap": 20},
        {"chunk_size": 512, "chunk_overlap": 50},
        {"chunk_size": 1024, "chunk_overlap": 100},
    ]
    
    for config in configs:
        splitter = SentenceSplitter(
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
        )
        nodes = splitter.get_nodes_from_documents([doc])
        
        print(f"\nchunk_size={config['chunk_size']}, overlap={config['chunk_overlap']}")
        print(f"  切分结果: {len(nodes)} 个 Node")
        print(f"  平均长度: {sum(len(n.text) for n in nodes) / len(nodes):.0f} 字符")
        
        # 显示第一个 Node
        if nodes:
            print(f"  第一个 Node 预览: {nodes[0].text[:80]}...")


def demo_token_splitter():
    """演示 TokenTextSplitter"""
    
    print("\n【3. TokenTextSplitter - 按 Token 切分】")
    print("-" * 40)
    
    doc = Document(text=SAMPLE_TEXT)
    
    splitter = TokenTextSplitter(
        chunk_size=256,
        chunk_overlap=20,
    )
    nodes = splitter.get_nodes_from_documents([doc])
    
    print(f"按 Token 切分: {len(nodes)} 个 Node")
    print(f"平均长度: {sum(len(n.text) for n in nodes) / len(nodes):.0f} 字符")
    
    # 对比 SentenceSplitter
    sentence_splitter = SentenceSplitter(chunk_size=256, chunk_overlap=20)
    sentence_nodes = sentence_splitter.get_nodes_from_documents([doc])
    
    print(f"\n对比 SentenceSplitter: {len(sentence_nodes)} 个 Node")
    print("""
TokenTextSplitter vs SentenceSplitter:
- TokenTextSplitter: 严格按 token 数量切分，可能切断句子
- SentenceSplitter: 尽量保持句子完整，更自然（推荐）
""")


def demo_overlap_importance():
    """演示 overlap 的重要性"""
    
    print("\n【4. Overlap 的重要性】")
    print("-" * 40)
    
    doc = Document(text=SAMPLE_TEXT)
    
    # 无 overlap
    splitter_no_overlap = SentenceSplitter(chunk_size=256, chunk_overlap=0)
    nodes_no_overlap = splitter_no_overlap.get_nodes_from_documents([doc])
    
    # 有 overlap
    splitter_with_overlap = SentenceSplitter(chunk_size=256, chunk_overlap=50)
    nodes_with_overlap = splitter_with_overlap.get_nodes_from_documents([doc])
    
    print(f"无 overlap: {len(nodes_no_overlap)} 个 Node")
    print(f"有 overlap (50): {len(nodes_with_overlap)} 个 Node")
    
    print("""
Overlap 的作用:

1. **保持上下文连贯**
   - 跨块的信息不会完全丢失
   - 相邻块之间有重叠的内容

2. **提高检索召回率**
   - 查询内容可能正好在边界处
   - 有 overlap 可以增加匹配机会

3. **推荐设置**
   - overlap = chunk_size 的 10-20%
   - 例如 chunk_size=512, overlap=50-100
""")


def demo_global_settings():
    """演示全局切分设置"""
    
    print("\n【5. 全局切分设置】")
    print("-" * 40)
    
    print(f"""
LlamaIndex 的全局切分设置:

```python
from llama_index.core import Settings

# 设置默认切分参数
Settings.chunk_size = 512
Settings.chunk_overlap = 50

# 之后创建索引时会自动使用这些参数
index = VectorStoreIndex.from_documents(documents)
```

当前设置:
- chunk_size: {Settings.chunk_size}
- chunk_overlap: {Settings.chunk_overlap}

选择参数的建议:

| 场景 | chunk_size | chunk_overlap |
|------|-----------|---------------|
| 精确问答 | 256-512 | 20-50 |
| 概要总结 | 1024-2048 | 100-200 |
| 代码搜索 | 512-1024 | 50-100 |
| 对话聊天 | 256-512 | 30-60 |
""")


def main():
    """主函数"""
    
    print("\n" + "=" * 60)
    print("Day 2 - 04_chunking: 文档切分策略")
    print("=" * 60)
    
    # 1. 检查 Ollama
    Config.print_config()
    if not check_ollama_connection():
        return
    
    # 2. 初始化设置
    init_settings()
    
    # 3. 为什么需要切分
    demo_why_chunking()
    
    # 4. SentenceSplitter 演示
    demo_sentence_splitter()
    
    # 5. TokenTextSplitter 演示
    demo_token_splitter()
    
    # 6. Overlap 重要性
    demo_overlap_importance()
    
    # 7. 全局设置
    demo_global_settings()
    
    print("\n" + "=" * 60)
    print("✅ 文档切分学习完成！")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

