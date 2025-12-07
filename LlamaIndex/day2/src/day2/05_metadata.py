"""
Day 2 - 05_metadata.py
======================
元数据管理

运行方式：
    cd LlamaIndex/day2
    uv run python src/day2/05_metadata.py

学习要点：
    1. 元数据的作用和重要性
    2. 添加自定义元数据
    3. 元数据过滤检索
    4. 元数据在 RAG 中的应用
"""

from datetime import datetime
from typing import List

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.vector_stores import (
    MetadataFilters,
    MetadataFilter,
    FilterOperator,
)

from day2.config import Config
from day2.settings import init_settings, check_ollama_connection


def create_sample_documents() -> List[Document]:
    """创建带丰富元数据的示例文档"""
    
    documents = [
        Document(
            text="LlamaIndex 是一个用于构建 LLM 应用的数据框架。它提供了数据加载、索引构建、查询引擎等核心功能，帮助开发者快速构建 RAG 系统。",
            metadata={
                "source": "documentation",
                "category": "framework",
                "language": "zh",
                "created_at": "2024-01-15",
                "author": "LlamaIndex Team",
                "version": "0.10",
            }
        ),
        Document(
            text="RAG（检索增强生成）是一种结合信息检索和文本生成的技术。通过从知识库检索相关内容，可以让 LLM 生成更准确的回答。",
            metadata={
                "source": "blog",
                "category": "tutorial",
                "language": "zh",
                "created_at": "2024-02-20",
                "author": "张三",
                "tags": ["RAG", "LLM", "NLP"],
            }
        ),
        Document(
            text="Vector databases are specialized systems for storing and querying high-dimensional vectors. Popular options include Chroma, Milvus, and Pinecone.",
            metadata={
                "source": "documentation",
                "category": "database",
                "language": "en",
                "created_at": "2024-03-10",
                "author": "Vector DB Team",
            }
        ),
        Document(
            text="Embedding 模型将文本转换为向量表示。常用的中文 Embedding 模型包括 BGE、M3E、Text2Vec 等。选择合适的模型对 RAG 效果至关重要。",
            metadata={
                "source": "blog",
                "category": "model",
                "language": "zh",
                "created_at": "2024-04-05",
                "author": "李四",
                "tags": ["Embedding", "NLP"],
            }
        ),
        Document(
            text="LlamaIndex supports multiple LLM providers including OpenAI, Anthropic, and local models via Ollama. This flexibility allows developers to choose the best model for their use case.",
            metadata={
                "source": "documentation",
                "category": "integration",
                "language": "en",
                "created_at": "2024-05-01",
                "author": "LlamaIndex Team",
                "version": "0.11",
            }
        ),
    ]
    
    return documents


def demo_metadata_basics():
    """演示元数据基础"""
    
    print("\n【1. 元数据基础】")
    print("-" * 40)
    
    documents = create_sample_documents()
    
    print(f"创建了 {len(documents)} 个文档\n")
    
    for i, doc in enumerate(documents):
        print(f"文档 {i + 1}:")
        print(f"  文本预览: {doc.text[:50]}...")
        print(f"  元数据: {doc.metadata}")
        print()


def demo_metadata_filtering():
    """演示元数据过滤"""
    
    print("\n【2. 元数据过滤检索】")
    print("-" * 40)
    
    documents = create_sample_documents()
    index = VectorStoreIndex.from_documents(documents)
    
    # 过滤条件 1：只检索中文文档
    print("\n--- 过滤: language = 'zh' ---")
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="language", value="zh", operator=FilterOperator.EQ),
        ]
    )
    
    retriever = index.as_retriever(filters=filters)
    nodes = retriever.retrieve("什么是 RAG？")
    
    print(f"检索到 {len(nodes)} 个结果:")
    for node in nodes:
        print(f"  - [{node.metadata.get('language')}] {node.text[:40]}...")
    
    # 过滤条件 2：只检索文档类型
    print("\n--- 过滤: source = 'documentation' ---")
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="source", value="documentation", operator=FilterOperator.EQ),
        ]
    )
    
    retriever = index.as_retriever(filters=filters)
    nodes = retriever.retrieve("LlamaIndex features")
    
    print(f"检索到 {len(nodes)} 个结果:")
    for node in nodes:
        print(f"  - [{node.metadata.get('source')}] {node.text[:40]}...")


def demo_combined_filters():
    """演示组合过滤"""
    
    print("\n【3. 组合过滤条件】")
    print("-" * 40)
    
    documents = create_sample_documents()
    index = VectorStoreIndex.from_documents(documents)
    
    # 组合条件：中文 + blog 来源
    print("\n--- 过滤: language='zh' AND source='blog' ---")
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="language", value="zh", operator=FilterOperator.EQ),
            MetadataFilter(key="source", value="blog", operator=FilterOperator.EQ),
        ],
        condition="and",  # 默认是 AND
    )
    
    retriever = index.as_retriever(filters=filters)
    nodes = retriever.retrieve("介绍")
    
    print(f"检索到 {len(nodes)} 个结果:")
    for node in nodes:
        print(f"  - [{node.metadata.get('source')}/{node.metadata.get('language')}] {node.text[:40]}...")


def demo_query_with_metadata():
    """演示带元数据的查询"""
    
    print("\n【4. 带元数据的查询】")
    print("-" * 40)
    
    documents = create_sample_documents()
    index = VectorStoreIndex.from_documents(documents)
    
    # 创建过滤的查询引擎
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="language", value="zh", operator=FilterOperator.EQ),
        ]
    )
    
    query_engine = index.as_query_engine(
        filters=filters,
        similarity_top_k=2,
    )
    
    query = "什么是 RAG？它有什么作用？"
    print(f"问题: {query}")
    print("(只检索中文文档)\n")
    
    response = query_engine.query(query)
    print(f"回答: {response}")
    
    print("\n来源文档:")
    for node in response.source_nodes:
        print(f"  - 作者: {node.metadata.get('author')}")
        print(f"    来源: {node.metadata.get('source')}")
        print(f"    日期: {node.metadata.get('created_at')}")


def explain_metadata_best_practices():
    """元数据最佳实践"""
    
    print("\n【5. 元数据最佳实践】")
    print("-" * 40)
    
    print("""
元数据设计建议：

1. **标识类元数据**
   - source: 数据来源（pdf, web, api, database）
   - doc_id: 文档唯一标识
   - file_name: 原始文件名

2. **时间类元数据**
   - created_at: 创建时间
   - updated_at: 更新时间
   - indexed_at: 索引时间

3. **分类类元数据**
   - category: 分类
   - tags: 标签列表
   - language: 语言

4. **业务类元数据**
   - author: 作者
   - department: 部门
   - project: 项目

5. **过滤操作符**
   - EQ: 等于
   - NE: 不等于
   - GT/GTE: 大于/大于等于
   - LT/LTE: 小于/小于等于
   - IN: 在列表中
   - CONTAINS: 包含

使用场景：
- 权限控制：按部门或角色过滤
- 时效性：只检索最新文档
- 多语言：按语言过滤
- 来源追溯：显示引用来源
""")


def main():
    """主函数"""
    
    print("\n" + "=" * 60)
    print("Day 2 - 05_metadata: 元数据管理")
    print("=" * 60)
    
    # 1. 检查 Ollama
    Config.print_config()
    if not check_ollama_connection():
        return
    
    # 2. 初始化设置
    init_settings()
    
    # 3. 元数据基础
    demo_metadata_basics()
    
    # 4. 元数据过滤
    demo_metadata_filtering()
    
    # 5. 组合过滤
    demo_combined_filters()
    
    # 6. 带元数据查询
    demo_query_with_metadata()
    
    # 7. 最佳实践
    explain_metadata_best_practices()
    
    print("\n" + "=" * 60)
    print("✅ 元数据管理学习完成！")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

