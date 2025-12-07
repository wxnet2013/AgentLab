"""
Day 2 - 07_multi_source.py
==========================
多源知识库综合实战

运行方式：
    cd LlamaIndex/day2
    uv run python data/init_test_data.py  # 先生成测试数据
    uv run python src/day2/07_multi_source.py

学习要点：
    1. 整合多种数据源
    2. 统一元数据规范
    3. 按来源过滤查询
    4. 完整的知识库构建流程
"""

import sqlite3
import shutil
from pathlib import Path
from typing import List
from datetime import datetime

from llama_index.core import (
    Document,
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage,
    SimpleDirectoryReader,
)
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter, FilterOperator

from day2.config import Config
from day2.settings import init_settings, check_ollama_connection


def load_from_files() -> List[Document]:
    """从文件加载数据"""
    
    print("\n  📁 加载本地文件...")
    
    documents = SimpleDirectoryReader(
        input_dir=str(Config.DATA_DIR),
        recursive=True,
        required_exts=[".txt"],
        exclude=["init_test_data.py"],
    ).load_data()
    
    # 统一元数据
    for doc in documents:
        doc.metadata["source_type"] = "file"
        doc.metadata["indexed_at"] = datetime.now().isoformat()
        # 从文件路径提取分类
        file_path = doc.metadata.get("file_path", "")
        if "articles" in file_path:
            doc.metadata["category"] = "article"
        else:
            doc.metadata["category"] = "documentation"
    
    print(f"     加载了 {len(documents)} 个文件")
    return documents


def load_from_database() -> List[Document]:
    """从数据库加载数据"""
    
    print("\n  🗄️ 加载数据库数据...")
    
    db_path = Config.DATA_DIR / "sample.db"
    
    if not db_path.exists():
        print("     ⚠️ 数据库不存在，请先运行 init_test_data.py")
        return []
    
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    documents = []
    
    # 加载产品数据
    cursor.execute("SELECT * FROM products")
    for row in cursor.fetchall():
        doc = Document(
            text=f"产品名称: {row['name']}\n产品描述: {row['description']}",
            metadata={
                "source_type": "database",
                "table": "products",
                "category": "product",
                "product_id": row["id"],
                "price": row["price"],
                "indexed_at": datetime.now().isoformat(),
            }
        )
        documents.append(doc)
    
    # 加载文章数据
    cursor.execute("SELECT * FROM articles")
    for row in cursor.fetchall():
        doc = Document(
            text=f"标题: {row['title']}\n内容: {row['content']}",
            metadata={
                "source_type": "database",
                "table": "articles",
                "category": "article",
                "author": row["author"],
                "published_at": row["published_at"],
                "indexed_at": datetime.now().isoformat(),
            }
        )
        documents.append(doc)
    
    conn.close()
    
    print(f"     加载了 {len(documents)} 条数据库记录")
    return documents


def load_from_api() -> List[Document]:
    """模拟从 API 加载数据"""
    
    print("\n  🌐 加载 API 数据...")
    
    # 模拟 API 数据
    api_data = [
        {
            "title": "LlamaIndex 最新版本发布",
            "content": "LlamaIndex 0.11 版本正式发布，新增 Workflow 功能，支持更灵活的流程编排。",
            "author": "官方",
            "date": "2024-06-01",
        },
        {
            "title": "RAG 最佳实践总结",
            "content": "本文总结了在生产环境中使用 RAG 的 10 个最佳实践，包括数据处理、检索优化和提示工程。",
            "author": "社区",
            "date": "2024-06-15",
        },
    ]
    
    documents = []
    for item in api_data:
        doc = Document(
            text=f"标题: {item['title']}\n内容: {item['content']}",
            metadata={
                "source_type": "api",
                "category": "news",
                "author": item["author"],
                "published_at": item["date"],
                "indexed_at": datetime.now().isoformat(),
            }
        )
        documents.append(doc)
    
    print(f"     加载了 {len(documents)} 条 API 数据")
    return documents


def build_multi_source_index() -> VectorStoreIndex:
    """构建多源知识库索引"""
    
    print("\n【1. 构建多源知识库】")
    print("=" * 40)
    
    # 从各来源加载数据
    all_documents = []
    
    file_docs = load_from_files()
    all_documents.extend(file_docs)
    
    db_docs = load_from_database()
    all_documents.extend(db_docs)
    
    api_docs = load_from_api()
    all_documents.extend(api_docs)
    
    print(f"\n  📊 总计: {len(all_documents)} 个文档")
    
    # 统计各来源数量
    source_counts = {}
    for doc in all_documents:
        source = doc.metadata.get("source_type", "unknown")
        source_counts[source] = source_counts.get(source, 0) + 1
    
    print("  来源分布:")
    for source, count in source_counts.items():
        print(f"    - {source}: {count} 个")
    
    # 创建索引
    print("\n  🔨 创建向量索引...")
    index = VectorStoreIndex.from_documents(all_documents)
    print("  ✅ 索引创建完成")
    
    return index


def demo_filtered_query(index: VectorStoreIndex):
    """演示按来源过滤查询"""
    
    print("\n【2. 按来源过滤查询】")
    print("=" * 40)
    
    query = "RAG 相关内容"
    
    # 查询所有来源
    print(f"\n--- 查询所有来源: {query} ---")
    query_engine = index.as_query_engine(similarity_top_k=3)
    response = query_engine.query(query)
    print(f"回答: {response}")
    print("来源:")
    for node in response.source_nodes:
        print(f"  - [{node.metadata.get('source_type')}] {node.text[:40]}...")
    
    # 只查询文件来源
    print(f"\n--- 只查询文件来源: {query} ---")
    filters = MetadataFilters(
        filters=[MetadataFilter(key="source_type", value="file", operator=FilterOperator.EQ)]
    )
    query_engine = index.as_query_engine(filters=filters, similarity_top_k=3)
    response = query_engine.query(query)
    print(f"回答: {response}")
    
    # 只查询数据库来源
    print(f"\n--- 只查询数据库来源: {query} ---")
    filters = MetadataFilters(
        filters=[MetadataFilter(key="source_type", value="database", operator=FilterOperator.EQ)]
    )
    query_engine = index.as_query_engine(filters=filters, similarity_top_k=3)
    response = query_engine.query(query)
    print(f"回答: {response}")


def demo_category_query(index: VectorStoreIndex):
    """演示按分类查询"""
    
    print("\n【3. 按分类查询】")
    print("=" * 40)
    
    # 只查询产品分类
    print("\n--- 查询产品信息 ---")
    filters = MetadataFilters(
        filters=[MetadataFilter(key="category", value="product", operator=FilterOperator.EQ)]
    )
    query_engine = index.as_query_engine(filters=filters, similarity_top_k=3)
    response = query_engine.query("有什么产品推荐？")
    print(f"回答: {response}")
    
    # 只查询文章分类
    print("\n--- 查询文章内容 ---")
    filters = MetadataFilters(
        filters=[MetadataFilter(key="category", value="article", operator=FilterOperator.EQ)]
    )
    query_engine = index.as_query_engine(filters=filters, similarity_top_k=3)
    response = query_engine.query("有哪些技术文章？")
    print(f"回答: {response}")


def persist_and_reload(index: VectorStoreIndex):
    """持久化并重新加载"""
    
    print("\n【4. 持久化索引】")
    print("=" * 40)
    
    persist_dir = Config.STORAGE_DIR / "multi_source_index"
    
    # 清理旧数据
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存
    print(f"  保存索引到: {persist_dir}")
    index.storage_context.persist(persist_dir=str(persist_dir))
    print("  ✅ 保存完成")
    
    # 重新加载
    print("\n  重新加载索引...")
    storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
    loaded_index = load_index_from_storage(storage_context)
    print("  ✅ 加载完成")
    
    # 验证
    query_engine = loaded_index.as_query_engine()
    response = query_engine.query("LlamaIndex 是什么？")
    print(f"\n  验证查询: LlamaIndex 是什么？")
    print(f"  回答: {response}")


def main():
    """主函数"""
    
    print("\n" + "=" * 60)
    print("Day 2 - 07_multi_source: 多源知识库综合实战")
    print("=" * 60)
    
    # 1. 检查 Ollama
    Config.print_config()
    if not check_ollama_connection():
        return
    
    # 2. 初始化设置
    init_settings()
    
    # 3. 构建多源索引
    index = build_multi_source_index()
    
    # 4. 按来源过滤查询
    demo_filtered_query(index)
    
    # 5. 按分类查询
    demo_category_query(index)
    
    # 6. 持久化
    persist_and_reload(index)
    
    print("\n" + "=" * 60)
    print("✅ 多源知识库实战完成！")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

