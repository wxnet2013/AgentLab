"""
Day 2 - 06_persistence.py
=========================
索引持久化

运行方式：
    cd LlamaIndex/day2
    uv run python src/day2/06_persistence.py

学习要点：
    1. 保存索引到本地
    2. 加载已有索引
    3. 增量更新策略
    4. 不同存储后端
"""

import shutil
from pathlib import Path

from llama_index.core import (
    Document,
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage,
    SimpleDirectoryReader,
)

from day2.config import Config
from day2.settings import init_settings, check_ollama_connection


def create_sample_documents():
    """创建示例文档"""
    return [
        Document(
            text="LlamaIndex 是一个用于构建 LLM 应用的数据框架。它提供了数据加载、索引构建、查询引擎等核心功能。",
            metadata={"source": "doc1", "category": "framework"}
        ),
        Document(
            text="RAG（检索增强生成）是一种结合信息检索和文本生成的技术。通过检索知识库中的相关内容来增强 LLM 的回答。",
            metadata={"source": "doc2", "category": "technique"}
        ),
        Document(
            text="向量数据库用于存储和检索高维向量。常见的向量数据库包括 Chroma、Milvus、Pinecone 等。",
            metadata={"source": "doc3", "category": "database"}
        ),
    ]


def demo_save_index():
    """演示保存索引"""
    
    print("\n【1. 保存索引到本地】")
    print("-" * 40)
    
    # 创建索引
    documents = create_sample_documents()
    print(f"创建索引（{len(documents)} 个文档）...")
    
    index = VectorStoreIndex.from_documents(documents)
    
    # 保存到本地
    persist_dir = Config.STORAGE_DIR / "demo_index"
    
    # 清理旧数据
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
    
    persist_dir.mkdir(parents=True, exist_ok=True)
    
    index.storage_context.persist(persist_dir=str(persist_dir))
    
    print(f"✅ 索引已保存到: {persist_dir}")
    
    # 查看生成的文件
    print("\n生成的文件:")
    for file in persist_dir.iterdir():
        size = file.stat().st_size
        print(f"  - {file.name} ({size} bytes)")
    
    return persist_dir


def demo_load_index(persist_dir: Path):
    """演示加载索引"""
    
    print("\n【2. 加载已有索引】")
    print("-" * 40)
    
    print(f"从 {persist_dir} 加载索引...")
    
    # 加载存储上下文
    storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
    
    # 从存储加载索引
    index = load_index_from_storage(storage_context)
    
    print("✅ 索引加载成功")
    
    # 验证索引可用
    query_engine = index.as_query_engine()
    response = query_engine.query("什么是 RAG？")
    
    print(f"\n验证查询: 什么是 RAG？")
    print(f"回答: {response}")
    
    return index


def demo_incremental_update():
    """演示增量更新"""
    
    print("\n【3. 增量更新索引】")
    print("-" * 40)
    
    persist_dir = Config.STORAGE_DIR / "incremental_index"
    
    # 清理旧数据
    if persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始文档
    initial_docs = [
        Document(text="文档 1: LlamaIndex 入门介绍", metadata={"id": "1"}),
        Document(text="文档 2: RAG 技术原理", metadata={"id": "2"}),
    ]
    
    print("创建初始索引（2 个文档）...")
    index = VectorStoreIndex.from_documents(initial_docs)
    index.storage_context.persist(persist_dir=str(persist_dir))
    
    # 验证初始状态
    query_engine = index.as_query_engine()
    print(f"  初始文档数: {len(list(index.docstore.docs.values()))}")
    
    # 加载并添加新文档
    print("\n加载索引并添加新文档...")
    storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
    index = load_index_from_storage(storage_context)
    
    # 添加新文档
    new_docs = [
        Document(text="文档 3: 向量数据库选型指南", metadata={"id": "3"}),
        Document(text="文档 4: Embedding 模型对比", metadata={"id": "4"}),
    ]
    
    for doc in new_docs:
        index.insert(doc)
    
    # 保存更新
    index.storage_context.persist(persist_dir=str(persist_dir))
    
    print(f"  更新后文档数: {len(list(index.docstore.docs.values()))}")
    print("✅ 增量更新完成")
    
    # 验证新文档可检索
    query_engine = index.as_query_engine()
    response = query_engine.query("向量数据库")
    print(f"\n验证查询: 向量数据库")
    print(f"回答: {response}")


def demo_refresh_documents():
    """演示刷新文档"""
    
    print("\n【4. 刷新/删除文档】")
    print("-" * 40)
    
    # 创建带 doc_id 的文档
    documents = [
        Document(
            text="版本 1: LlamaIndex 基础功能介绍",
            doc_id="doc_001",
            metadata={"version": 1}
        ),
        Document(
            text="版本 1: RAG 入门教程",
            doc_id="doc_002", 
            metadata={"version": 1}
        ),
    ]
    
    print("创建初始索引...")
    index = VectorStoreIndex.from_documents(documents)
    
    # 查询初始版本
    query_engine = index.as_query_engine()
    response = query_engine.query("LlamaIndex 功能")
    print(f"初始查询结果: {response}")
    
    # 更新文档（使用相同的 doc_id）
    print("\n更新文档内容...")
    updated_doc = Document(
        text="版本 2: LlamaIndex 高级功能介绍，包括 Agent、Workflow 等",
        doc_id="doc_001",  # 相同 ID
        metadata={"version": 2}
    )
    
    # 使用 refresh 更新
    index.refresh_ref_docs([updated_doc])
    
    # 查询更新后版本
    query_engine = index.as_query_engine()
    response = query_engine.query("LlamaIndex 功能")
    print(f"更新后查询结果: {response}")
    
    # 删除文档
    print("\n删除文档 doc_002...")
    index.delete_ref_doc("doc_002")
    
    print(f"删除后文档数: {len(list(index.docstore.docs.values()))}")


def explain_storage_backends():
    """讲解存储后端"""
    
    print("\n【5. 存储后端选择】")
    print("-" * 40)
    
    print("""
LlamaIndex 支持多种存储后端：

1. **本地文件（默认）**
   - 简单易用，适合开发和小规模应用
   - 保存为 JSON 文件
   
   ```python
   index.storage_context.persist(persist_dir="./storage")
   ```

2. **Chroma（推荐）**
   - 轻量级向量数据库
   - 支持持久化和过滤
   
   ```python
   import chromadb
   from llama_index.vector_stores.chroma import ChromaVectorStore
   
   chroma_client = chromadb.PersistentClient(path="./chroma_db")
   vector_store = ChromaVectorStore(chroma_collection=collection)
   ```

3. **Milvus**
   - 高性能，可扩展
   - 适合大规模生产环境

4. **Pinecone**
   - 全托管云服务
   - 开箱即用

存储组件说明：
- docstore.json: 原始文档内容
- index_store.json: 索引结构
- vector_store.json: 向量数据
- graph_store.json: 图结构（如使用）

最佳实践：
1. 开发阶段使用本地文件
2. 生产环境使用专门的向量数据库
3. 定期备份存储目录
4. 使用版本控制追踪索引变化
""")


def main():
    """主函数"""
    
    print("\n" + "=" * 60)
    print("Day 2 - 06_persistence: 索引持久化")
    print("=" * 60)
    
    # 1. 检查 Ollama
    Config.print_config()
    if not check_ollama_connection():
        return
    
    # 2. 初始化设置
    init_settings()
    
    # 3. 保存索引
    persist_dir = demo_save_index()
    
    # 4. 加载索引
    demo_load_index(persist_dir)
    
    # 5. 增量更新
    demo_incremental_update()
    
    # 6. 刷新文档
    demo_refresh_documents()
    
    # 7. 存储后端
    explain_storage_backends()
    
    print("\n" + "=" * 60)
    print("✅ 索引持久化学习完成！")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

