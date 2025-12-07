"""
Day 3 - 02_hybrid_search: 混合检索策略

学习内容：
1. 语义检索 vs 关键词检索的区别
2. BM25 检索器使用
3. QueryFusionRetriever 融合检索
4. 效果对比实验
"""

from pathlib import Path

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.retrievers.bm25 import BM25Retriever

from day3.config import Config
from day3.settings import init_settings, check_ollama_connection


def print_separator(title: str):
    print(f"\n{'=' * 60}")
    print(f"Day 3 - 02_hybrid_search: {title}")
    print('=' * 60)


def print_section(title: str):
    print(f"\n【{title}】")
    print("-" * 40)


def show_results(nodes: list[NodeWithScore], limit: int = 3):
    """展示检索结果"""
    for i, node in enumerate(nodes[:limit], 1):
        score = f"{node.score:.4f}" if node.score else "N/A"
        content = node.node.get_content()[:80].replace("\n", " ")
        print(f"  [{i}] 分数: {score} | {content}...")


def demo_semantic_vs_keyword():
    """演示语义检索与关键词检索的区别"""
    print_section("1. 语义检索 vs 关键词检索")
    
    # 加载文档
    documents = SimpleDirectoryReader(str(Config.DATA_DIR)).load_data()
    print(f"加载了 {len(documents)} 个文档")
    
    # 创建向量索引
    vector_index = VectorStoreIndex.from_documents(documents)
    vector_retriever = vector_index.as_retriever(similarity_top_k=3)
    
    # 创建 BM25 检索器
    nodes = vector_index.docstore.docs.values()
    bm25_retriever = BM25Retriever.from_defaults(
        nodes=list(nodes),
        similarity_top_k=3
    )
    
    # 测试查询
    queries = [
        "如何提升检索效果",  # 语义查询
        "VectorStoreIndex",   # 关键词查询
        "处理中文分词问题",   # 混合查询
    ]
    
    for query in queries:
        print(f"\n查询: {query}")
        
        print("\n  [向量检索]")
        vector_results = vector_retriever.retrieve(query)
        show_results(vector_results)
        
        print("\n  [BM25 检索]")
        bm25_results = bm25_retriever.retrieve(query)
        show_results(bm25_results)
    
    print("\n💡 两种检索的特点:")
    print("  向量检索: 理解语义，能处理同义词和语义相似")
    print("  BM25检索: 精确匹配关键词，对专有名词效果好")


def demo_query_fusion():
    """演示 QueryFusionRetriever 融合检索"""
    print_section("2. QueryFusionRetriever 融合检索")
    
    documents = SimpleDirectoryReader(str(Config.DATA_DIR)).load_data()
    
    # 创建向量索引和检索器
    vector_index = VectorStoreIndex.from_documents(documents)
    vector_retriever = vector_index.as_retriever(similarity_top_k=5)
    
    # 创建 BM25 检索器
    nodes = list(vector_index.docstore.docs.values())
    bm25_retriever = BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=5
    )
    
    # 创建融合检索器
    fusion_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        num_queries=1,  # 不生成额外查询
        mode="reciprocal_rerank",  # 倒数排名融合
        use_async=False,
    )
    
    query = "如何优化 RAG 系统的检索效果"
    print(f"查询: {query}\n")
    
    print("[向量检索结果]")
    show_results(vector_retriever.retrieve(query))
    
    print("\n[BM25 检索结果]")
    show_results(bm25_retriever.retrieve(query))
    
    print("\n[融合检索结果]")
    fusion_results = fusion_retriever.retrieve(query)
    show_results(fusion_results)
    
    print("\n💡 融合模式说明:")
    print("  reciprocal_rerank: 倒数排名融合，综合考虑多个检索器的排名")
    print("  simple: 简单合并去重")
    print("  dist_based_score: 基于距离的分数归一化")


def demo_comparison():
    """对比不同检索策略的效果"""
    print_section("3. 检索策略效果对比")
    
    documents = SimpleDirectoryReader(str(Config.DATA_DIR)).load_data()
    vector_index = VectorStoreIndex.from_documents(documents)
    
    vector_retriever = vector_index.as_retriever(similarity_top_k=5)
    nodes = list(vector_index.docstore.docs.values())
    bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=5)
    
    fusion_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False,
    )
    
    # 创建查询引擎并测试
    query_engine = vector_index.as_query_engine()
    
    test_queries = [
        "LlamaIndex 有哪些索引类型？",
        "如何处理 PDF 中的表格？",
        "BM25 检索器怎么使用？",
    ]
    
    print("使用融合检索回答问题:\n")
    for query in test_queries:
        fusion_results = fusion_retriever.retrieve(query)
        
        # 构建上下文
        context = "\n\n".join([n.node.get_content() for n in fusion_results[:3]])
        
        print(f"Q: {query}")
        response = query_engine.query(query)
        print(f"A: {str(response)[:200]}...")
        print()


def demo_best_practices():
    """混合检索最佳实践"""
    print_section("4. 混合检索最佳实践")
    
    print("""
混合检索配置建议：

1. 【召回阶段】
   - 向量检索: similarity_top_k = 10-20
   - BM25检索: similarity_top_k = 10-20
   - 融合后取 top_k = 5-10

2. 【场景选择】
   - 纯语义场景（如聊天）: 向量检索为主
   - 精确术语场景（如技术文档）: BM25 权重更高
   - 通用场景: 两者均衡融合

3. 【性能优化】
   - 预计算 BM25 语料库统计
   - 向量索引使用持久化存储
   - 考虑使用 async 模式

4. 【进阶优化】
   - 添加 Reranker 进一步优化排序
   - 使用查询扩展增加召回
   - 根据数据特点调整分词器
""")


def main():
    print_separator("混合检索策略")
    
    Config.print_config()
    Config.ensure_dirs()
    init_settings()
    
    demo_semantic_vs_keyword()
    demo_query_fusion()
    demo_comparison()
    demo_best_practices()
    
    print("\n" + "=" * 60)
    print("✅ 混合检索学习完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

