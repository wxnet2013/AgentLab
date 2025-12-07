"""
Day 3 - 03_reranker: 重排序优化

学习内容：
1. 为什么需要重排序
2. 本地 Reranker 方案（使用 sentence-transformers）
3. 重排序前后效果对比
4. 配置最佳实践
"""

from pathlib import Path

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.schema import NodeWithScore

from day3.config import Config
from day3.settings import init_settings, check_ollama_connection


def print_separator(title: str):
    print(f"\n{'=' * 60}")
    print(f"Day 3 - 03_reranker: {title}")
    print('=' * 60)


def print_section(title: str):
    print(f"\n【{title}】")
    print("-" * 40)


def show_results(nodes: list[NodeWithScore], title: str = "", limit: int = 5):
    """展示检索结果"""
    if title:
        print(f"\n{title}")
    for i, node in enumerate(nodes[:limit], 1):
        score = f"{node.score:.4f}" if node.score else "N/A"
        content = node.node.get_content()[:60].replace("\n", " ")
        print(f"  [{i}] 分数: {score} | {content}...")


def demo_why_rerank():
    """演示为什么需要重排序"""
    print_section("1. 为什么需要重排序")
    
    print("""
重排序的核心思想：

1. 【两阶段检索】
   第一阶段（召回）: 快速检索，获取较多候选（如 top_k=20）
   第二阶段（精排）: 精细排序，保留最相关的（如 top_n=5）

2. 【为什么分两阶段】
   - Embedding 检索速度快，但精度有限
   - Reranker 更精确，但计算成本高
   - 两者结合：速度与精度的平衡

3. 【Reranker 的优势】
   - 直接比较 query 和 document 的相关性
   - Cross-encoder 架构，上下文理解更好
   - 能处理 Embedding 模型遗漏的相关内容

4. 【常用 Reranker 模型】
   - BAAI/bge-reranker-v2-m3: 多语言，本地运行
   - cross-encoder/ms-marco-MiniLM-L-6-v2: 英文效果好
   - Cohere Rerank: API 服务，效果优秀
""")


def demo_sentence_transformer_rerank():
    """演示使用 SentenceTransformerRerank"""
    print_section("2. 使用 SentenceTransformer Reranker")
    
    documents = SimpleDirectoryReader(str(Config.DATA_DIR)).load_data()
    print(f"加载了 {len(documents)} 个文档")
    
    # 创建索引
    index = VectorStoreIndex.from_documents(documents)
    
    # 初次检索（召回更多候选）
    retriever = index.as_retriever(similarity_top_k=10)
    
    query = "如何优化 RAG 系统的检索效果？"
    print(f"\n查询: {query}")
    
    # 第一阶段：向量检索
    initial_results = retriever.retrieve(query)
    show_results(initial_results, "[第一阶段] 向量检索结果 (top 10):", limit=5)
    
    # 创建 Reranker
    print("\n加载 Reranker 模型...")
    reranker = SentenceTransformerRerank(
        model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_n=5,
    )
    
    # 第二阶段：重排序
    reranked_results = reranker.postprocess_nodes(
        initial_results,
        query_str=query
    )
    show_results(reranked_results, "[第二阶段] 重排序后结果 (top 5):")
    
    print("\n💡 观察重排序的效果:")
    print("  - 检查排名是否发生变化")
    print("  - 观察分数分布是否更明显")
    print("  - 评估 top 结果是否更相关")


def demo_rerank_comparison():
    """对比重排序前后的效果"""
    print_section("3. 重排序效果对比")
    
    documents = SimpleDirectoryReader(str(Config.DATA_DIR)).load_data()
    index = VectorStoreIndex.from_documents(documents)
    
    # 创建带 reranker 的查询引擎
    reranker = SentenceTransformerRerank(
        model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_n=3,
    )
    
    # 不带 reranker
    query_engine_basic = index.as_query_engine(
        similarity_top_k=3
    )
    
    # 带 reranker
    query_engine_rerank = index.as_query_engine(
        similarity_top_k=10,  # 召回更多
        node_postprocessors=[reranker],
    )
    
    test_queries = [
        "LlamaIndex 的核心组件有哪些？",
        "如何处理中文文档？",
    ]
    
    for query in test_queries:
        print(f"\nQ: {query}")
        
        print("\n[无 Reranker]")
        response1 = query_engine_basic.query(query)
        print(f"A: {str(response1)[:150]}...")
        
        print("\n[有 Reranker]")
        response2 = query_engine_rerank.query(query)
        print(f"A: {str(response2)[:150]}...")


def demo_best_practices():
    """重排序最佳实践"""
    print_section("4. 重排序最佳实践")
    
    print("""
重排序配置建议：

1. 【召回阶段设置】
   - similarity_top_k = 10-20（召回足够候选）
   - 可以结合混合检索增加召回多样性

2. 【Reranker 设置】
   - top_n = 3-5（保留最相关的）
   - 模型选择根据语言和性能需求

3. 【模型选择】
   | 模型 | 语言 | 速度 | 效果 |
   |------|------|------|------|
   | ms-marco-MiniLM-L-6-v2 | 英文 | 快 | 好 |
   | bge-reranker-v2-m3 | 多语言 | 中 | 优秀 |
   | Cohere Rerank | 多语言 | API | 优秀 |

4. 【性能优化】
   - 首次运行会下载模型，需要一些时间
   - 模型会缓存到本地
   - 批量处理比逐个处理更高效

5. 【与其他优化结合】
   混合检索 -> Reranker -> 响应生成
   这是最完整的优化流程
""")


def main():
    print_separator("重排序优化")
    
    Config.print_config()
    Config.ensure_dirs()
    init_settings()
    
    demo_why_rerank()
    demo_sentence_transformer_rerank()
    demo_rerank_comparison()
    demo_best_practices()
    
    print("\n" + "=" * 60)
    print("✅ 重排序优化学习完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

