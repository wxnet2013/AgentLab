"""
Day 3 - 01_debug_retrieval: 检索调试与参数调优

学习内容：
1. 如何查看检索结果进行调试
2. similarity_top_k 参数调整
3. 检索不准的原因分析
4. 参数对比实验
"""

from pathlib import Path

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.schema import NodeWithScore

from day3.config import Config
from day3.settings import init_settings, check_ollama_connection


def print_separator(title: str):
    """打印分隔符"""
    print(f"\n{'=' * 60}")
    print(f"Day 3 - 01_debug_retrieval: {title}")
    print('=' * 60)


def print_section(title: str):
    """打印章节标题"""
    print(f"\n【{title}】")
    print("-" * 40)


def show_retrieved_nodes(nodes: list[NodeWithScore], show_content: bool = True):
    """展示检索到的节点详情"""
    print(f"检索到 {len(nodes)} 个节点:\n")
    for i, node in enumerate(nodes, 1):
        print(f"  [{i}] 相似度: {node.score:.4f}")
        if node.node.metadata:
            print(f"      元数据: {node.node.metadata}")
        if show_content:
            content = node.node.get_content()[:100].replace("\n", " ")
            print(f"      内容预览: {content}...")
        print()


def demo_basic_debug():
    """演示基础检索调试"""
    print_section("1. 基础检索调试")
    
    # 加载文档
    documents = SimpleDirectoryReader(
        str(Config.DATA_DIR),
        recursive=True
    ).load_data()
    print(f"加载了 {len(documents)} 个文档")
    
    # 创建索引
    index = VectorStoreIndex.from_documents(documents)
    
    # 获取检索器
    retriever = index.as_retriever(similarity_top_k=3)
    
    # 执行检索
    query = "LlamaIndex 有哪些索引类型？"
    print(f"\n查询: {query}")
    
    nodes = retriever.retrieve(query)
    show_retrieved_nodes(nodes)
    
    print("\n💡 调试技巧:")
    print("  1. 先检查检索结果，确认是否召回了相关内容")
    print("  2. 如果检索结果不对，需要优化检索策略")
    print("  3. 如果检索正确但回答不对，需要优化生成策略")


def demo_top_k_comparison():
    """演示 similarity_top_k 参数对比"""
    print_section("2. similarity_top_k 参数对比")
    
    # 加载和创建索引
    documents = SimpleDirectoryReader(str(Config.DATA_DIR)).load_data()
    index = VectorStoreIndex.from_documents(documents)
    
    query = "如何优化 RAG 系统的检索效果？"
    print(f"查询: {query}\n")
    
    # 测试不同的 top_k 值
    for top_k in [1, 3, 5, 10]:
        retriever = index.as_retriever(similarity_top_k=top_k)
        nodes = retriever.retrieve(query)
        
        scores = [f"{n.score:.3f}" for n in nodes]
        print(f"top_k={top_k:2d} -> 返回 {len(nodes)} 个结果，分数: {', '.join(scores)}")
    
    print("\n💡 参数选择建议:")
    print("  - top_k=1-3: 精确问答，答案明确的场景")
    print("  - top_k=3-5: 一般问答，需要一些上下文")
    print("  - top_k=5-10: 复杂问题，需要综合多个来源")
    print("  - 更大的 top_k 会增加 LLM 处理时间和成本")


def demo_retrieval_analysis():
    """演示检索结果分析"""
    print_section("3. 检索结果深度分析")
    
    documents = SimpleDirectoryReader(str(Config.DATA_DIR)).load_data()
    index = VectorStoreIndex.from_documents(documents)
    
    # 测试不同类型的查询
    queries = [
        ("精确查询", "什么是 VectorStoreIndex"),
        ("模糊查询", "如何让搜索更准确"),
        ("否定查询", "RAG 系统有什么缺点"),
        ("专业术语", "BM25 检索器怎么用"),
    ]
    
    for query_type, query in queries:
        print(f"\n{query_type}: {query}")
        retriever = index.as_retriever(similarity_top_k=3)
        nodes = retriever.retrieve(query)
        
        if nodes:
            top_score = nodes[0].score
            min_score = nodes[-1].score
            print(f"  最高分: {top_score:.4f}, 最低分: {min_score:.4f}")
            print(f"  首个结果: {nodes[0].node.get_content()[:80]}...")
        else:
            print("  未检索到结果")


def demo_debug_workflow():
    """演示完整的调试工作流"""
    print_section("4. 调试工作流总结")
    
    print("""
RAG 调试步骤：

1. 【问题定位】判断是检索问题还是生成问题
   - 使用 retriever.retrieve() 单独测试检索
   - 检查返回的节点是否包含答案

2. 【检索调优】如果检索结果不理想
   - 调整 similarity_top_k
   - 尝试不同的 Embedding 模型
   - 考虑混合检索（下一节）
   - 添加 Reranker（第三节）

3. 【生成调优】如果检索正确但回答不对
   - 调整响应模式
   - 优化系统提示词
   - 调整 chunk_size 保持上下文完整

4. 【持续监控】
   - 收集用户反馈
   - 建立测试集
   - 定期评估效果
""")


def main():
    """主函数"""
    print_separator("检索调试与参数调优")
    
    Config.print_config()
    Config.ensure_dirs()
    init_settings()
    
    demo_basic_debug()
    demo_top_k_comparison()
    demo_retrieval_analysis()
    demo_debug_workflow()
    
    print("\n" + "=" * 60)
    print("✅ 检索调试学习完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

