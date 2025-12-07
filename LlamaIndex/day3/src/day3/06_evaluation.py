"""
Day 3 - 06_evaluation: 效果评估

学习内容：
1. 评估指标介绍
2. 构建测试集
3. 评估检索质量
4. 对比优化前后效果
"""

from pathlib import Path

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.retrievers.bm25 import BM25Retriever

from day3.config import Config
from day3.settings import init_settings, check_ollama_connection


def print_separator(title: str):
    print(f"\n{'=' * 60}")
    print(f"Day 3 - 06_evaluation: {title}")
    print('=' * 60)


def print_section(title: str):
    print(f"\n【{title}】")
    print("-" * 40)


def demo_evaluation_metrics():
    """介绍评估指标"""
    print_section("1. RAG 评估指标")
    
    print("""
RAG 系统评估分为两个层面：

【检索层面指标】

1. 召回率 (Recall@K)
   - 在 top-K 结果中，召回了多少相关文档
   - 公式：召回文档数 / 所有相关文档数

2. 精确率 (Precision@K)  
   - 在 top-K 结果中，有多少是相关的
   - 公式：相关文档数 / K

3. MRR (Mean Reciprocal Rank)
   - 第一个相关结果的排名倒数
   - 反映找到相关内容的速度

4. NDCG (Normalized DCG)
   - 考虑相关性等级的排名质量
   - 更细粒度的评估

【生成层面指标】

1. 相关性 (Relevance)
   - 回答是否针对问题

2. 准确性 (Correctness)
   - 回答内容是否正确

3. 完整性 (Completeness)
   - 是否回答了问题的所有方面

4. 一致性 (Consistency)
   - 是否与检索内容一致，无幻觉
""")


def demo_test_set():
    """演示构建测试集"""
    print_section("2. 构建测试集")
    
    # 定义测试用例
    test_cases = [
        {
            "query": "什么是 VectorStoreIndex？",
            "expected_keywords": ["向量", "索引", "相似度", "检索"],
            "category": "概念理解",
        },
        {
            "query": "如何提升检索准确率？",
            "expected_keywords": ["混合检索", "Reranker", "优化"],
            "category": "操作指导",
        },
        {
            "query": "BM25 检索器怎么用？",
            "expected_keywords": ["BM25", "关键词", "检索"],
            "category": "代码使用",
        },
        {
            "query": "处理中文文档有什么建议？",
            "expected_keywords": ["中文", "分词", "Embedding"],
            "category": "最佳实践",
        },
    ]
    
    print(f"测试集包含 {len(test_cases)} 个用例:\n")
    for i, tc in enumerate(test_cases, 1):
        print(f"  [{i}] {tc['category']}")
        print(f"      问题: {tc['query']}")
        print(f"      期望关键词: {tc['expected_keywords']}")
        print()
    
    return test_cases


def evaluate_retrieval(retriever, test_cases):
    """评估检索质量"""
    results = []
    
    for tc in test_cases:
        query = tc["query"]
        expected = tc["expected_keywords"]
        
        # 执行检索
        nodes = retriever.retrieve(query)
        
        # 计算关键词命中率
        all_content = " ".join([n.node.get_content() for n in nodes])
        hits = sum(1 for kw in expected if kw in all_content)
        hit_rate = hits / len(expected)
        
        results.append({
            "query": query,
            "hit_rate": hit_rate,
            "hits": hits,
            "total": len(expected),
        })
    
    return results


def demo_compare_strategies():
    """对比不同策略的效果"""
    print_section("3. 策略效果对比评估")
    
    documents = SimpleDirectoryReader(str(Config.DATA_DIR)).load_data()
    index = VectorStoreIndex.from_documents(documents)
    
    # 构建不同检索策略
    vector_retriever = index.as_retriever(similarity_top_k=5)
    
    nodes = list(index.docstore.docs.values())
    bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=5)
    
    fusion_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False,
    )
    
    # 测试集
    test_cases = demo_test_set()
    
    strategies = [
        ("向量检索", vector_retriever),
        ("BM25检索", bm25_retriever),
        ("混合检索", fusion_retriever),
    ]
    
    print("\n【各策略关键词命中率】\n")
    print(f"{'策略':<12} {'平均命中率':<12} {'详情'}")
    print("-" * 50)
    
    for name, retriever in strategies:
        results = evaluate_retrieval(retriever, test_cases)
        avg_hit_rate = sum(r["hit_rate"] for r in results) / len(results)
        details = ", ".join([f"{r['hits']}/{r['total']}" for r in results])
        print(f"{name:<12} {avg_hit_rate:.2%}        [{details}]")


def demo_ab_testing():
    """演示 A/B 测试"""
    print_section("4. A/B 测试框架")
    
    print("""
A/B 测试流程：

1. 【定义实验】
   - 对照组 A：当前配置（如只用向量检索）
   - 实验组 B：新配置（如混合检索 + Reranker）

2. 【选择指标】
   - 主要指标：回答准确率
   - 次要指标：响应时间、用户满意度

3. 【收集数据】
   - 随机分配用户到 A/B 组
   - 记录每次查询的结果和反馈

4. 【分析结果】
   - 比较两组的指标差异
   - 统计显著性检验
   - 综合评估是否采用新配置

5. 【持续迭代】
   - 根据结果调整配置
   - 继续下一轮 A/B 测试
""")
    
    # 模拟 A/B 测试结果
    print("\n【模拟 A/B 测试结果】\n")
    print("| 指标 | 对照组 A | 实验组 B | 提升 |")
    print("|------|----------|----------|------|")
    print("| 检索准确率 | 72% | 85% | +13% |")
    print("| 回答准确率 | 68% | 81% | +13% |")
    print("| 平均延迟 | 1.2s | 1.8s | +0.6s |")
    print("| 用户满意度 | 3.8/5 | 4.3/5 | +0.5 |")
    
    print("\n结论：实验组 B 在准确率上有显著提升，延迟略有增加但可接受")


def demo_best_practices():
    """评估最佳实践"""
    print_section("5. 评估最佳实践")
    
    print("""
建立评估体系的建议：

1. 【测试集设计】
   - 覆盖常见查询类型
   - 包含边界情况
   - 定期更新维护
   - 规模：50-200 个用例

2. 【评估频率】
   - 每次重大修改后评估
   - 定期（如每周）回归测试
   - 线上持续监控

3. 【指标权衡】
   - 速度 vs 准确率
   - 召回率 vs 精确率
   - 根据业务需求权衡

4. 【自动化评估】
   - 脚本自动运行测试
   - 结果可视化展示
   - 异常自动告警

5. 【用户反馈】
   - 收集真实用户评价
   - 分析负面反馈原因
   - 持续改进优化
""")


def main():
    print_separator("效果评估")
    
    Config.print_config()
    Config.ensure_dirs()
    init_settings()
    
    demo_evaluation_metrics()
    demo_compare_strategies()
    demo_ab_testing()
    demo_best_practices()
    
    print("\n" + "=" * 60)
    print("✅ 效果评估学习完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

