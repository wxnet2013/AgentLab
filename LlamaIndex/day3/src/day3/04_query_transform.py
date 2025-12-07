"""
Day 3 - 04_query_transform: 查询转换技术

学习内容：
1. 查询转换的意义
2. 查询改写
3. HyDE 技术原理与实现
4. 子查询分解
"""

from pathlib import Path

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.query_engine import TransformQueryEngine

from day3.config import Config
from day3.settings import init_settings, check_ollama_connection


def print_separator(title: str):
    print(f"\n{'=' * 60}")
    print(f"Day 3 - 04_query_transform: {title}")
    print('=' * 60)


def print_section(title: str):
    print(f"\n【{title}】")
    print("-" * 40)


def demo_query_transform_intro():
    """介绍查询转换的概念"""
    print_section("1. 查询转换概述")
    
    print("""
为什么需要查询转换？

用户的原始查询往往不够精确或完整：
- "这个怎么用？" -> 指代不明
- "为什么报错？" -> 缺乏具体信息
- "有什么方法？" -> 过于宽泛

查询转换技术可以：
1. 【查询改写】将模糊查询转换为精确查询
2. 【查询扩展】添加同义词和相关术语
3. 【HyDE】生成假设性回答用于检索
4. 【子查询分解】复杂问题拆分为多个简单问题

这些技术能显著提升检索质量。
""")


def demo_query_rewrite():
    """演示查询改写"""
    print_section("2. 查询改写")
    
    documents = SimpleDirectoryReader(str(Config.DATA_DIR)).load_data()
    index = VectorStoreIndex.from_documents(documents)
    
    # 模拟查询改写
    original_queries = [
        "这个怎么用",
        "搜索不准",
        "太慢了",
    ]
    
    rewritten_queries = [
        "LlamaIndex 的基本使用方法是什么",
        "如何提升 RAG 系统的检索准确率",
        "如何优化 LlamaIndex 的响应速度",
    ]
    
    print("使用 LLM 进行查询改写:\n")
    
    query_engine = index.as_query_engine()
    
    for original, rewritten in zip(original_queries, rewritten_queries):
        print(f"原始查询: {original}")
        print(f"改写后:   {rewritten}")
        
        # 使用改写后的查询
        response = query_engine.query(rewritten)
        print(f"回答: {str(response)[:100]}...")
        print()
    
    print("💡 实际应用中，可以让 LLM 自动进行查询改写")


def demo_hyde():
    """演示 HyDE 技术"""
    print_section("3. HyDE (Hypothetical Document Embeddings)")
    
    print("""
HyDE 工作原理：

1. 用户提问: "什么是 RAG？"
2. LLM 生成假设性回答: 
   "RAG（检索增强生成）是一种结合检索和生成的技术..."
3. 将假设性回答转换为向量
4. 用这个向量去检索真实文档
5. 基于检索到的真实文档生成最终回答

优势：
- 假设性回答与真实文档的语义更接近
- 能检索到与问题间接相关的内容
""")
    
    documents = SimpleDirectoryReader(str(Config.DATA_DIR)).load_data()
    index = VectorStoreIndex.from_documents(documents)
    
    # 创建 HyDE 转换器
    hyde = HyDEQueryTransform(include_original=True)
    
    # 创建基础查询引擎
    base_query_engine = index.as_query_engine(similarity_top_k=3)
    
    # 创建 HyDE 查询引擎
    hyde_query_engine = TransformQueryEngine(
        base_query_engine,
        query_transform=hyde,
    )
    
    query = "什么是 RAG？它有什么优势？"
    print(f"\n查询: {query}")
    
    print("\n[普通检索]")
    response1 = base_query_engine.query(query)
    print(f"回答: {str(response1)[:200]}...")
    
    print("\n[HyDE 检索]")
    response2 = hyde_query_engine.query(query)
    print(f"回答: {str(response2)[:200]}...")


def demo_sub_questions():
    """演示子查询分解"""
    print_section("4. 子查询分解")
    
    print("""
子查询分解的思路：

复杂问题: "LlamaIndex 和 LangChain 各自有什么优势？哪个更适合 RAG？"

分解为:
1. "LlamaIndex 的主要优势是什么？"
2. "LangChain 的主要优势是什么？"  
3. "RAG 场景需要什么能力？"

分别回答后综合得出结论。
""")
    
    documents = SimpleDirectoryReader(str(Config.DATA_DIR)).load_data()
    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine()
    
    # 演示手动分解
    complex_query = "构建 RAG 系统需要哪些核心组件？如何优化检索效果？"
    print(f"复杂问题: {complex_query}\n")
    
    sub_queries = [
        "RAG 系统的核心组件有哪些？",
        "如何优化 RAG 的检索效果？",
    ]
    
    answers = []
    for i, sq in enumerate(sub_queries, 1):
        print(f"子问题 {i}: {sq}")
        response = query_engine.query(sq)
        answer = str(response)[:150]
        answers.append(answer)
        print(f"回答: {answer}...")
        print()
    
    print("💡 实际应用中，可以让 LLM 自动分解问题并综合答案")


def demo_best_practices():
    """查询转换最佳实践"""
    print_section("5. 查询转换最佳实践")
    
    print("""
查询转换配置建议：

1. 【查询改写】
   - 适用：用户输入简短或模糊
   - 方法：使用 LLM 将查询扩展为完整问题
   - 注意：保持原始意图，不要过度发挥

2. 【HyDE】
   - 适用：知识问答类查询
   - 优势：提升语义相似度匹配
   - 注意：增加一次 LLM 调用，有延迟成本

3. 【子查询分解】
   - 适用：复杂的多方面问题
   - 方法：分解 -> 分别回答 -> 综合
   - 注意：分解要合理，避免过度拆分

4. 【选择策略】
   | 场景 | 推荐技术 |
   |------|----------|
   | 简短问题 | 查询改写 |
   | 知识问答 | HyDE |
   | 对比分析 | 子查询分解 |
   | 精确查找 | 直接检索 |

5. 【组合使用】
   查询改写 -> HyDE -> 混合检索 -> Reranker
   这是最完整的优化流水线
""")


def main():
    print_separator("查询转换技术")
    
    Config.print_config()
    Config.ensure_dirs()
    init_settings()
    
    demo_query_transform_intro()
    demo_query_rewrite()
    demo_hyde()
    demo_sub_questions()
    demo_best_practices()
    
    print("\n" + "=" * 60)
    print("✅ 查询转换学习完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

