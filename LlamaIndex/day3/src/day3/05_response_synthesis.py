"""
Day 3 - 05_response_synthesis: 响应合成优化

学习内容：
1. 不同响应模式对比
2. refine vs compact vs tree_summarize
3. 根据场景选择模式
4. 自定义响应模板
"""

from pathlib import Path

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.response_synthesizers import ResponseMode

from day3.config import Config
from day3.settings import init_settings, check_ollama_connection


def print_separator(title: str):
    print(f"\n{'=' * 60}")
    print(f"Day 3 - 05_response_synthesis: {title}")
    print('=' * 60)


def print_section(title: str):
    print(f"\n【{title}】")
    print("-" * 40)


def demo_response_modes_intro():
    """介绍不同响应模式"""
    print_section("1. 响应模式概述")
    
    print("""
LlamaIndex 的响应合成模式：

1. 【REFINE】(精炼模式)
   - 逐个处理检索到的文本块
   - 每个块都会调用 LLM 完善答案
   - 优点：答案更完整准确
   - 缺点：LLM 调用次数多，较慢

2. 【COMPACT】(紧凑模式) - 默认
   - 尽可能将多个块合并
   - 减少 LLM 调用次数
   - 优点：速度和效果的平衡
   - 缺点：可能丢失一些细节

3. 【TREE_SUMMARIZE】(树形摘要)
   - 构建树形结构，逐层总结
   - 适合大量检索结果
   - 优点：处理长内容效果好
   - 缺点：结构较复杂

4. 【SIMPLE_SUMMARIZE】(简单摘要)
   - 直接拼接所有内容后总结
   - 优点：实现简单
   - 缺点：可能超出上下文限制

5. 【NO_TEXT】(无文本模式)
   - 只返回检索到的节点，不生成
   - 用于调试或自定义后处理
""")


def demo_response_mode_comparison():
    """对比不同响应模式"""
    print_section("2. 响应模式效果对比")
    
    documents = SimpleDirectoryReader(str(Config.DATA_DIR)).load_data()
    index = VectorStoreIndex.from_documents(documents)
    
    query = "LlamaIndex 有哪些主要组件？各有什么作用？"
    print(f"查询: {query}\n")
    
    modes_to_test = [
        (ResponseMode.COMPACT, "COMPACT (紧凑模式)"),
        (ResponseMode.REFINE, "REFINE (精炼模式)"),
        (ResponseMode.TREE_SUMMARIZE, "TREE_SUMMARIZE (树形摘要)"),
    ]
    
    for mode, mode_name in modes_to_test:
        print(f"\n[{mode_name}]")
        
        import time
        start = time.time()
        
        query_engine = index.as_query_engine(
            response_mode=mode,
            similarity_top_k=5,
        )
        response = query_engine.query(query)
        
        elapsed = time.time() - start
        print(f"耗时: {elapsed:.2f}s")
        print(f"回答: {str(response)[:200]}...")


def demo_mode_selection():
    """演示如何选择响应模式"""
    print_section("3. 响应模式选择指南")
    
    print("""
根据场景选择响应模式：

| 场景 | 推荐模式 | 原因 |
|------|----------|------|
| 快速问答 | COMPACT | 速度快，效果够用 |
| 精确问答 | REFINE | 多次优化，更准确 |
| 文档摘要 | TREE_SUMMARIZE | 适合长内容 |
| 调试检索 | NO_TEXT | 只看检索结果 |
| 简单场景 | SIMPLE_SUMMARIZE | 实现最简单 |

性能对比（以 5 个检索结果为例）：

| 模式 | LLM 调用次数 | 相对耗时 |
|------|-------------|---------|
| SIMPLE_SUMMARIZE | 1 | 1x |
| COMPACT | 1-2 | 1-1.5x |
| REFINE | 5 | 3-5x |
| TREE_SUMMARIZE | 2-3 | 2-3x |
""")


def demo_custom_prompts():
    """演示自定义响应模板"""
    print_section("4. 自定义响应模板")
    
    from llama_index.core import PromptTemplate
    
    # 自定义问答模板
    qa_template = PromptTemplate(
        "根据以下上下文信息回答问题。\n\n"
        "【上下文】\n{context_str}\n\n"
        "【问题】{query_str}\n\n"
        "【回答要求】\n"
        "1. 直接回答问题，不要说\"根据上下文\"\n"
        "2. 如果信息不足，明确说明\n"
        "3. 用中文回答，简洁清晰\n\n"
        "【回答】"
    )
    
    documents = SimpleDirectoryReader(str(Config.DATA_DIR)).load_data()
    index = VectorStoreIndex.from_documents(documents)
    
    # 使用自定义模板
    query_engine = index.as_query_engine(
        text_qa_template=qa_template,
        similarity_top_k=3,
    )
    
    query = "如何提升 RAG 的检索效果？"
    print(f"查询: {query}\n")
    
    response = query_engine.query(query)
    print(f"回答:\n{response}")
    
    print("\n💡 自定义模板的作用:")
    print("  - 控制回答的风格和格式")
    print("  - 添加特定的约束条件")
    print("  - 适应不同的应用场景")


def demo_best_practices():
    """响应合成最佳实践"""
    print_section("5. 响应合成最佳实践")
    
    print("""
响应合成优化建议：

1. 【模式选择原则】
   - 默认使用 COMPACT，兼顾速度和效果
   - 需要高质量时使用 REFINE
   - 大量结果时使用 TREE_SUMMARIZE

2. 【自定义模板要点】
   - 明确角色定位（你是什么专家）
   - 限定回答范围（只基于上下文）
   - 指定输出格式（列表、段落等）
   - 处理异常情况（信息不足时）

3. 【结合检索优化】
   检索优化 + 响应优化 = 最佳效果
   
   推荐组合：
   - 混合检索（向量 + BM25）
   - Reranker 重排序
   - REFINE 响应模式
   - 自定义提示模板

4. 【性能权衡】
   根据实际需求在速度和质量间取舍
   - 实时对话：优先速度
   - 报告生成：优先质量
   - 客服场景：平衡两者
""")


def main():
    print_separator("响应合成优化")
    
    Config.print_config()
    Config.ensure_dirs()
    init_settings()
    
    demo_response_modes_intro()
    demo_response_mode_comparison()
    demo_mode_selection()
    demo_custom_prompts()
    demo_best_practices()
    
    print("\n" + "=" * 60)
    print("✅ 响应合成优化学习完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

