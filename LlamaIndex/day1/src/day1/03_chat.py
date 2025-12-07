"""
Day 1 - 03_chat.py
==================
多轮对话功能

运行方式：
    cd LlamaIndex/day1
    uv run python src/day1/03_chat.py

学习要点：
    1. Query Engine vs Chat Engine 的区别
    2. Chat Engine 的多种模式
    3. 对话历史管理
    4. 交互式对话
"""

from pathlib import Path

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader

from day1.settings import init_settings, check_ollama_connection


def demo_query_engine(index: VectorStoreIndex):
    """演示 Query Engine（无记忆）"""
    
    print("\n" + "=" * 50)
    print("【Query Engine 演示】- 无对话记忆")
    print("=" * 50)
    
    query_engine = index.as_query_engine()
    
    # 第一个问题
    q1 = "LlamaIndex 是什么？"
    print(f"\n问题 1: {q1}")
    r1 = query_engine.query(q1)
    print(f"回答: {r1}")
    
    # 第二个问题（引用"它"，但 Query Engine 不知道上下文）
    q2 = "它有哪些核心功能？"
    print(f"\n问题 2: {q2}")
    r2 = query_engine.query(q2)
    print(f"回答: {r2}")
    
    print("\n⚠️  注意：Query Engine 每次查询都是独立的，没有对话记忆")


def demo_chat_engine(index: VectorStoreIndex):
    """演示 Chat Engine（有记忆）"""
    
    print("\n" + "=" * 50)
    print("【Chat Engine 演示】- 有对话记忆")
    print("=" * 50)
    
    # 创建 Chat Engine
    # chat_mode 可选值：
    # - "condense_question": 将对话历史和新问题合并为独立问题（推荐）
    # - "context": 将检索到的上下文和对话历史一起发送给 LLM
    # - "condense_plus_context": 结合以上两种模式
    # - "simple": 简单模式，直接对话
    # - "react": ReAct 模式，支持工具调用
    chat_engine = index.as_chat_engine(
        chat_mode="condense_question",
        verbose=True,  # 显示内部处理过程
    )
    
    # 第一轮对话
    q1 = "LlamaIndex 是什么？"
    print(f"\n问题 1: {q1}")
    r1 = chat_engine.chat(q1)
    print(f"回答: {r1}")
    
    # 第二轮对话（引用"它"，Chat Engine 能理解上下文）
    q2 = "它有哪些核心功能？"
    print(f"\n问题 2: {q2}")
    r2 = chat_engine.chat(q2)
    print(f"回答: {r2}")
    
    # 第三轮对话
    q3 = "请详细介绍第一个功能"
    print(f"\n问题 3: {q3}")
    r3 = chat_engine.chat(q3)
    print(f"回答: {r3}")
    
    print("\n✅ Chat Engine 能够理解对话上下文，保持对话连贯性")
    
    return chat_engine


def interactive_chat(index: VectorStoreIndex):
    """交互式对话"""
    
    print("\n" + "=" * 50)
    print("【交互式对话】")
    print("=" * 50)
    print("输入问题开始对话，输入 'quit' 或 'q' 退出")
    print("-" * 50)
    
    chat_engine = index.as_chat_engine(chat_mode="condense_question")
    
    while True:
        try:
            user_input = input("\n你: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ["quit", "q", "exit", "退出"]:
                print("\n再见！👋")
                break
            
            # 特殊命令：重置对话
            if user_input.lower() in ["reset", "clear", "重置"]:
                chat_engine.reset()
                print("对话已重置")
                continue
            
            # 获取回复
            response = chat_engine.chat(user_input)
            print(f"\nAI: {response}")
            
        except KeyboardInterrupt:
            print("\n\n再见！👋")
            break


def main():
    """主函数"""
    
    print("\n" + "=" * 60)
    print("Day 1 - 03_chat: 多轮对话功能")
    print("=" * 60)
    
    # 1. 检查 Ollama
    if not check_ollama_connection():
        return
    
    # 2. 初始化设置
    print("\n初始化 LlamaIndex...")
    init_settings()
    
    # 3. 加载文档并创建索引
    print("\n加载文档...")
    data_dir = Path(__file__).parent.parent.parent / "data"
    documents = SimpleDirectoryReader(str(data_dir)).load_data()
    print(f"加载了 {len(documents)} 个文档")
    
    print("\n创建索引...")
    index = VectorStoreIndex.from_documents(documents)
    print("索引创建完成")
    
    # 4. Query Engine 演示
    demo_query_engine(index)
    
    # 5. Chat Engine 演示
    demo_chat_engine(index)
    
    # 6. 交互式对话
    print("\n是否进入交互式对话模式？(y/n): ", end="")
    if input().strip().lower() in ["y", "yes", "是"]:
        interactive_chat(index)
    
    print("\n" + "=" * 60)
    print("✅ 多轮对话学习完成！")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

