"""
Day 5 - 主入口
==============
企业知识库助手的启动入口。

运行方式：
    cd LlamaIndex/day5
    uv run python src/day5/main.py          # 演示模式
    uv run python src/day5/main.py --chat   # 交互对话模式
"""

import argparse
import asyncio

from day5.config import Config, init_settings, check_ollama_connection
from day5.loaders import DocumentLoader
from day5.indexing import IndexManager
from day5.agents import KnowledgeAssistant


def print_separator(title: str):
    """打印分隔符"""
    print(f"\n{'=' * 60}")
    print(f"Day 5 - 综合实战: {title}")
    print('=' * 60)


async def demo_cli():
    """命令行演示模式"""
    print_separator("企业知识库助手")

    Config.print_config()

    if not check_ollama_connection():
        return

    init_settings()

    # 1. 加载文档
    print("\n【1. 加载文档】")
    print("-" * 40)
    loader = DocumentLoader()
    docs = loader.load_all()

    if not docs:
        print("⚠️ 未找到任何文档，请在 data 目录添加文件")
        return

    stats = loader.get_document_stats(docs)
    print(f"  📊 统计: {stats}")

    # 2. 创建索引
    print("\n【2. 创建索引】")
    print("-" * 40)
    index_manager = IndexManager("demo_kb")
    index_manager.create_index(docs)
    index_manager.save_index()

    # 3. 初始化助手
    print("\n【3. 初始化助手】")
    print("-" * 40)
    assistant = KnowledgeAssistant(index_manager)
    assistant.setup()

    # 4. 演示对话
    print("\n【4. 对话演示】")
    print("-" * 40)

    test_questions = [
        "现在几点了？",
        "计算 (100 + 50) * 0.8",
        "什么是 LlamaIndex？",
    ]

    for q in test_questions:
        print(f"\n🙋 问题: {q}")
        print("-" * 30)

        # 每次创建新 Agent
        assistant.agent = None
        assistant.setup(include_knowledge=True, include_utils=True)

        response = await assistant.chat_async(q)
        print(f"🤖 回答: {response}")

    print("\n" + "=" * 60)
    print("✅ 演示完成！")
    print("=" * 60)


async def interactive_chat():
    """交互式对话模式"""
    print_separator("交互对话模式")

    Config.print_config()

    if not check_ollama_connection():
        return

    init_settings()

    # 加载文档和创建索引
    print("\n📚 正在加载知识库...")
    loader = DocumentLoader()
    docs = loader.load_all()

    if not docs:
        print("⚠️ 未找到任何文档，请在 data 目录添加文件")
        return

    stats = loader.get_document_stats(docs)
    print(f"  📊 文档统计: 共 {stats['total_documents']} 个文档，{stats['total_characters']} 个字符")

    index_manager = IndexManager("interactive_kb")
    index_manager.create_index(docs)

    # 初始化助手
    assistant = KnowledgeAssistant(index_manager)
    assistant.setup()

    print(f"\n🛠️ 可用工具: {assistant.get_tool_names()}")
    print("\n" + "=" * 60)
    print("💬 交互对话已启动！输入问题开始对话，输入 'quit' 或 'exit' 退出")
    print("=" * 60)

    while True:
        try:
            user_input = input("\n🙋 您: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ('quit', 'exit', 'q'):
                print("\n👋 再见！")
                break

            # 每次创建新 Agent
            assistant.agent = None
            assistant.setup(include_knowledge=True, include_utils=True)

            print("🤔 思考中...")
            response = await assistant.chat_async(user_input)
            print(f"🤖 助手: {response}")

        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            print(f"❌ 错误: {e}")


def main():
    parser = argparse.ArgumentParser(description="企业知识库助手")
    parser.add_argument("--chat", action="store_true", help="启动交互对话模式")
    args = parser.parse_args()

    if args.chat:
        asyncio.run(interactive_chat())
    else:
        asyncio.run(demo_cli())


if __name__ == "__main__":
    main()

