"""
Day 4 - 01_first_agent.py
=========================
第一个 Agent

运行方式：
    cd LlamaIndex/day4
    uv sync
    uv run python src/day4/01_first_agent.py

学习要点：
    1. Agent 与 RAG 的区别
    2. FunctionTool 基础使用
    3. ReActAgent 创建和使用
    4. 观察 Agent 的推理过程
"""

import asyncio

from llama_index.core.agent import ReActAgent
from llama_index.core.tools import FunctionTool

from day4.config import Config
from day4.settings import init_settings, check_ollama_connection, get_llm


def print_separator(title: str):
    """打印分隔符"""
    print(f"\n{'=' * 60}")
    print(f"Day 4 - 01_first_agent: {title}")
    print('=' * 60)


# ============================================================
# 1. 定义简单工具
# ============================================================

def add(a: float, b: float) -> float:
    """计算两个数的和
    
    Args:
        a: 第一个数
        b: 第二个数
        
    Returns:
        两个数的和
    """
    return a + b


def multiply(a: float, b: float) -> float:
    """计算两个数的乘积
    
    Args:
        a: 第一个数
        b: 第二个数
        
    Returns:
        两个数的乘积
    """
    return a * b


def subtract(a: float, b: float) -> float:
    """计算两个数的差
    
    Args:
        a: 被减数
        b: 减数
        
    Returns:
        两个数的差
    """
    return a - b


def divide(a: float, b: float) -> float:
    """计算两个数的商
    
    Args:
        a: 被除数
        b: 除数
        
    Returns:
        两个数的商
    """
    if b == 0:
        return float('inf')
    return a / b


# ============================================================
# 2. 演示函数
# ============================================================

def demo_agent_concept():
    """演示 Agent 概念"""
    
    print("\n【1. Agent 与 RAG 的区别】")
    print("-" * 40)
    
    print("""
Agent 和 RAG 是两种不同的 AI 应用模式：

┌─────────────────────────────────────────────────────────────┐
│                        RAG 模式                              │
├─────────────────────────────────────────────────────────────┤
│  用户问题 → 检索知识库 → 生成回答                           │
│                                                              │
│  特点：单次检索，基于知识库内容回答                          │
│  适用：问答、搜索、知识查询                                  │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                       Agent 模式                             │
├─────────────────────────────────────────────────────────────┤
│  用户问题 → 思考 → 选择工具 → 执行 → 观察 → 继续/结束       │
│                    ↑___________________________|             │
│                                                              │
│  特点：多步推理，可调用工具，自主决策                        │
│  适用：复杂任务、自动化、需要计算或外部数据                  │
└─────────────────────────────────────────────────────────────┘
""")
    
    print("💡 简单理解：")
    print("   - RAG 像图书管理员，只能查书回答问题")
    print("   - Agent 像私人助理，能查资料、算账、打电话...")


def create_calculator_agent():
    """创建计算器 Agent"""
    # 将函数转换为工具
    add_tool = FunctionTool.from_defaults(fn=add)
    multiply_tool = FunctionTool.from_defaults(fn=multiply)
    subtract_tool = FunctionTool.from_defaults(fn=subtract)
    divide_tool = FunctionTool.from_defaults(fn=divide)

    # 创建 ReAct Agent（新版 API 需要显式传入 llm）
    agent = ReActAgent(
        tools=[add_tool, multiply_tool, subtract_tool, divide_tool],
        llm=get_llm(),
        verbose=True,  # 显示推理过程
    )

    return agent


async def demo_first_agent():
    """创建第一个 Agent"""

    print("\n【2. 创建第一个 Agent】")
    print("-" * 40)

    agent = create_calculator_agent()
    print("已创建 4 个工具: add, multiply, subtract, divide")
    print("\n✅ ReActAgent 创建成功！")
    print("\n开始测试 Agent...")

    # 测试简单计算（新版 API 使用 await agent.run()）
    print("\n" + "=" * 50)
    print("问题 1: 计算 15 + 28")
    print("=" * 50)
    response = await agent.run("计算 15 + 28")
    print(f"\n📝 最终回答: {response}")

    return agent


async def demo_complex_calculation(agent):
    """演示复杂计算"""

    print("\n【3. 复杂计算演示】")
    print("-" * 40)

    # 多步计算
    print("\n" + "=" * 50)
    print("问题 2: 计算 (25 + 17) * 3")
    print("=" * 50)
    response = await agent.run("计算 (25 + 17) * 3")
    print(f"\n📝 最终回答: {response}")

    # 更复杂的计算
    print("\n" + "=" * 50)
    print("问题 3: 如果一个商品原价 200 元，打 8 折后再减 20 元，最终价格是多少？")
    print("=" * 50)
    response = await agent.run("如果一个商品原价 200 元，打 8 折后再减 20 元，最终价格是多少？")
    print(f"\n📝 最终回答: {response}")


def demo_react_process():
    """详解 ReAct 推理过程"""
    
    print("\n【4. ReAct 推理过程详解】")
    print("-" * 40)
    
    print("""
ReAct (Reasoning + Acting) 模式的工作流程：

┌─────────────────────────────────────────────────────────────┐
│ Step 1: Thought（思考）                                      │
│   "用户想要计算 (25+17)*3，我需要先算加法再算乘法"          │
├─────────────────────────────────────────────────────────────┤
│ Step 2: Action（行动）                                       │
│   调用 add(25, 17)                                          │
├─────────────────────────────────────────────────────────────┤
│ Step 3: Observation（观察）                                  │
│   结果: 42                                                   │
├─────────────────────────────────────────────────────────────┤
│ Step 4: Thought（再次思考）                                  │
│   "加法结果是 42，现在需要乘以 3"                           │
├─────────────────────────────────────────────────────────────┤
│ Step 5: Action（再次行动）                                   │
│   调用 multiply(42, 3)                                      │
├─────────────────────────────────────────────────────────────┤
│ Step 6: Observation（观察结果）                              │
│   结果: 126                                                  │
├─────────────────────────────────────────────────────────────┤
│ Step 7: Thought（最终思考）                                  │
│   "计算完成，最终结果是 126"                                 │
├─────────────────────────────────────────────────────────────┤
│ Final Answer: 126                                            │
└─────────────────────────────────────────────────────────────┘
""")
    
    print("💡 关键点：")
    print("   1. Agent 会自动拆解复杂任务")
    print("   2. 每一步都有明确的思考过程")
    print("   3. 工具调用结果会影响下一步决策")
    print("   4. 直到任务完成才给出最终答案")


def demo_tool_description():
    """演示工具描述的重要性"""
    
    print("\n【5. 工具描述的重要性】")
    print("-" * 40)
    
    # 查看工具的描述
    add_tool = FunctionTool.from_defaults(fn=add)
    
    print("工具元信息：")
    print(f"  名称: {add_tool.metadata.name}")
    print(f"  描述: {add_tool.metadata.description}")
    print(f"  参数: {add_tool.metadata.fn_schema}")
    
    print("""
💡 工具描述的重要性：

1. Agent 根据描述选择工具
   - 描述不清楚 → Agent 可能选错工具
   - 描述太相似 → Agent 难以区分

2. 好的描述应该包含：
   - 功能说明：这个工具做什么
   - 参数说明：需要什么输入
   - 返回说明：会得到什么输出
   - 使用场景：什么时候应该用

3. 示例对比：
   ❌ 差的描述："计算"
   ✅ 好的描述："计算两个数的和，输入两个数字，返回它们的加法结果"
""")


# ============================================================
# 主函数
# ============================================================

async def async_main():
    """异步主函数"""
    print_separator("第一个 Agent")

    # 打印配置
    Config.print_config()

    # 检查 Ollama 连接
    if not check_ollama_connection():
        return

    # 初始化设置
    init_settings()

    # 1. Agent 概念
    demo_agent_concept()

    # 2. 创建第一个 Agent（新版 LlamaIndex Agent API 是异步的）
    agent = await demo_first_agent()

    # 3. 复杂计算（使用新创建的 Agent，避免状态问题）
    new_agent = create_calculator_agent()
    await demo_complex_calculation(new_agent)

    # 4. ReAct 过程详解
    demo_react_process()

    # 5. 工具描述
    demo_tool_description()

    print("\n" + "=" * 60)
    print("✅ 第一个 Agent 学习完成！")
    print("=" * 60)


def main():
    """同步入口"""
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
