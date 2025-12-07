"""
Day 4 - 03_rag_as_tool.py
=========================
RAG 作为工具

运行方式：
    cd LlamaIndex/day4
    uv run python src/day4/03_rag_as_tool.py

学习要点：
    1. QueryEngineTool 使用
    2. 将知识库封装为工具
    3. Agent + RAG 的结合
    4. 多知识库路由
"""

import asyncio
from pathlib import Path

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import FunctionTool, QueryEngineTool

from day4.config import Config
from day4.settings import init_settings, check_ollama_connection, get_llm


def print_separator(title: str):
    """打印分隔符"""
    print(f"\n{'=' * 60}")
    print(f"Day 4 - 03_rag_as_tool: {title}")
    print('=' * 60)


# ============================================================
# 1. 创建知识库
# ============================================================

def create_knowledge_bases():
    """创建多个知识库"""
    
    print("\n【1. 创建知识库】")
    print("-" * 40)
    
    data_dir = Config.DATA_DIR
    
    # 加载 Agent 知识库
    agent_docs = SimpleDirectoryReader(
        input_files=[str(data_dir / "knowledge_base.txt")]
    ).load_data()
    agent_index = VectorStoreIndex.from_documents(agent_docs)
    print(f"✅ Agent 知识库已创建，包含 {len(agent_docs)} 个文档")
    
    # 加载产品知识库
    product_docs = SimpleDirectoryReader(
        input_files=[str(data_dir / "product_info.txt")]
    ).load_data()
    product_index = VectorStoreIndex.from_documents(product_docs)
    print(f"✅ 产品知识库已创建，包含 {len(product_docs)} 个文档")
    
    return agent_index, product_index


# ============================================================
# 2. 演示函数
# ============================================================

def demo_query_engine_tool(agent_index, product_index):
    """演示 QueryEngineTool"""
    
    print("\n【2. QueryEngineTool 使用】")
    print("-" * 40)
    
    # 创建查询引擎
    agent_engine = agent_index.as_query_engine(similarity_top_k=3)
    product_engine = product_index.as_query_engine(similarity_top_k=3)
    
    # 封装为工具
    agent_tool = QueryEngineTool.from_defaults(
        query_engine=agent_engine,
        name="agent_knowledge",
        description="查询 LlamaIndex Agent 相关的技术知识，包括 Agent 概念、工具定义、ReAct 模式等。"
    )
    
    product_tool = QueryEngineTool.from_defaults(
        query_engine=product_engine,
        name="product_info",
        description="查询产品信息，包括价格、配置、优惠活动、售后服务等。"
    )
    
    print("已创建 2 个知识库工具:")
    print(f"  - {agent_tool.metadata.name}: Agent 技术知识")
    print(f"  - {product_tool.metadata.name}: 产品信息")
    
    return agent_tool, product_tool


def calculate_price(price: float, discount: float) -> str:
    """计算折后价格

    Args:
        price: 原价
        discount: 折扣（如 0.8 表示 8 折）
    """
    final = price * discount
    return f"原价 {price} 元，{int(discount*10)} 折后为 {final:.0f} 元"


def create_rag_agent(agent_tool, product_tool):
    """创建 RAG Agent"""
    calc_tool = FunctionTool.from_defaults(fn=calculate_price)

    # 创建 Agent（新版 API）
    agent = ReActAgent(
        tools=[agent_tool, product_tool, calc_tool],
        llm=get_llm(),
        verbose=True,
    )
    return agent


def demo_agent_with_rag(agent_tool, product_tool):
    """演示 Agent + RAG"""

    print("\n【3. Agent + RAG 结合】")
    print("-" * 40)

    agent = create_rag_agent(agent_tool, product_tool)

    print("\n✅ Agent 已创建，拥有以下能力:")
    print("   - 查询 Agent 技术知识")
    print("   - 查询产品信息")
    print("   - 计算价格")

    return agent


async def demo_knowledge_query(agent_tool, product_tool):
    """演示知识查询"""

    print("\n【4. 知识查询演示】")
    print("-" * 40)

    # 技术问题
    agent = create_rag_agent(agent_tool, product_tool)
    print("\n" + "=" * 50)
    print("问题 1: 什么是 ReAct 模式？")
    print("=" * 50)
    response = await agent.run("什么是 ReAct 模式？")
    print(f"\n📝 回答: {response}")

    # 产品问题（创建新 Agent 避免状态问题）
    agent2 = create_rag_agent(agent_tool, product_tool)
    print("\n" + "=" * 50)
    print("问题 2: MacBook Pro 14 的配置和价格是多少？")
    print("=" * 50)
    response = await agent2.run("MacBook Pro 14 的配置和价格是多少？")
    print(f"\n📝 回答: {response}")


async def demo_multi_source_reasoning(agent_tool, product_tool):
    """演示多源推理"""

    print("\n【5. 多源推理演示】")
    print("-" * 40)

    agent = create_rag_agent(agent_tool, product_tool)

    # 综合查询 + 计算
    print("\n" + "=" * 50)
    print("问题 3: MacBook Air 15 学生优惠价是多少？")
    print("=" * 50)
    response = await agent.run("MacBook Air 15 的价格是多少？如果学生优惠可以省 800 元，最终价格是多少？")
    print(f"\n📝 回答: {response}")


def demo_knowledge_routing():
    """演示知识库路由原理"""
    
    print("\n【6. 知识库路由原理】")
    print("-" * 40)
    
    print("""
Agent 如何选择正确的知识库？

┌─────────────────────────────────────────────────────────────┐
│ 用户问题: "MacBook Pro 的价格是多少？"                       │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ Agent 分析问题，匹配工具描述                                 │
│                                                              │
│ agent_knowledge: "查询 Agent 技术知识..."     ❌ 不匹配      │
│ product_info: "查询产品信息、价格..."         ✅ 匹配！      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ Agent 决定调用 product_info 工具                             │
│ Action: product_info("MacBook Pro 的价格")                  │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 产品知识库检索相关内容，返回结果                             │
└─────────────────────────────────────────────────────────────┘

💡 关键点：

1. 工具描述决定路由
   - 描述要准确反映知识库内容
   - 不同知识库的描述要有区分度

2. 推荐的描述模式
   - "查询 XXX 相关信息，包括 A、B、C 等内容"
   - "用于回答关于 XXX 的问题"

3. 多知识库场景
   - 按主题划分：技术、产品、政策等
   - 按来源划分：内部文档、外部资料等
   - 按时效划分：实时数据、历史档案等
""")


def demo_rag_tool_best_practices():
    """RAG 工具最佳实践"""
    
    print("\n【7. RAG 工具最佳实践】")
    print("-" * 40)
    
    print("""
将 RAG 封装为 Agent 工具的最佳实践：

1. 【知识库划分】
   按主题或场景划分知识库：
   - 通用 FAQ 知识库
   - 产品手册知识库
   - 技术文档知识库
   - 政策规范知识库

2. 【工具描述】
   清晰描述知识库的内容范围：
   ✅ "查询产品价格、配置、优惠活动等信息"
   ❌ "产品知识库"

3. 【检索配置】
   根据场景调整检索参数：
   - similarity_top_k: 召回数量
   - response_mode: 响应生成模式
   - 是否添加 Reranker

4. 【结合其他工具】
   RAG 提供知识，其他工具提供能力：
   - RAG + 计算器 = 智能客服
   - RAG + API = 实时助手
   - RAG + 数据库 = 业务助手

5. 【错误处理】
   知识库查不到时的处理：
   - 返回"未找到相关信息"
   - 触发其他知识库查询
   - 提示用户换个问法
""")


# ============================================================
# 主函数
# ============================================================

async def async_main():
    """异步主函数"""
    print_separator("RAG 作为工具")

    # 打印配置
    Config.print_config()

    # 检查 Ollama 连接
    if not check_ollama_connection():
        return

    # 初始化设置
    init_settings()

    # 1. 创建知识库
    agent_index, product_index = create_knowledge_bases()

    # 2. 创建 QueryEngineTool
    agent_tool, product_tool = demo_query_engine_tool(agent_index, product_index)

    # 3. Agent + RAG
    demo_agent_with_rag(agent_tool, product_tool)

    # 4. 知识查询演示
    await demo_knowledge_query(agent_tool, product_tool)

    # 5. 多源推理
    await demo_multi_source_reasoning(agent_tool, product_tool)

    # 6. 路由原理
    demo_knowledge_routing()

    # 7. 最佳实践
    demo_rag_tool_best_practices()

    print("\n" + "=" * 60)
    print("✅ RAG 作为工具学习完成！")
    print("=" * 60)


def main():
    """同步入口"""
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
