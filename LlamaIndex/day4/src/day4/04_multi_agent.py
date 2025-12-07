"""
Day 4 - 04_multi_agent.py
=========================
多 Agent 协作

运行方式：
    cd LlamaIndex/day4
    uv run python src/day4/04_multi_agent.py

学习要点：
    1. 多 Agent 场景分析
    2. Agent 间的协作模式
    3. 简单多 Agent 实现
    4. Workflow 工作流概念
"""

import asyncio

from llama_index.core.agent import ReActAgent
from llama_index.core.tools import FunctionTool

from day4.config import Config
from day4.settings import init_settings, check_ollama_connection, get_llm


def print_separator(title: str):
    """打印分隔符"""
    print(f"\n{'=' * 60}")
    print(f"Day 4 - 04_multi_agent: {title}")
    print('=' * 60)


# ============================================================
# 1. 定义专业工具
# ============================================================

# 研究工具
def search_web(query: str) -> str:
    """在网上搜索信息（模拟）
    
    Args:
        query: 搜索关键词
    """
    # 模拟搜索结果
    results = {
        "AI发展趋势": "2024年AI发展的主要趋势包括：1) 大语言模型持续进化，2) 多模态AI崛起，3) AI Agent 成为热点，4) 本地化部署需求增长。",
        "LlamaIndex": "LlamaIndex 是一个数据框架，用于构建 LLM 应用。它提供数据加载、索引、查询等功能，特别适合 RAG 应用开发。",
        "RAG技术": "RAG（检索增强生成）通过结合检索和生成来提升 LLM 回答的准确性，已成为企业级 AI 应用的标准方案。",
    }
    
    for key, value in results.items():
        if key in query or query in key:
            return f"搜索结果：{value}"
    
    return f"搜索 '{query}' 未找到相关结果"


def analyze_topic(topic: str) -> str:
    """分析一个主题，提取关键点
    
    Args:
        topic: 要分析的主题内容
    """
    # 简单的关键点提取
    return f"主题分析：该内容涉及 AI 技术发展，关键点包括技术进步、应用场景、市场需求等方面。"


# 写作工具
def write_paragraph(topic: str, style: str = "正式") -> str:
    """撰写一段文字
    
    Args:
        topic: 写作主题
        style: 写作风格（正式/轻松）
    """
    if style == "轻松":
        return f"关于{topic}，其实说起来挺有意思的。现在AI发展得飞快，从ChatGPT火遍全球开始，AI就越来越融入我们的日常生活了。"
    else:
        return f"关于{topic}，近年来人工智能技术取得了显著进展。特别是大语言模型的出现，为各行业带来了革命性的变化。"


def format_document(content: str, format_type: str = "文章") -> str:
    """格式化文档
    
    Args:
        content: 要格式化的内容
        format_type: 格式类型（文章/报告/摘要）
    """
    if format_type == "报告":
        return f"# 研究报告\n\n## 概述\n\n{content}\n\n## 结论\n\n以上内容仅供参考。"
    elif format_type == "摘要":
        return f"【摘要】{content[:100]}..."
    else:
        return f"# 文章\n\n{content}"


# 审核工具
def check_facts(content: str) -> str:
    """检查内容的事实准确性（模拟）
    
    Args:
        content: 要检查的内容
    """
    # 模拟审核
    if len(content) < 50:
        return "审核结果：内容过短，建议补充更多细节。"
    return "审核结果：内容基本准确，无明显事实错误。"


def check_style(content: str) -> str:
    """检查写作风格和语法
    
    Args:
        content: 要检查的内容
    """
    return "风格检查：语言流畅，表达清晰，符合规范。"


# ============================================================
# 2. 演示函数
# ============================================================

def demo_multi_agent_concept():
    """多 Agent 概念介绍"""
    
    print("\n【1. 多 Agent 协作概念】")
    print("-" * 40)
    
    print("""
为什么需要多 Agent？

单个 Agent 的局限：
- 工具过多时选择困难
- 职责不清晰
- 难以处理复杂工作流

多 Agent 的优势：
- 专业分工，各司其职
- 降低单个 Agent 的复杂度
- 支持复杂的协作流程

┌─────────────────────────────────────────────────────────────┐
│                    多 Agent 协作示例                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐             │
│   │ 研究Agent │ ──▶│ 写作Agent │ ──▶│ 审核Agent │             │
│   └──────────┘    └──────────┘    └──────────┘             │
│        │               │               │                    │
│        ▼               ▼               ▼                    │
│    搜索信息        撰写内容        检查质量                  │
│    分析主题        格式排版        事实核查                  │
│                                                              │
└─────────────────────────────────────────────────────────────┘
""")


def create_research_agent():
    """创建研究 Agent"""
    return ReActAgent(
        tools=[
            FunctionTool.from_defaults(fn=search_web),
            FunctionTool.from_defaults(fn=analyze_topic),
        ],
        llm=get_llm(),
        verbose=False,
    )


def create_writing_agent():
    """创建写作 Agent"""
    return ReActAgent(
        tools=[
            FunctionTool.from_defaults(fn=write_paragraph),
            FunctionTool.from_defaults(fn=format_document),
        ],
        llm=get_llm(),
        verbose=False,
    )


def create_review_agent():
    """创建审核 Agent"""
    return ReActAgent(
        tools=[
            FunctionTool.from_defaults(fn=check_facts),
            FunctionTool.from_defaults(fn=check_style),
        ],
        llm=get_llm(),
        verbose=False,
    )


def demo_specialized_agents():
    """创建专业 Agent"""

    print("\n【2. 创建专业 Agent】")
    print("-" * 40)

    # 研究 Agent
    research_agent = create_research_agent()
    print("✅ 研究 Agent 已创建（搜索、分析）")

    # 写作 Agent
    writing_agent = create_writing_agent()
    print("✅ 写作 Agent 已创建（撰写、格式化）")

    # 审核 Agent
    review_agent = create_review_agent()
    print("✅ 审核 Agent 已创建（事实核查、风格检查）")

    return research_agent, writing_agent, review_agent


async def demo_simple_collaboration():
    """简单协作演示"""

    print("\n【3. 简单协作演示】")
    print("-" * 40)

    topic = "AI发展趋势"
    print(f"任务：撰写一篇关于「{topic}」的短文\n")

    # 步骤 1：研究（每次创建新 Agent 避免状态问题）
    print("📚 步骤 1: 研究 Agent 搜索资料...")
    research_agent = create_research_agent()
    research_result = await research_agent.run(f"搜索关于 {topic} 的信息")
    print(f"   研究结果: {str(research_result)[:100]}...")

    # 步骤 2：写作
    print("\n✍️  步骤 2: 写作 Agent 撰写内容...")
    writing_agent = create_writing_agent()
    writing_result = await writing_agent.run(f"根据以下信息撰写一段关于{topic}的文字：{research_result}")
    print(f"   写作结果: {str(writing_result)[:100]}...")

    # 步骤 3：审核
    print("\n🔍 步骤 3: 审核 Agent 检查内容...")
    review_agent = create_review_agent()
    review_result = await review_agent.run(f"检查以下内容的质量：{writing_result}")
    print(f"   审核结果: {str(review_result)[:100]}...")

    print("\n✅ 协作完成！")


def demo_orchestrator_pattern():
    """协调器模式"""
    
    print("\n【4. 协调器模式】")
    print("-" * 40)
    
    print("""
多 Agent 协作的常见模式：

1. 【顺序执行】
   Agent A → Agent B → Agent C
   
   适用：流水线式任务
   示例：研究 → 写作 → 审核

2. 【并行执行】
   ┌→ Agent A ─┐
   │           ├→ 汇总
   └→ Agent B ─┘
   
   适用：独立任务并行
   示例：同时搜索多个数据源

3. 【协调器模式】
   
         ┌──────────┐
         │ 协调 Agent │
         └────┬─────┘
              │
    ┌─────────┼─────────┐
    ▼         ▼         ▼
  Agent A  Agent B  Agent C
   
   协调 Agent 负责：
   - 任务分解
   - 分配给专业 Agent
   - 汇总结果
   
4. 【讨论模式】
   
   Agent A ←→ Agent B
      ↑          ↓
      └── Agent C ──┘
   
   适用：需要多方观点
   示例：辩论、头脑风暴
""")


def demo_workflow_concept():
    """工作流概念"""
    
    print("\n【5. Workflow 工作流】")
    print("-" * 40)
    
    print("""
LlamaIndex Workflow 是一种事件驱动的编排方式：

┌─────────────────────────────────────────────────────────────┐
│                    Workflow 工作流                          │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌─────────┐  事件  ┌─────────┐  事件  ┌─────────┐         │
│  │ Step 1  │ ────▶ │ Step 2  │ ────▶ │ Step 3  │         │
│  │ 研究    │       │ 写作    │       │ 审核    │         │
│  └─────────┘       └─────────┘       └─────────┘         │
│       │                 │                 │                 │
│       ▼                 ▼                 ▼                 │
│   发送事件          发送事件          返回结果               │
│                                                              │
└─────────────────────────────────────────────────────────────┘

核心概念：

1. Step（步骤）
   - 工作流的基本单元
   - 接收事件，执行逻辑，发送事件

2. Event（事件）
   - 步骤间的通信方式
   - 携带数据和状态

3. Context（上下文）
   - 共享状态
   - 跨步骤数据传递

优势：
- 清晰的流程定义
- 灵活的错误处理
- 支持条件分支
- 可视化友好
""")


def demo_best_practices():
    """多 Agent 最佳实践"""
    
    print("\n【6. 多 Agent 最佳实践】")
    print("-" * 40)
    
    print("""
设计多 Agent 系统的建议：

1. 【明确职责边界】
   ✅ 每个 Agent 专注一个领域
   ❌ 一个 Agent 什么都做

2. 【合理划分粒度】
   ✅ 2-5 个 Agent 协作
   ❌ 太多 Agent 增加协调成本

3. 【定义清晰接口】
   ✅ Agent 间通过结构化数据通信
   ❌ 依赖复杂的自然语言理解

4. 【处理失败情况】
   ✅ 每个环节有降级策略
   ❌ 一个环节失败全部失败

5. 【可观测性】
   ✅ 记录每个 Agent 的输入输出
   ✅ 追踪完整的执行链路

6. 【迭代优化】
   ✅ 先简单后复杂
   ✅ 持续观察改进

常见应用场景：
| 场景 | Agent 组合 |
|------|-----------|
| 内容创作 | 研究 + 写作 + 审核 |
| 客户服务 | 分类 + 专家 + 确认 |
| 数据分析 | 提取 + 分析 + 报告 |
| 代码开发 | 设计 + 编写 + 测试 |
""")


# ============================================================
# 主函数
# ============================================================

async def async_main():
    """异步主函数"""
    print_separator("多 Agent 协作")

    # 打印配置
    Config.print_config()

    # 检查 Ollama 连接
    if not check_ollama_connection():
        return

    # 初始化设置
    init_settings()

    # 1. 概念介绍
    demo_multi_agent_concept()

    # 2. 创建专业 Agent
    demo_specialized_agents()

    # 3. 简单协作演示
    await demo_simple_collaboration()

    # 4. 协调器模式
    demo_orchestrator_pattern()

    # 5. 工作流概念
    demo_workflow_concept()

    # 6. 最佳实践
    demo_best_practices()

    print("\n" + "=" * 60)
    print("✅ 多 Agent 协作学习完成！")
    print("=" * 60)


def main():
    """同步入口"""
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
