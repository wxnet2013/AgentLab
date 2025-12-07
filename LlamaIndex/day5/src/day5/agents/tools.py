"""
Day 5 - 工具定义
================
定义 Agent 可用的各种工具。
"""

from datetime import datetime
from typing import Optional

from llama_index.core.tools import FunctionTool, QueryEngineTool


def get_current_time() -> str:
    """获取当前时间
    
    Returns:
        格式化的当前时间字符串
    """
    return datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")


def calculate(expression: str) -> str:
    """计算数学表达式
    
    Args:
        expression: 数学表达式，如 "1+2*3"
        
    Returns:
        计算结果
    """
    try:
        # 只允许安全的数学运算
        allowed_chars = set("0123456789+-*/.() ")
        if not all(c in allowed_chars for c in expression):
            return "表达式包含不支持的字符"
        result = eval(expression)
        return f"{expression} = {result}"
    except Exception as e:
        return f"计算错误: {e}"


def search_web(query: str) -> str:
    """搜索网络信息（模拟）
    
    Args:
        query: 搜索关键词
        
    Returns:
        搜索结果
    """
    # 模拟搜索结果
    mock_results = {
        "LlamaIndex": "LlamaIndex 是一个用于构建 LLM 应用的数据框架，支持数据加载、索引和查询。",
        "RAG": "RAG (Retrieval-Augmented Generation) 是一种结合检索和生成的技术，可以提升 LLM 回答的准确性。",
        "Agent": "AI Agent 是具有自主决策能力的智能体，可以使用工具完成复杂任务。",
    }
    
    for key, value in mock_results.items():
        if key.lower() in query.lower():
            return value
    
    return f"未找到关于 '{query}' 的相关信息"


def create_utility_tools() -> list:
    """创建实用工具列表"""
    return [
        FunctionTool.from_defaults(
            fn=get_current_time,
            name="get_time",
            description="获取当前时间"
        ),
        FunctionTool.from_defaults(
            fn=calculate,
            name="calculator",
            description="计算数学表达式，支持加减乘除和括号"
        ),
        FunctionTool.from_defaults(
            fn=search_web,
            name="web_search",
            description="搜索网络获取信息（模拟）"
        ),
    ]


def create_knowledge_tool(query_engine, name: str, description: str) -> QueryEngineTool:
    """创建知识库查询工具"""
    return QueryEngineTool.from_defaults(
        query_engine=query_engine,
        name=name,
        description=description,
    )

