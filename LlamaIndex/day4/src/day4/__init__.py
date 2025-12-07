"""
Day 4: 智能代理 - 工具调用与自主决策

本模块包含 Agent 相关的示例代码：
- 01_first_agent.py: 第一个 Agent
- 02_custom_tools.py: 自定义工具
- 03_rag_as_tool.py: RAG 作为工具
- 04_multi_agent.py: 多 Agent 协作
"""

from .config import Config
from .settings import init_settings, check_ollama_connection

__all__ = ["Config", "init_settings", "check_ollama_connection"]

