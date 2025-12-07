"""
Day 1 - 快速入门：第一个AI问答机器人
====================================

本模块包含 Day 1 的所有示例代码：
- 01_quickstart.py: 最简示例，5行代码体验 RAG
- 02_local_model.py: 配置本地 Ollama 模型
- 03_chat.py: 多轮对话功能

核心组件：
- Config: 环境变量配置管理
- init_settings: LlamaIndex 全局设置初始化
- check_ollama_connection: 检查 Ollama 服务连接
"""

from .config import Config
from .settings import init_settings, check_ollama_connection

__version__ = "0.1.0"

__all__ = [
    "Config",
    "init_settings",
    "check_ollama_connection",
]

