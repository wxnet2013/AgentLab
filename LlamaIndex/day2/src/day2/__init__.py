"""
Day 2 - 数据加载：多源数据处理
================================

本模块包含 Day 2 的所有示例代码：
- 01_pdf_loader.py: PDF 文档加载
- 02_web_loader.py: 网页内容抓取
- 03_database_loader.py: 数据库连接
- 04_chunking.py: 文档切分策略
- 05_metadata.py: 元数据管理
- 06_persistence.py: 索引持久化
- 07_multi_source.py: 多源知识库实战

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

