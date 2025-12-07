"""
Day 2 - config.py
=================
环境变量配置管理

从根目录 LlamaIndex/.env 加载配置
"""

import os
from pathlib import Path

from dotenv import load_dotenv


# 加载 .env 文件（从 day2/src/day2 向上 3 级到 LlamaIndex/）
env_path = Path(__file__).resolve().parents[3] / ".env"
load_dotenv(env_path)


class Config:
    """配置类：集中管理所有配置项"""

    # Ollama 配置
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    OLLAMA_EMBED_MODEL: str = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3:latest")

    # 项目路径
    PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]  # day2/
    DATA_DIR: Path = PROJECT_ROOT / "data"
    STORAGE_DIR: Path = PROJECT_ROOT / "storage"

    @classmethod
    def print_config(cls) -> None:
        """打印当前配置"""
        print("\n【环境配置】")
        print(f"  OLLAMA_BASE_URL: {cls.OLLAMA_BASE_URL}")
        print(f"  OLLAMA_MODEL: {cls.OLLAMA_MODEL}")
        print(f"  OLLAMA_EMBED_MODEL: {cls.OLLAMA_EMBED_MODEL}")
        print(f"  DATA_DIR: {cls.DATA_DIR}")
        print(f"  STORAGE_DIR: {cls.STORAGE_DIR}")

