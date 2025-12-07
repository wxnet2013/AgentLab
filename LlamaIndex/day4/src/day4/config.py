"""
Day 4 - config.py
==================
环境变量配置

从 .env 文件加载配置，提供统一的配置访问接口。
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件（从 LlamaIndex 根目录）
env_path = Path(__file__).parents[4] / ".env"
load_dotenv(env_path)


class Config:
    """配置类"""
    
    # Ollama 配置
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3:latest")
    
    # 路径配置
    PROJECT_ROOT = Path(__file__).parents[2]
    DATA_DIR = PROJECT_ROOT / "data"
    STORAGE_DIR = PROJECT_ROOT / "storage"
    
    @classmethod
    def print_config(cls):
        """打印当前配置"""
        print("【环境配置】")
        print(f"  OLLAMA_BASE_URL: {cls.OLLAMA_BASE_URL}")
        print(f"  OLLAMA_MODEL: {cls.OLLAMA_MODEL}")
        print(f"  OLLAMA_EMBED_MODEL: {cls.OLLAMA_EMBED_MODEL}")
        print(f"  DATA_DIR: {cls.DATA_DIR}")
        print(f"  STORAGE_DIR: {cls.STORAGE_DIR}")

