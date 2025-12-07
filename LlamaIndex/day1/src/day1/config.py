"""
Day 1 - 配置管理
================
加载环境变量并提供统一的配置接口
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# 加载根目录的 .env 文件
# config.py 位于 LlamaIndex/day1/src/day1/config.py
# parents[0] = day1/, parents[1] = src/, parents[2] = day1/, parents[3] = LlamaIndex/
env_path = Path(__file__).resolve().parents[3] / ".env"  # LlamaIndex/.env
load_dotenv(env_path)


class Config:
    """配置类"""
    
    # Ollama 配置
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    OLLAMA_EMBED_MODEL: str = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3:latest")
    
    @classmethod
    def print_config(cls):
        """打印当前配置"""
        print("=" * 50)
        print("当前配置：")
        print(f"  OLLAMA_BASE_URL: {cls.OLLAMA_BASE_URL}")
        print(f"  OLLAMA_MODEL: {cls.OLLAMA_MODEL}")
        print(f"  OLLAMA_EMBED_MODEL: {cls.OLLAMA_EMBED_MODEL}")
        print("=" * 50)

