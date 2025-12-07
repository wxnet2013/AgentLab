"""
环境变量和配置管理
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# 加载项目根目录的 .env 文件
PROJECT_ROOT = Path(__file__).parents[4]  # LlamaIndex 目录
ENV_FILE = PROJECT_ROOT / ".env"

if ENV_FILE.exists():
    load_dotenv(ENV_FILE)


class Config:
    """配置管理类"""
    
    # Ollama 配置
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    OLLAMA_EMBED_MODEL: str = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3:latest")
    
    # 路径配置
    DAY_DIR: Path = Path(__file__).parents[2]  # day3 目录
    DATA_DIR: Path = DAY_DIR / "data"
    STORAGE_DIR: Path = DAY_DIR / "storage"
    
    @classmethod
    def print_config(cls) -> None:
        """打印当前配置"""
        print("【环境配置】")
        print(f"  OLLAMA_BASE_URL: {cls.OLLAMA_BASE_URL}")
        print(f"  OLLAMA_MODEL: {cls.OLLAMA_MODEL}")
        print(f"  OLLAMA_EMBED_MODEL: {cls.OLLAMA_EMBED_MODEL}")
        print(f"  DATA_DIR: {cls.DATA_DIR}")
        print(f"  STORAGE_DIR: {cls.STORAGE_DIR}")
    
    @classmethod
    def ensure_dirs(cls) -> None:
        """确保必要的目录存在"""
        cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.STORAGE_DIR.mkdir(parents=True, exist_ok=True)

