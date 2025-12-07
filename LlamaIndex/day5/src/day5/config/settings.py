"""
Day 5 - 配置管理
================
统一的配置管理，包含 LlamaIndex 全局设置和 Ollama 客户端配置。
"""

import os
from pathlib import Path

import httpx
import requests
from dotenv import load_dotenv
from ollama import Client as OllamaClient, AsyncClient as OllamaAsyncClient
from llama_index.core import Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding


# 加载 .env 文件（从 LlamaIndex 根目录）
env_path = Path(__file__).resolve().parents[4] / ".env"
load_dotenv(env_path)


class Config:
    """配置类"""
    
    # Ollama 配置
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3:latest")
    
    # 路径配置
    PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    STORAGE_DIR = PROJECT_ROOT / "storage"
    
    # 检索配置
    CHUNK_SIZE = 512
    CHUNK_OVERLAP = 50
    SIMILARITY_TOP_K = 5
    RERANK_TOP_N = 3
    
    @classmethod
    def print_config(cls):
        """打印当前配置"""
        print("【环境配置】")
        print(f"  OLLAMA_BASE_URL: {cls.OLLAMA_BASE_URL}")
        print(f"  OLLAMA_MODEL: {cls.OLLAMA_MODEL}")
        print(f"  OLLAMA_EMBED_MODEL: {cls.OLLAMA_EMBED_MODEL}")
        print(f"  DATA_DIR: {cls.DATA_DIR}")
        print(f"  STORAGE_DIR: {cls.STORAGE_DIR}")


def check_ollama_connection() -> bool:
    """检查 Ollama 服务是否可用"""
    try:
        response = requests.get(f"{Config.OLLAMA_BASE_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            print(f"✅ Ollama 服务正常，已安装 {len(models)} 个模型")
            return True
        else:
            print(f"❌ Ollama 服务响应异常: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print(f"❌ 无法连接到 Ollama 服务: {Config.OLLAMA_BASE_URL}")
        return False
    except Exception as e:
        print(f"❌ 检查 Ollama 时出错: {e}")
        return False


def _create_ollama_client(timeout: float = 120.0) -> OllamaClient:
    """创建 Ollama 同步客户端"""
    transport = httpx.HTTPTransport(local_address="0.0.0.0")
    return OllamaClient(
        host=Config.OLLAMA_BASE_URL,
        timeout=timeout,
        transport=transport,
    )


def _create_ollama_async_client(timeout: float = 120.0) -> OllamaAsyncClient:
    """创建 Ollama 异步客户端"""
    transport = httpx.AsyncHTTPTransport(local_address="0.0.0.0")
    return OllamaAsyncClient(
        host=Config.OLLAMA_BASE_URL,
        timeout=timeout,
        transport=transport,
    )


def init_settings() -> None:
    """初始化 LlamaIndex 全局设置"""
    ollama_client = _create_ollama_client(timeout=120.0)
    
    Settings.llm = Ollama(
        model=Config.OLLAMA_MODEL,
        base_url=Config.OLLAMA_BASE_URL,
        request_timeout=120.0,
        client=ollama_client,
    )
    print(f"✅ LLM 已配置: {Config.OLLAMA_MODEL}")
    
    transport = httpx.HTTPTransport(local_address="0.0.0.0")
    Settings.embed_model = OllamaEmbedding(
        model_name=Config.OLLAMA_EMBED_MODEL,
        base_url=Config.OLLAMA_BASE_URL,
        embed_batch_size=10,
        client_kwargs={"transport": transport},
    )
    print(f"✅ Embedding 已配置: {Config.OLLAMA_EMBED_MODEL}")
    
    Settings.chunk_size = Config.CHUNK_SIZE
    Settings.chunk_overlap = Config.CHUNK_OVERLAP


def get_llm() -> Ollama:
    """获取配置好的 LLM 实例（用于 Agent）"""
    ollama_client = _create_ollama_client(timeout=120.0)
    ollama_async_client = _create_ollama_async_client(timeout=120.0)
    return Ollama(
        model=Config.OLLAMA_MODEL,
        base_url=Config.OLLAMA_BASE_URL,
        request_timeout=120.0,
        client=ollama_client,
        async_client=ollama_async_client,
    )

