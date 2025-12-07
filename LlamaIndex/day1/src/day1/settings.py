"""
Day 1 - LlamaIndex Settings 配置
================================
初始化 LlamaIndex 全局设置，使用本地 Ollama 模型
"""

import httpx
from ollama import Client as OllamaClient
from llama_index.core import Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

from .config import Config


def _create_ollama_client(timeout: float = 120.0) -> OllamaClient:
    """
    创建 Ollama 客户端

    使用自定义 httpx transport 强制使用 IPv4，
    避免 macOS 上 httpx 默认使用 IPv6 导致的连接问题。
    """
    transport = httpx.HTTPTransport(local_address="0.0.0.0")
    return OllamaClient(
        host=Config.OLLAMA_BASE_URL,
        timeout=timeout,
        transport=transport,
    )


def _get_ollama_client_kwargs() -> dict:
    """
    获取 Ollama Embedding 客户端配置
    """
    transport = httpx.HTTPTransport(local_address="0.0.0.0")
    return {"transport": transport}


def init_settings() -> None:
    """
    初始化 LlamaIndex 全局设置

    使用本地 Ollama 模型：
    - LLM: qwen3:8b
    - Embedding: bge-m3:latest
    """
    # 创建自定义 Ollama 客户端（解决 IPv6 问题）
    ollama_client = _create_ollama_client(timeout=120.0)
    client_kwargs = _get_ollama_client_kwargs()

    # 配置 LLM（传入自定义 client）
    Settings.llm = Ollama(
        model=Config.OLLAMA_MODEL,
        base_url=Config.OLLAMA_BASE_URL,
        request_timeout=120.0,
        client=ollama_client,
    )

    # 配置 Embedding 模型
    Settings.embed_model = OllamaEmbedding(
        model_name=Config.OLLAMA_EMBED_MODEL,
        base_url=Config.OLLAMA_BASE_URL,
        client_kwargs=client_kwargs,
    )

    print(f"✅ LLM 已配置: {Config.OLLAMA_MODEL}")
    print(f"✅ Embedding 已配置: {Config.OLLAMA_EMBED_MODEL}")


def check_ollama_connection() -> bool:
    """
    检查 Ollama 服务是否可用
    
    Returns:
        bool: True 如果连接成功，False 否则
    """
    import requests
    
    try:
        response = requests.get(f"{Config.OLLAMA_BASE_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            print(f"✅ Ollama 服务正常，已安装 {len(models)} 个模型")
            return True
    except requests.exceptions.ConnectionError:
        print(f"❌ 无法连接到 Ollama 服务: {Config.OLLAMA_BASE_URL}")
        print("   请确保 Ollama 已启动: ollama serve")
    except Exception as e:
        print(f"❌ 检查 Ollama 时出错: {e}")
    
    return False

