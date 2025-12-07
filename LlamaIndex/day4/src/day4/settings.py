"""
Day 4 - settings.py
===================
LlamaIndex 全局设置

初始化 LLM 和 Embedding 模型，配置全局 Settings。
包含 macOS IPv6 问题的修复。
"""

import httpx
import requests
from ollama import Client as OllamaClient, AsyncClient as OllamaAsyncClient
from llama_index.core import Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

from .config import Config


def check_ollama_connection() -> bool:
    """检查 Ollama 服务是否可用"""
    try:
        response = requests.get(
            f"{Config.OLLAMA_BASE_URL}/api/tags",
            timeout=5
        )
        if response.status_code == 200:
            models = response.json().get("models", [])
            print(f"✅ Ollama 服务正常，已安装 {len(models)} 个模型")
            return True
        else:
            print(f"❌ Ollama 服务响应异常: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print(f"❌ 无法连接到 Ollama 服务: {Config.OLLAMA_BASE_URL}")
        print("   请确保 Ollama 已启动: ollama serve")
        return False
    except Exception as e:
        print(f"❌ 检查 Ollama 时出错: {e}")
        return False


def _create_ollama_client(timeout: float = 120.0) -> OllamaClient:
    """
    创建 Ollama 同步客户端

    使用自定义 httpx transport 强制使用 IPv4，
    避免 macOS 上 httpx 默认使用 IPv6 导致的连接问题。
    """
    transport = httpx.HTTPTransport(local_address="0.0.0.0")
    return OllamaClient(
        host=Config.OLLAMA_BASE_URL,
        timeout=timeout,
        transport=transport,
    )


def _create_ollama_async_client(timeout: float = 120.0) -> OllamaAsyncClient:
    """
    创建 Ollama 异步客户端

    Agent 使用异步调用，需要配置 async_client。
    使用自定义 httpx transport 强制使用 IPv4。
    """
    transport = httpx.AsyncHTTPTransport(local_address="0.0.0.0")
    return OllamaAsyncClient(
        host=Config.OLLAMA_BASE_URL,
        timeout=timeout,
        transport=transport,
    )


def init_settings() -> None:
    """初始化 LlamaIndex 全局设置"""

    # 创建自定义 Ollama 客户端（解决 macOS IPv6 问题）
    ollama_client = _create_ollama_client(timeout=120.0)

    # 配置 LLM
    Settings.llm = Ollama(
        model=Config.OLLAMA_MODEL,
        base_url=Config.OLLAMA_BASE_URL,
        request_timeout=120.0,
        client=ollama_client,
    )
    print(f"✅ LLM 已配置: {Config.OLLAMA_MODEL}")

    # 配置 Embedding 模型
    transport = httpx.HTTPTransport(local_address="0.0.0.0")
    client_kwargs = {"transport": transport}

    Settings.embed_model = OllamaEmbedding(
        model_name=Config.OLLAMA_EMBED_MODEL,
        base_url=Config.OLLAMA_BASE_URL,
        embed_batch_size=10,
        client_kwargs=client_kwargs,
    )
    print(f"✅ Embedding 已配置: {Config.OLLAMA_EMBED_MODEL}")

    # 配置默认切分参数
    Settings.chunk_size = 512
    Settings.chunk_overlap = 50


def get_llm() -> Ollama:
    """获取配置好的 LLM 实例（用于 Agent 等需要显式传入 LLM 的场景）

    Agent 使用异步调用，需要同时配置 client 和 async_client。
    """
    ollama_client = _create_ollama_client(timeout=120.0)
    ollama_async_client = _create_ollama_async_client(timeout=120.0)
    return Ollama(
        model=Config.OLLAMA_MODEL,
        base_url=Config.OLLAMA_BASE_URL,
        request_timeout=120.0,
        client=ollama_client,
        async_client=ollama_async_client,
    )
