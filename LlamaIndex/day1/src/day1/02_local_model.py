"""
Day 1 - 02_local_model.py
=========================
深入理解本地模型配置

运行方式：
    cd LlamaIndex/day1
    uv run python src/day1/02_local_model.py

学习要点：
    1. Ollama LLM 配置详解
    2. Ollama Embedding 配置详解
    3. 测试模型连接
    4. 理解 Document 和 Node 的概念
"""

from pathlib import Path

import httpx
from ollama import Client as OllamaClient
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

from day1.config import Config
from day1.settings import check_ollama_connection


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


def configure_models():
    """配置本地模型（详细版本）"""

    print("\n【配置 LLM】")
    print(f"  模型: {Config.OLLAMA_MODEL}")
    print(f"  服务地址: {Config.OLLAMA_BASE_URL}")

    # 创建自定义 Ollama 客户端（解决 macOS IPv6 问题）
    ollama_client = _create_ollama_client(timeout=120.0)

    # 配置 LLM
    # Ollama 参数说明：
    # - model: 模型名称（需要先通过 ollama pull 下载）
    # - base_url: Ollama 服务地址
    # - request_timeout: 请求超时时间（秒），生成较长文本时需要较长时间
    # - temperature: 生成温度，越高越随机（0-1）
    # - client: 自定义 Ollama 客户端（解决 IPv6 问题）
    Settings.llm = Ollama(
        model=Config.OLLAMA_MODEL,
        base_url=Config.OLLAMA_BASE_URL,
        request_timeout=120.0,
        temperature=0.7,
        client=ollama_client,
    )

    print("\n【配置 Embedding 模型】")
    print(f"  模型: {Config.OLLAMA_EMBED_MODEL}")

    # 创建 Embedding 客户端配置
    transport = httpx.HTTPTransport(local_address="0.0.0.0")
    client_kwargs = {"transport": transport}

    # 配置 Embedding 模型
    # OllamaEmbedding 参数说明：
    # - model_name: 嵌入模型名称
    # - base_url: Ollama 服务地址
    # - embed_batch_size: 批量处理大小
    # - client_kwargs: 传递给 Ollama 客户端的额外参数
    Settings.embed_model = OllamaEmbedding(
        model_name=Config.OLLAMA_EMBED_MODEL,
        base_url=Config.OLLAMA_BASE_URL,
        embed_batch_size=10,
        client_kwargs=client_kwargs,
    )

    print("\n✅ 模型配置完成")


def test_llm():
    """测试 LLM 模型"""
    
    print("\n【测试 LLM】")
    print("发送测试请求...")
    
    response = Settings.llm.complete("你好，请用一句话介绍自己。")
    print(f"模型回复: {response.text}")


def test_embedding():
    """测试 Embedding 模型"""
    
    print("\n【测试 Embedding】")
    print("生成测试向量...")
    
    text = "LlamaIndex 是一个强大的 LLM 应用开发框架"
    embedding = Settings.embed_model.get_text_embedding(text)
    
    print(f"输入文本: {text}")
    print(f"向量维度: {len(embedding)}")
    print(f"向量前5维: {embedding[:5]}")


def explore_documents():
    """探索 Document 和 Node 的概念"""
    
    print("\n【探索 Document 和 Node】")
    
    # 加载文档
    data_dir = Path(__file__).parent.parent.parent / "data"
    documents = SimpleDirectoryReader(str(data_dir)).load_data()
    
    print(f"\n加载了 {len(documents)} 个 Document")
    
    # 查看 Document 结构
    doc = documents[0]
    print(f"\nDocument 结构:")
    print(f"  - doc_id: {doc.doc_id}")
    print(f"  - text 长度: {len(doc.text)} 字符")
    print(f"  - metadata: {doc.metadata}")
    print(f"  - text 预览: {doc.text[:200]}...")
    
    # 创建索引时会自动将 Document 切分为 Node
    print("\n创建索引（Document → Node）...")
    index = VectorStoreIndex.from_documents(documents)
    
    # 查看 Node
    nodes = list(index.docstore.docs.values())
    print(f"\n切分后得到 {len(nodes)} 个 Node")
    
    if nodes:
        node = nodes[0]
        print(f"\nNode 结构:")
        print(f"  - node_id: {node.node_id}")
        print(f"  - text 长度: {len(node.text)} 字符")
        print(f"  - metadata: {node.metadata}")
    
    return index


def main():
    """主函数"""
    
    print("\n" + "=" * 60)
    print("Day 1 - 02_local_model: 本地模型配置详解")
    print("=" * 60)
    
    # 1. 检查 Ollama
    Config.print_config()
    if not check_ollama_connection():
        return
    
    # 2. 配置模型
    configure_models()
    
    # 3. 测试 LLM
    test_llm()
    
    # 4. 测试 Embedding
    test_embedding()
    
    # 5. 探索 Document 和 Node
    index = explore_documents()
    
    # 6. 简单查询测试
    print("\n【查询测试】")
    query_engine = index.as_query_engine()
    response = query_engine.query("LlamaIndex 有哪些应用场景？")
    print(f"问题: LlamaIndex 有哪些应用场景？")
    print(f"回答: {response}")
    
    print("\n" + "=" * 60)
    print("✅ 本地模型配置学习完成！")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

