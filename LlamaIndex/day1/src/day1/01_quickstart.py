"""
Day 1 - 01_quickstart.py
========================
最简示例：5行代码体验 LlamaIndex RAG

运行方式：
    cd LlamaIndex/day1
    uv sync
    uv run python src/day1/01_quickstart.py

学习要点：
    1. SimpleDirectoryReader：从目录加载文档
    2. VectorStoreIndex：创建向量索引
    3. as_query_engine()：创建查询引擎
    4. query()：执行自然语言查询
"""

from pathlib import Path

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader

# 导入配置
from day1.settings import init_settings, check_ollama_connection


def main():
    """主函数：演示最简单的 RAG 流程"""
    
    print("\n" + "=" * 60)
    print("Day 1 - 01_quickstart: 最简 RAG 示例")
    print("=" * 60 + "\n")
    
    # 1. 检查 Ollama 服务
    print("【步骤 1】检查 Ollama 服务...")
    if not check_ollama_connection():
        return
    
    # 2. 初始化 LlamaIndex 设置
    print("\n【步骤 2】初始化 LlamaIndex 设置...")
    init_settings()
    
    # 3. 加载文档
    print("\n【步骤 3】加载文档...")
    data_dir = Path(__file__).parent.parent.parent / "data"
    documents = SimpleDirectoryReader(str(data_dir)).load_data()
    print(f"✅ 加载了 {len(documents)} 个文档")
    
    # 4. 创建索引
    print("\n【步骤 4】创建向量索引（首次运行需要一些时间）...")
    index = VectorStoreIndex.from_documents(documents)
    print("✅ 索引创建完成")
    
    # 5. 创建查询引擎
    print("\n【步骤 5】创建查询引擎...")
    query_engine = index.as_query_engine()
    print("✅ 查询引擎已就绪")
    
    # 6. 执行查询
    print("\n【步骤 6】执行查询...")
    print("-" * 40)
    
    query = "LlamaIndex 是什么？有哪些核心功能？"
    print(f"问题：{query}\n")
    
    response = query_engine.query(query)
    print(f"回答：\n{response}")
    
    # 7. 查看来源
    print("\n" + "-" * 40)
    print("【来源文档】")
    for i, node in enumerate(response.source_nodes, 1):
        print(f"\n来源 {i}:")
        print(f"  相似度: {node.score:.4f}")
        print(f"  内容预览: {node.node.text[:100]}...")
    
    print("\n" + "=" * 60)
    print("✅ 恭喜！你已成功运行第一个 LlamaIndex 应用！")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

