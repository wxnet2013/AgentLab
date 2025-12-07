"""
生成测试数据
============
运行此脚本生成 PDF 和 SQLite 数据库等测试数据

运行方式：
    cd LlamaIndex/day2
    uv run python data/init_test_data.py
"""

import sqlite3
from pathlib import Path


def create_sample_database():
    """创建示例 SQLite 数据库"""
    
    db_path = Path(__file__).parent / "sample.db"
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # 创建产品表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT,
            category TEXT,
            price REAL,
            created_at TEXT
        )
    """)
    
    # 插入示例数据
    products = [
        (1, "LlamaIndex Pro", "企业级 RAG 解决方案，支持大规模文档检索和智能问答", "软件", 999.00, "2024-01-15"),
        (2, "Vector DB Cloud", "全托管的向量数据库服务，支持百万级向量存储", "云服务", 299.00, "2024-02-20"),
        (3, "AI Agent Framework", "智能代理开发框架，支持多工具调用和自主决策", "开发工具", 599.00, "2024-03-10"),
        (4, "Document Parser", "智能文档解析工具，支持 PDF、Word、Excel 等格式", "工具", 199.00, "2024-04-05"),
        (5, "Embedding Model", "高质量中文嵌入模型，1024 维向量表示", "模型", 0.00, "2024-05-01"),
    ]
    
    cursor.executemany("""
        INSERT OR REPLACE INTO products (id, name, description, category, price, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, products)
    
    # 创建文章表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS articles (
            id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            content TEXT,
            author TEXT,
            published_at TEXT
        )
    """)
    
    # 插入示例文章
    articles = [
        (1, "LlamaIndex 入门指南", 
         "LlamaIndex 是一个强大的数据框架，专为构建 LLM 应用而设计。本文介绍如何快速上手 LlamaIndex，包括环境搭建、核心概念和第一个 RAG 应用。",
         "张三", "2024-06-01"),
        (2, "RAG 最佳实践", 
         "检索增强生成（RAG）是当前最流行的 LLM 应用模式。本文总结了在生产环境中使用 RAG 的最佳实践，包括数据处理、检索优化和提示工程。",
         "李四", "2024-06-15"),
        (3, "向量数据库选型指南", 
         "选择合适的向量数据库对 RAG 系统至关重要。本文比较了 Chroma、Milvus、Qdrant 等主流向量数据库的特点和适用场景。",
         "王五", "2024-07-01"),
    ]
    
    cursor.executemany("""
        INSERT OR REPLACE INTO articles (id, title, content, author, published_at)
        VALUES (?, ?, ?, ?, ?)
    """, articles)
    
    conn.commit()
    conn.close()
    
    print(f"✅ 数据库创建成功: {db_path}")
    print(f"   - products 表: {len(products)} 条记录")
    print(f"   - articles 表: {len(articles)} 条记录")


def main():
    print("\n" + "=" * 50)
    print("生成 Day 2 测试数据")
    print("=" * 50 + "\n")
    
    # 创建 SQLite 数据库
    create_sample_database()
    
    print("\n✅ 所有测试数据生成完成！")


if __name__ == "__main__":
    main()

