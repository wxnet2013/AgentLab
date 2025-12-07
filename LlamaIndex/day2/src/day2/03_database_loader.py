"""
Day 2 - 03_database_loader.py
=============================
数据库连接与数据加载

运行方式：
    cd LlamaIndex/day2
    uv run python data/init_test_data.py  # 先生成测试数据
    uv run python src/day2/03_database_loader.py

学习要点：
    1. SQLite 数据库连接
    2. SQL 查询结果转 Document
    3. 自定义字段映射
    4. 元数据提取策略
"""

import sqlite3
from typing import List, Dict, Any, Optional
from pathlib import Path

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.readers.base import BaseReader

from day2.config import Config
from day2.settings import init_settings, check_ollama_connection


class SQLiteReader(BaseReader):
    """SQLite 数据库读取器"""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
    
    def load_data(
        self,
        query: str,
        text_columns: List[str],
        metadata_columns: Optional[List[str]] = None,
    ) -> List[Document]:
        """
        从 SQL 查询结果加载数据
        
        Args:
            query: SQL 查询语句
            text_columns: 用于构建文本的列名列表
            metadata_columns: 用于元数据的列名列表
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute(query)
        rows = cursor.fetchall()
        
        documents = []
        for row in rows:
            row_dict = dict(row)
            
            # 构建文本内容
            text_parts = []
            for col in text_columns:
                if col in row_dict and row_dict[col]:
                    text_parts.append(f"{col}: {row_dict[col]}")
            text = "\n".join(text_parts)
            
            # 构建元数据
            metadata = {"source": "database", "db_path": self.db_path}
            if metadata_columns:
                for col in metadata_columns:
                    if col in row_dict:
                        metadata[col] = row_dict[col]
            
            doc = Document(text=text, metadata=metadata)
            documents.append(doc)
        
        conn.close()
        return documents


def ensure_test_db():
    """确保测试数据库存在"""
    db_path = Config.DATA_DIR / "sample.db"
    
    if not db_path.exists():
        print("测试数据库不存在，正在创建...")
        # 导入并运行初始化脚本
        import subprocess
        import sys
        result = subprocess.run(
            [sys.executable, str(Config.DATA_DIR / "init_test_data.py")],
            cwd=str(Config.PROJECT_ROOT),
            capture_output=True,
            text=True
        )
        if result.returncode != 0:
            print(f"创建失败: {result.stderr}")
            return None
    
    return db_path


def demo_sqlite_reader():
    """演示 SQLite 数据读取"""
    
    print("\n【1. SQLite 数据读取】")
    print("-" * 40)
    
    db_path = ensure_test_db()
    if not db_path:
        return []
    
    reader = SQLiteReader(str(db_path))
    
    # 加载产品数据
    documents = reader.load_data(
        query="SELECT * FROM products",
        text_columns=["name", "description"],
        metadata_columns=["id", "category", "price", "created_at"],
    )
    
    print(f"从 products 表加载了 {len(documents)} 个文档")
    
    for i, doc in enumerate(documents[:3]):
        print(f"\n文档 {i + 1}:")
        print(f"  内容: {doc.text[:100]}...")
        print(f"  元数据: {doc.metadata}")
    
    return documents


def demo_multiple_tables():
    """演示多表数据加载"""
    
    print("\n【2. 多表数据加载】")
    print("-" * 40)
    
    db_path = ensure_test_db()
    if not db_path:
        return []
    
    reader = SQLiteReader(str(db_path))
    
    all_documents = []
    
    # 加载产品数据
    products = reader.load_data(
        query="SELECT * FROM products",
        text_columns=["name", "description"],
        metadata_columns=["id", "category", "price"],
    )
    # 添加表名标识
    for doc in products:
        doc.metadata["table"] = "products"
    all_documents.extend(products)
    print(f"  products: {len(products)} 条")
    
    # 加载文章数据
    articles = reader.load_data(
        query="SELECT * FROM articles",
        text_columns=["title", "content"],
        metadata_columns=["id", "author", "published_at"],
    )
    for doc in articles:
        doc.metadata["table"] = "articles"
    all_documents.extend(articles)
    print(f"  articles: {len(articles)} 条")
    
    print(f"\n总共加载了 {len(all_documents)} 个文档")
    
    return all_documents


def demo_query_database_content():
    """演示查询数据库内容"""
    
    print("\n【3. 查询数据库内容】")
    print("-" * 40)
    
    db_path = ensure_test_db()
    if not db_path:
        return
    
    reader = SQLiteReader(str(db_path))
    
    # 加载所有数据
    all_docs = []
    
    products = reader.load_data(
        query="SELECT * FROM products",
        text_columns=["name", "description"],
        metadata_columns=["category", "price"],
    )
    all_docs.extend(products)
    
    articles = reader.load_data(
        query="SELECT * FROM articles",
        text_columns=["title", "content"],
        metadata_columns=["author"],
    )
    all_docs.extend(articles)
    
    # 创建索引
    print(f"创建索引（{len(all_docs)} 个文档）...")
    index = VectorStoreIndex.from_documents(all_docs)
    query_engine = index.as_query_engine()
    
    # 查询
    queries = [
        "有什么 RAG 相关的产品或文章？",
        "向量数据库相关的内容有哪些？",
    ]
    
    for query in queries:
        print(f"\n问题: {query}")
        response = query_engine.query(query)
        print(f"回答: {response}")


def explain_database_loading():
    """讲解数据库加载方法"""
    
    print("\n【4. 数据库加载方法总结】")
    print("-" * 40)
    
    print("""
数据库数据加载的要点：

1. 使用 SQLAlchemy 连接各种数据库
   ```python
   from sqlalchemy import create_engine
   
   # SQLite
   engine = create_engine("sqlite:///data.db")
   
   # PostgreSQL
   engine = create_engine("postgresql://user:pass@host/db")
   
   # MySQL
   engine = create_engine("mysql://user:pass@host/db")
   ```

2. 字段映射策略
   - text_columns: 构成 Document 文本的字段
   - metadata_columns: 用于过滤和追溯的字段
   - 考虑字段重要性和检索需求

3. 大数据量处理
   - 使用分页查询（LIMIT + OFFSET）
   - 流式读取，避免内存溢出
   - 增量同步，只处理新数据

4. 元数据设计
   - 添加表名、主键等标识
   - 添加时间戳用于增量更新
   - 添加分类字段用于过滤检索

5. LlamaIndex 内置 Reader
   ```python
   from llama_index.readers.database import DatabaseReader
   
   reader = DatabaseReader(
       uri="sqlite:///data.db"
   )
   documents = reader.load_data(query="SELECT * FROM table")
   ```
""")


def main():
    """主函数"""
    
    print("\n" + "=" * 60)
    print("Day 2 - 03_database_loader: 数据库连接")
    print("=" * 60)
    
    # 1. 检查 Ollama
    Config.print_config()
    if not check_ollama_connection():
        return
    
    # 2. 初始化设置
    init_settings()
    
    # 3. 演示 SQLite 读取
    demo_sqlite_reader()
    
    # 4. 演示多表加载
    demo_multiple_tables()
    
    # 5. 查询演示
    demo_query_database_content()
    
    # 6. 方法总结
    explain_database_loading()
    
    print("\n" + "=" * 60)
    print("✅ 数据库加载学习完成！")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

