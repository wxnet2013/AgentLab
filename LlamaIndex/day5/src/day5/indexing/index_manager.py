"""
Day 5 - 索引管理器
==================
管理索引的创建、存储和检索。
"""

from pathlib import Path
from typing import List, Optional

from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage,
    Document,
)
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.query_engine import RetrieverQueryEngine

from day5.config import Config


class IndexManager:
    """索引管理器"""
    
    def __init__(self, index_name: str = "default"):
        self.index_name = index_name
        self.storage_path = Config.STORAGE_DIR / index_name
        self.index: Optional[VectorStoreIndex] = None
        
    def create_index(self, documents: List[Document]) -> VectorStoreIndex:
        """从文档创建索引"""
        print(f"📚 创建索引: {self.index_name}")
        self.index = VectorStoreIndex.from_documents(documents)
        print(f"  ✅ 索引创建完成，包含 {len(documents)} 个文档")
        return self.index
    
    def save_index(self) -> None:
        """持久化索引"""
        if self.index is None:
            raise ValueError("没有可保存的索引")
        
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.index.storage_context.persist(persist_dir=str(self.storage_path))
        print(f"  💾 索引已保存到: {self.storage_path}")
    
    def load_index(self) -> Optional[VectorStoreIndex]:
        """加载已有索引"""
        if not self.storage_path.exists():
            print(f"  ⚠️ 索引不存在: {self.storage_path}")
            return None
        
        print(f"📂 加载索引: {self.index_name}")
        storage_context = StorageContext.from_defaults(persist_dir=str(self.storage_path))
        self.index = load_index_from_storage(storage_context)
        print(f"  ✅ 索引加载完成")
        return self.index
    
    def get_or_create_index(self, documents: List[Document]) -> VectorStoreIndex:
        """获取或创建索引"""
        existing = self.load_index()
        if existing:
            return existing
        return self.create_index(documents)
    
    def add_documents(self, documents: List[Document]) -> None:
        """向索引添加文档"""
        if self.index is None:
            raise ValueError("请先创建或加载索引")
        
        for doc in documents:
            self.index.insert(doc)
        print(f"  ✅ 添加了 {len(documents)} 个文档到索引")
    
    def get_retriever(
        self,
        similarity_top_k: int = None,
    ) -> VectorIndexRetriever:
        """获取检索器"""
        if self.index is None:
            raise ValueError("请先创建或加载索引")
        
        top_k = similarity_top_k or Config.SIMILARITY_TOP_K
        return VectorIndexRetriever(index=self.index, similarity_top_k=top_k)
    
    def get_query_engine(
        self,
        similarity_top_k: int = None,
        use_reranker: bool = True,
        rerank_top_n: int = None,
    ) -> RetrieverQueryEngine:
        """获取查询引擎"""
        retriever = self.get_retriever(similarity_top_k)
        
        node_postprocessors = []
        if use_reranker:
            top_n = rerank_top_n or Config.RERANK_TOP_N
            reranker = SentenceTransformerRerank(
                model="cross-encoder/ms-marco-MiniLM-L-6-v2",
                top_n=top_n,
            )
            node_postprocessors.append(reranker)
        
        return RetrieverQueryEngine.from_args(
            retriever=retriever,
            node_postprocessors=node_postprocessors,
        )
    
    def delete_index(self) -> None:
        """删除索引"""
        import shutil
        if self.storage_path.exists():
            shutil.rmtree(self.storage_path)
            print(f"  🗑️ 索引已删除: {self.storage_path}")
        self.index = None

