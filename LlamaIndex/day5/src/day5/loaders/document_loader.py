"""
Day 5 - 文档加载器
==================
统一的文档加载接口，支持多种数据源。
"""

from pathlib import Path
from typing import List, Optional
from datetime import datetime

from llama_index.core import Document, SimpleDirectoryReader
from llama_index.readers.file import PDFReader

from day5.config import Config


class DocumentLoader:
    """统一文档加载器"""
    
    def __init__(self):
        self.data_dir = Config.DATA_DIR
        
    def load_text_files(self, file_paths: Optional[List[str]] = None) -> List[Document]:
        """加载文本文件"""
        if file_paths:
            docs = SimpleDirectoryReader(input_files=file_paths).load_data()
        else:
            txt_files = list(self.data_dir.glob("*.txt"))
            if not txt_files:
                return []
            docs = SimpleDirectoryReader(input_files=[str(f) for f in txt_files]).load_data()
        
        # 添加元数据
        for doc in docs:
            doc.metadata["source_type"] = "text"
            doc.metadata["load_time"] = datetime.now().isoformat()
        
        return docs
    
    def load_pdf_files(self, file_paths: Optional[List[str]] = None) -> List[Document]:
        """加载 PDF 文件"""
        pdf_reader = PDFReader()
        all_docs = []
        
        if file_paths:
            paths = [Path(p) for p in file_paths]
        else:
            paths = list(self.data_dir.glob("*.pdf"))
        
        for pdf_path in paths:
            if pdf_path.exists():
                docs = pdf_reader.load_data(file=pdf_path)
                for doc in docs:
                    doc.metadata["source_type"] = "pdf"
                    doc.metadata["file_name"] = pdf_path.name
                    doc.metadata["load_time"] = datetime.now().isoformat()
                all_docs.extend(docs)
        
        return all_docs
    
    def load_from_text(self, text: str, metadata: Optional[dict] = None) -> List[Document]:
        """从文本字符串创建文档"""
        meta = metadata or {}
        meta["source_type"] = "text_input"
        meta["load_time"] = datetime.now().isoformat()
        
        return [Document(text=text, metadata=meta)]
    
    def load_all(self) -> List[Document]:
        """加载所有支持的文件"""
        all_docs = []
        
        # 加载文本文件
        txt_docs = self.load_text_files()
        all_docs.extend(txt_docs)
        print(f"  ✅ 加载了 {len(txt_docs)} 个文本文档")
        
        # 加载 PDF 文件
        pdf_docs = self.load_pdf_files()
        all_docs.extend(pdf_docs)
        print(f"  ✅ 加载了 {len(pdf_docs)} 个 PDF 文档")
        
        return all_docs
    
    def get_document_stats(self, docs: List[Document]) -> dict:
        """获取文档统计信息"""
        stats = {
            "total_documents": len(docs),
            "total_characters": sum(len(doc.text) for doc in docs),
            "source_types": {},
        }
        
        for doc in docs:
            source_type = doc.metadata.get("source_type", "unknown")
            stats["source_types"][source_type] = stats["source_types"].get(source_type, 0) + 1
        
        return stats

