"""
Day 2 - 01_pdf_loader.py
========================
PDF 文档加载

运行方式：
    cd LlamaIndex/day2
    uv sync
    uv run python src/day2/01_pdf_loader.py

学习要点：
    1. SimpleDirectoryReader 加载 PDF
    2. PDFReader 单独加载 PDF
    3. 处理 PDF 的常见问题
    4. LlamaParse 介绍（复杂 PDF）
"""

from pathlib import Path

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.readers.file import PDFReader

from day2.config import Config
from day2.settings import init_settings, check_ollama_connection


def demo_simple_directory_reader() -> None:
    """演示 SimpleDirectoryReader 加载文本文件"""

    print("\n【1. SimpleDirectoryReader 加载文档】")
    print("-" * 40)

    # SimpleDirectoryReader 可以自动识别文件类型
    # 支持：.txt, .pdf, .docx, .md, .csv, .json 等
    documents = SimpleDirectoryReader(
        input_dir=str(Config.DATA_DIR),
        recursive=True,  # 递归加载子目录
        exclude_hidden=True,  # 排除隐藏文件
        required_exts=[".txt"],  # 只加载指定扩展名
    ).load_data()

    print(f"加载了 {len(documents)} 个文档")

    for i, doc in enumerate(documents):
        print(f"\n文档 {i + 1}:")
        print(f"  文件名: {doc.metadata.get('file_name', 'unknown')}")
        print(f"  字符数: {len(doc.text)}")
        print(f"  内容预览: {doc.text[:100]}...")


def demo_file_metadata() -> None:
    """演示文件元数据"""

    print("\n【2. 文件元数据】")
    print("-" * 40)

    # 加载时自动提取元数据
    documents = SimpleDirectoryReader(
        input_dir=str(Config.DATA_DIR / "articles"),
        file_metadata=lambda file_path: {
            "file_name": Path(file_path).name,
            "file_path": str(file_path),
            "source": "local_articles",
            "category": "技术文章",
        },
    ).load_data()

    print(f"加载了 {len(documents)} 个文档")

    for doc in documents:
        print("\n文档元数据:")
        for key, value in doc.metadata.items():
            print(f"  {key}: {value}")


def explain_pdf_loading() -> None:
    """讲解 PDF 加载的方法"""

    print("\n【3. PDF 加载方法】")
    print("-" * 40)

    print(
        """
PDF 加载有多种方法：

1. SimpleDirectoryReader（推荐）
   - 自动识别 PDF 并使用合适的解析器
   - 支持混合文件类型的目录
   
   ```python
   documents = SimpleDirectoryReader("./pdfs").load_data()
   ```

2. PDFReader（精细控制）
   - 专门的 PDF 解析器
   - 可以指定页码范围
   
   ```python
   from llama_index.readers.file import PDFReader
   
   reader = PDFReader()
   documents = reader.load_data(
       file_path="document.pdf",
       extra_info={"source": "manual"}
   )
   ```

3. LlamaParse（复杂 PDF）
   - 处理表格、图片、多栏布局
   - 需要 API Key
   
   ```python
   from llama_parse import LlamaParse
   
   parser = LlamaParse(api_key="...")
   documents = parser.load_data("complex.pdf")
   ```

常见问题及解决方案：

1. 扫描版 PDF（图片）
   - 使用 OCR 工具预处理
   - 或使用 LlamaParse

2. 中文乱码
   - 确保 PDF 内嵌字体
   - 使用 pypdf 的中文支持

3. 表格数据丢失
   - 使用 LlamaParse
   - 或专门的表格提取库（如 tabula-py）
"""
    )


def demo_pdf_reader() -> None:
    """使用 PDFReader 实战加载示例 PDF 文档"""

    print("\n【4. PDFReader 实战演示】")
    print("-" * 40)

    pdf_path = Config.DATA_DIR / "nvda_10k.pdf"
    if not pdf_path.exists():
        print(f"⚠️ 未找到示例 PDF 文件: {pdf_path}")
        print("   请将 nvda_10k.pdf 放到 day2/data 目录后重试")
        return

    reader = PDFReader()
    documents = reader.load_data(file=pdf_path)
    print(f"✅ 使用 PDFReader 成功加载 PDF，得到 {len(documents)} 个 Document")

    if documents:
        doc = documents[0]
        preview = doc.text[:500].replace("\n", " ")
        print("示例文档元数据:")
        for key, value in doc.metadata.items():
            print(f"  {key}: {value}")
        print("\n内容预览:")
        print(preview + ("..." if len(doc.text) > 500 else ""))


def demo_query_documents() -> None:
    """演示文档查询"""

    print("\n【5. 文档查询演示】")
    print("-" * 40)

    # 加载所有文档
    documents = SimpleDirectoryReader(
        input_dir=str(Config.DATA_DIR),
        recursive=True,
        required_exts=[".txt"],
    ).load_data()

    print(f"加载了 {len(documents)} 个文档，创建索引...")

    # 创建索引
    index = VectorStoreIndex.from_documents(documents)

    # 查询
    query_engine = index.as_query_engine()

    queries = [
        "什么是 RAG？它有什么优势？",
        "有哪些常见的向量数据库？",
        "如何进行文档切分？",
    ]

    for query in queries:
        print(f"\n问题: {query}")
        response = query_engine.query(query)
        print(f"回答: {response}")
        print("-" * 40)


def main() -> None:
    """主函数"""

    print("\n" + "=" * 60)
    print("Day 2 - 01_pdf_loader: PDF 文档加载")
    print("=" * 60)

    # 1. 检查 Ollama
    Config.print_config()
    if not check_ollama_connection():
        return

    # 2. 初始化设置
    init_settings()

    # 3. 演示 SimpleDirectoryReader
    demo_simple_directory_reader()

    # 4. 演示文件元数据
    demo_file_metadata()

    # 5. 讲解 PDF 加载方法
    explain_pdf_loading()

    # 6. PDFReader 实战演示
    demo_pdf_reader()

    # 7. 文档查询演示
    demo_query_documents()

    print("\n" + "=" * 60)
    print("✅ PDF 加载学习完成！")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
