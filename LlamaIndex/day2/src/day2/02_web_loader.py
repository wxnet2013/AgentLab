"""
Day 2 - 02_web_loader.py
========================
网页内容抓取

运行方式：
    cd LlamaIndex/day2
    uv run python src/day2/02_web_loader.py

学习要点：
    1. SimpleWebPageReader 基础使用
    2. 批量抓取多个页面
    3. 自定义 Reader 抓取网页
    4. 处理动态渲染页面的方案
"""

from typing import List
import requests

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.readers.base import BaseReader

from day2.config import Config
from day2.settings import init_settings, check_ollama_connection


class SimpleWebReader(BaseReader):
    """简单的网页读取器"""
    
    def __init__(self, timeout: int = 10):
        self.timeout = timeout
    
    def load_data(self, urls: List[str]) -> List[Document]:
        """从 URL 列表加载数据"""
        documents = []
        
        for url in urls:
            try:
                response = requests.get(url, timeout=self.timeout)
                response.raise_for_status()
                
                # 提取文本（简单处理）
                text = response.text
                
                # 尝试解析 HTML 标题
                title = url
                if "<title>" in text.lower():
                    start = text.lower().find("<title>") + 7
                    end = text.lower().find("</title>")
                    if end > start:
                        title = text[start:end].strip()
                
                # 移除 HTML 标签（简单处理）
                import re
                text = re.sub(r'<script[^>]*>.*?</script>', '', text, flags=re.DOTALL)
                text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL)
                text = re.sub(r'<[^>]+>', ' ', text)
                text = re.sub(r'\s+', ' ', text).strip()
                
                doc = Document(
                    text=text[:5000],  # 限制长度
                    metadata={
                        "source": "web",
                        "url": url,
                        "title": title,
                    }
                )
                documents.append(doc)
                print(f"  ✅ 成功抓取: {url[:50]}...")
                
            except Exception as e:
                print(f"  ❌ 抓取失败 {url}: {e}")
        
        return documents


def demo_simple_web_reader():
    """演示简单网页抓取"""
    
    print("\n【1. SimpleWebReader 抓取网页】")
    print("-" * 40)
    
    # 使用一些简单的测试 URL
    urls = [
        "https://httpbin.org/html",  # 测试页面
    ]
    
    reader = SimpleWebReader(timeout=10)
    documents = reader.load_data(urls)
    
    print(f"\n成功加载 {len(documents)} 个文档")
    
    for doc in documents:
        print(f"\n文档信息:")
        print(f"  URL: {doc.metadata.get('url')}")
        print(f"  标题: {doc.metadata.get('title')}")
        print(f"  内容长度: {len(doc.text)} 字符")
        print(f"  内容预览: {doc.text[:200]}...")
    
    return documents


def demo_custom_api_reader():
    """演示从 API 加载数据"""
    
    print("\n【2. 从 API 加载数据】")
    print("-" * 40)
    
    # 使用公开的测试 API
    api_url = "https://jsonplaceholder.typicode.com/posts"
    
    try:
        response = requests.get(api_url, timeout=10)
        response.raise_for_status()
        posts = response.json()[:5]  # 只取前 5 条
        
        print(f"从 API 获取了 {len(posts)} 条数据")
        
        # 转换为 Document
        documents = []
        for post in posts:
            doc = Document(
                text=f"标题: {post['title']}\n\n内容: {post['body']}",
                metadata={
                    "source": "api",
                    "api_url": api_url,
                    "post_id": post["id"],
                    "user_id": post["userId"],
                }
            )
            documents.append(doc)
            print(f"  - Post {post['id']}: {post['title'][:30]}...")
        
        return documents
        
    except Exception as e:
        print(f"❌ API 请求失败: {e}")
        return []


def explain_web_loading():
    """讲解网页加载的方法"""
    
    print("\n【3. 网页加载方法总结】")
    print("-" * 40)
    
    print("""
网页加载的几种方法：

1. SimpleWebPageReader（llama-index 内置）
   - 适合静态页面
   - 自动提取文本内容
   
   ```python
   from llama_index.readers.web import SimpleWebPageReader
   
   reader = SimpleWebPageReader()
   documents = reader.load_data(urls=["https://example.com"])
   ```

2. BeautifulSoupWebReader
   - 更精细的 HTML 解析
   - 可以指定提取的标签
   
   ```python
   from llama_index.readers.web import BeautifulSoupWebReader
   
   reader = BeautifulSoupWebReader()
   documents = reader.load_data(urls=["https://example.com"])
   ```

3. 自定义 Reader
   - 完全控制抓取逻辑
   - 处理特殊网站结构
   - 添加自定义元数据

4. 动态渲染页面
   - 使用 Selenium 或 Playwright
   - 等待 JavaScript 加载完成
   
   ```python
   from playwright.sync_api import sync_playwright
   
   with sync_playwright() as p:
       browser = p.chromium.launch()
       page = browser.new_page()
       page.goto("https://example.com")
       content = page.content()
       browser.close()
   ```

注意事项：
1. 遵守 robots.txt 和网站规则
2. 添加适当的请求延迟
3. 设置合理的 User-Agent
4. 处理网络异常和超时
""")


def demo_query_web_content():
    """演示查询网页内容"""
    
    print("\n【4. 查询网页内容】")
    print("-" * 40)
    
    # 创建一些模拟的文档
    documents = [
        Document(
            text="Python 是一种高级编程语言，以其简洁的语法和强大的生态系统著称。Python 广泛应用于 Web 开发、数据科学、人工智能等领域。",
            metadata={"source": "web", "url": "https://example.com/python"}
        ),
        Document(
            text="LlamaIndex 是一个用于构建 LLM 应用的数据框架。它提供了数据加载、索引构建、查询引擎等功能，帮助开发者快速构建 RAG 系统。",
            metadata={"source": "web", "url": "https://example.com/llamaindex"}
        ),
        Document(
            text="向量数据库是专门用于存储和检索向量的数据库。常见的向量数据库包括 Chroma、Milvus、Pinecone 等。",
            metadata={"source": "web", "url": "https://example.com/vectordb"}
        ),
    ]
    
    print(f"创建了 {len(documents)} 个模拟文档")
    
    # 创建索引
    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine()
    
    # 查询
    query = "LlamaIndex 是什么？有什么功能？"
    print(f"\n问题: {query}")
    response = query_engine.query(query)
    print(f"回答: {response}")
    
    # 显示来源
    print("\n来源:")
    for node in response.source_nodes:
        print(f"  - {node.metadata.get('url')}")


def main():
    """主函数"""
    
    print("\n" + "=" * 60)
    print("Day 2 - 02_web_loader: 网页内容抓取")
    print("=" * 60)
    
    # 1. 检查 Ollama
    Config.print_config()
    if not check_ollama_connection():
        return
    
    # 2. 初始化设置
    init_settings()
    
    # 3. 演示网页抓取
    demo_simple_web_reader()
    
    # 4. 演示 API 数据加载
    demo_custom_api_reader()
    
    # 5. 讲解方法总结
    explain_web_loading()
    
    # 6. 查询演示
    demo_query_web_content()
    
    print("\n" + "=" * 60)
    print("✅ 网页加载学习完成！")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

