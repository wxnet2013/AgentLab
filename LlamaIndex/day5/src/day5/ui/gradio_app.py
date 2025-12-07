"""
Day 5 - Gradio 界面
===================
企业知识库助手的 Web 界面。
"""

import gradio as gr
from typing import List, Tuple

from day5.config import Config, init_settings, check_ollama_connection
from day5.loaders import DocumentLoader
from day5.indexing import IndexManager
from day5.agents import KnowledgeAssistant


# 全局变量
assistant: KnowledgeAssistant = None
index_manager: IndexManager = None


def initialize_system():
    """初始化系统"""
    global assistant, index_manager
    
    if not check_ollama_connection():
        return "❌ Ollama 服务未启动，请先启动 Ollama"
    
    init_settings()
    
    # 加载文档
    loader = DocumentLoader()
    docs = loader.load_all()
    
    if not docs:
        return "⚠️ 未找到任何文档，请在 data 目录添加 txt 或 pdf 文件"
    
    # 创建索引
    index_manager = IndexManager("enterprise_kb")
    index_manager.create_index(docs)
    index_manager.save_index()
    
    # 创建助手
    assistant = KnowledgeAssistant(index_manager)
    assistant.setup()
    
    stats = loader.get_document_stats(docs)
    return f"""✅ 系统初始化完成！
    
📊 文档统计:
- 总文档数: {stats['total_documents']}
- 总字符数: {stats['total_characters']}
- 来源类型: {stats['source_types']}

🛠️ 可用工具: {assistant.get_tool_names()}
"""


def chat(message: str, history: List[Tuple[str, str]]) -> Tuple[str, List[Tuple[str, str]]]:
    """处理对话"""
    global assistant

    if assistant is None:
        return "请先点击「初始化系统」按钮", history

    response = assistant.chat(message)
    history.append((message, response))
    return "", history


def upload_file(file) -> str:
    """处理文件上传"""
    global assistant, index_manager
    
    if file is None:
        return "请选择文件"
    
    loader = DocumentLoader()
    
    if file.name.endswith('.txt'):
        docs = loader.load_text_files([file.name])
    elif file.name.endswith('.pdf'):
        docs = loader.load_pdf_files([file.name])
    else:
        return "不支持的文件格式，请上传 txt 或 pdf 文件"
    
    if index_manager and index_manager.index:
        index_manager.add_documents(docs)
        index_manager.save_index()
        return f"✅ 已添加文件: {file.name}，包含 {len(docs)} 个文档片段"
    
    return "请先初始化系统"


def create_app() -> gr.Blocks:
    """创建 Gradio 应用"""

    with gr.Blocks(title="企业知识库助手") as app:
        gr.Markdown("""
        # 🏢 企业知识库助手
        
        基于 LlamaIndex 构建的智能知识库问答系统，支持多源数据加载、智能检索和对话。
        """)
        
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="对话", height=400)
                msg = gr.Textbox(label="输入问题", placeholder="请输入您的问题...")
                with gr.Row():
                    submit_btn = gr.Button("发送", variant="primary")
                    clear_btn = gr.Button("清空对话")
            
            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ 系统控制")
                init_btn = gr.Button("初始化系统", variant="secondary")
                init_output = gr.Textbox(label="系统状态", lines=8)
                
                gr.Markdown("### 📁 文件上传")
                file_input = gr.File(label="上传文档 (txt/pdf)")
                upload_btn = gr.Button("添加到知识库")
                upload_output = gr.Textbox(label="上传结果")
        
        # 事件绑定
        init_btn.click(initialize_system, outputs=init_output)
        submit_btn.click(chat, inputs=[msg, chatbot], outputs=[msg, chatbot])
        msg.submit(chat, inputs=[msg, chatbot], outputs=[msg, chatbot])
        clear_btn.click(lambda: [], outputs=chatbot)
        upload_btn.click(upload_file, inputs=file_input, outputs=upload_output)
    
    return app

