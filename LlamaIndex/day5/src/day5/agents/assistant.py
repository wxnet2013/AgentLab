"""
Day 5 - 知识库助手
==================
企业知识库智能助手 Agent。
"""

import asyncio
from typing import List, Optional

from llama_index.core.agent import ReActAgent
from llama_index.core.tools import BaseTool

from day5.config import get_llm
from day5.indexing import IndexManager
from day5.agents.tools import create_utility_tools, create_knowledge_tool


class KnowledgeAssistant:
    """知识库智能助手"""
    
    def __init__(self, index_manager: Optional[IndexManager] = None):
        self.index_manager = index_manager
        self.agent: Optional[ReActAgent] = None
        self.tools: List[BaseTool] = []
        
    def setup(self, include_knowledge: bool = True, include_utils: bool = True):
        """初始化助手"""
        self.tools = []
        
        # 添加实用工具
        if include_utils:
            self.tools.extend(create_utility_tools())
            print(f"  ✅ 已添加 {len(create_utility_tools())} 个实用工具")
        
        # 添加知识库工具
        if include_knowledge and self.index_manager and self.index_manager.index:
            query_engine = self.index_manager.get_query_engine(use_reranker=True)
            kb_tool = create_knowledge_tool(
                query_engine=query_engine,
                name="knowledge_base",
                description="查询企业知识库，获取公司政策、产品信息、技术文档等内容。"
            )
            self.tools.append(kb_tool)
            print("  ✅ 已添加知识库查询工具")
        
        # 创建 Agent
        self.agent = ReActAgent(
            tools=self.tools,
            llm=get_llm(),
            verbose=True,
        )
        print("  ✅ 知识库助手初始化完成")
        
    async def chat_async(self, message: str) -> str:
        """异步对话"""
        if self.agent is None:
            return "请先初始化助手"
        
        try:
            response = await self.agent.run(message)
            return str(response)
        except Exception as e:
            return f"处理出错: {e}"
    
    def chat(self, message: str) -> str:
        """同步对话入口"""
        return asyncio.run(self._chat_wrapper(message))
    
    async def _chat_wrapper(self, message: str) -> str:
        """异步包装器"""
        # 每次对话创建新的 Agent 避免状态问题
        self.agent = ReActAgent(
            tools=self.tools,
            llm=get_llm(),
            verbose=False,
        )
        return await self.chat_async(message)
    
    def get_tool_names(self) -> List[str]:
        """获取可用工具列表"""
        return [tool.metadata.name for tool in self.tools]

