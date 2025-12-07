# 五天上手 LlamaIndex - 本地开发实践

> 🎯 目标读者：有 Python 基础，想快速掌握 LLM 应用开发的开发者  
> ⏰ 学习时长：每天 2-4 小时  
> 💻 环境：本地开发为主，可选 OpenAI 或 Ollama

---

## Day 1：快速入门 - 第一个AI问答机器人

### 学习目标
零基础跑通 LlamaIndex，理解 RAG 核心原理

### 内容大纲

1. **环境搭建**（25min）
   - Python 3.9+ 环境检查
   - pip install llama-index
   - OpenAI API Key 配置
   - 验证安装成功

2. **5分钟体验**（15min）
   - 5行代码跑通第一个示例
   - 观察输入输出
   - 初步感受 RAG 能力

3. **理解RAG原理**（20min）
   - 什么是 RAG？为什么需要它？
   - RAG vs 微调 vs 提示工程
   - 一张图看懂 RAG 流程

4. **核心概念**（25min）
   - Document：原始数据的容器
   - Node：切分后的文本块
   - Index：可检索的数据结构
   - Embedding：文本的向量表示

5. **本地文件问答**（30min）
   - 准备测试文档（TXT/MD）
   - SimpleDirectoryReader 使用
   - 创建索引并查询
   - 查看检索到的源文档

6. **本地模型方案**（35min）
   - Ollama 安装与模型下载
   - 配置 LlamaIndex 使用 Ollama
   - 本地 Embedding 模型配置
   - 完全离线运行测试

7. **多轮对话**（25min）
   - Query Engine vs Chat Engine
   - 对话历史管理
   - 上下文理解测试

8. **今日总结**（15min）
   - 核心代码回顾
   - 常见报错处理

### 今日产出
- ✅ 一个能读取本地文件的问答机器人
- ✅ 支持 OpenAI 或 Ollama 两种模式
- ✅ 实现多轮对话功能

---

## Day 2：数据加载 - 多源数据处理

### 学习目标
掌握多种数据源的加载，构建整合多系统数据的知识库

### 内容大纲

1. **PDF文档处理**（35min）
   - PDFReader 基础使用
   - 处理扫描版 PDF 的方案
   - LlamaParse 介绍（复杂PDF）

2. **网页内容抓取**（30min）
   - SimpleWebPageReader 使用
   - 批量抓取多个页面
   - 处理动态渲染页面

3. **REST API 数据** ⭐（45min）
   - 直接从 API 创建 Document
   - JSON 数据的文本化策略
   - 自定义 API Reader 类
   - 处理分页和认证

4. **数据库连接**（30min）
   - DatabaseReader 使用
   - SQL 查询结果转 Document
   - 字段映射策略

5. **文档切分策略**（35min）
   - 为什么要切分？
   - chunk_size 和 chunk_overlap
   - 不同切分器对比
   - 如何选择合适的参数

6. **元数据管理**（30min）
   - metadata 的作用
   - 标记数据来源 (source)
   - 自定义业务字段
   - 元数据在检索中的应用

7. **索引持久化**（25min）
   - 保存索引到本地
   - 加载已有索引
   - 增量更新策略

8. **实战：多源知识库**（40min）
   - 整合 PDF + API + 网页
   - 统一元数据规范
   - 按来源过滤查询

### 今日产出
- ✅ 掌握 PDF、网页、API、数据库等多种数据源加载
- ✅ 能编写自定义 Reader 处理特殊数据源
- ✅ 完成多源知识库的构建和持久化

---

## Day 3：检索优化 - 提升回答准确率

### 学习目标
掌握 RAG 优化技巧，解决"检索不准、回答不对"的问题

### 内容大纲

1. **问题诊断**（25min）
   - 检索不准的三大原因
   - 如何判断是检索问题还是生成问题
   - 调试技巧：查看检索结果

2. **基础参数调优**（25min）
   - similarity_top_k 调整
   - 检索数量与效果的关系
   - 实验对比不同参数

3. **Embedding 模型**（35min）
   - 不同 Embedding 模型对比
   - 中文场景推荐模型
   - 英文场景推荐模型
   - 更换模型的影响测试

4. **混合检索** ⭐（45min）
   - 语义检索 vs 关键词检索
   - BM25 检索器使用
   - QueryFusionRetriever 融合
   - 效果对比实验

5. **重排序 Reranker** ⭐（40min）
   - 为什么需要重排序
   - Cohere Rerank 使用
   - 本地 Reranker 方案（bge-reranker）
   - 重排序前后效果对比

6. **查询转换**（30min）
   - 查询改写的意义
   - HyDE 技术原理
   - 子查询分解

7. **响应合成优化**（25min）
   - 不同响应模式对比
   - refine vs compact vs tree_summarize
   - 根据场景选择模式

8. **效果评估**（30min）
   - 评估指标介绍
   - 构建测试集
   - 对比优化前后效果

### 今日产出
- ✅ 掌握 5+ 种 RAG 优化技巧
- ✅ 理解并实现混合检索策略
- ✅ 掌握 Reranker 重排序技术
- ✅ 显著提升知识库问答准确率

---

## Day 4：智能代理 - 工具调用与自主决策

### 学习目标
从 RAG 升级到 Agent，让 AI 能调用工具、多步推理、自主决策

### 内容大纲

1. **Agent 概念**（25min）
   - RAG vs Agent 的本质区别
   - Agent 的能力边界
   - 什么场景需要 Agent

2. **第一个 Agent**（30min）
   - FunctionTool 基础使用
   - 让 AI 学会计算
   - 观察 Agent 的推理过程

3. **自定义工具** ⭐（45min）
   - 函数转工具的方法
   - 工具描述的重要性
   - 参数类型和校验
   - 工具返回值设计

4. **调用外部 API**（40min）
   - 封装 API 为工具
   - 查天气、查股票示例
   - 错误处理和超时

5. **RAG as Tool** ⭐（35min）
   - 把知识库封装为工具
   - Agent + RAG 的结合
   - 多知识库路由

6. **多步推理**（35min）
   - ReAct 模式详解
   - 观察推理链路
   - 复杂问题分解

7. **Workflow 工作流**（40min）
   - 事件驱动架构
   - 定义工作流步骤
   - 状态管理

8. **多 Agent 协作**（40min）
   - 多 Agent 场景分析
   - AgentWorkflow 使用
   - 研究-写作-审核示例

### 今日产出
- ✅ 理解 Agent 与 RAG 的区别和联系
- ✅ 掌握自定义工具的创建方法
- ✅ 能将 API 和知识库封装为工具
- ✅ 掌握多 Agent 协作模式

---

## Day 5：综合实战 - 企业知识库助手

### 学习目标
整合前四天所学，构建一个功能完整的企业知识库助手

### 内容大纲

1. **项目规划**（30min）
   - 功能需求梳理
   - 技术方案设计
   - 项目结构规划

2. **数据层实现**（50min）
   - 多源数据加载模块
   - 统一的 Reader 工厂
   - 元数据规范定义
   - 增量更新机制

3. **索引层实现**（40min）
   - 索引构建与管理
   - 持久化存储配置
   - 索引更新策略

4. **检索层实现**（40min）
   - 混合检索配置
   - Reranker 集成
   - 元数据过滤支持

5. **Agent层实现**（45min）
   - 工具定义与注册
   - Agent 配置
   - 对话记忆管理

6. **交互界面**（45min）
   - Gradio 界面搭建
   - 对话窗口
   - 数据源选择
   - 文件上传功能

7. **测试与调优**（35min）
   - 功能测试
   - 效果调优
   - 常见问题修复

8. **总结与展望**（20min）
   - 项目回顾
   - 最佳实践总结
   - 进阶学习方向

### 项目结构
```
enterprise_kb_assistant/
├── config/
│   └── settings.py          # 配置管理
├── loaders/
│   ├── __init__.py
│   ├── base.py              # 基础 Reader
│   ├── pdf_loader.py        # PDF 加载
│   ├── api_loader.py        # API 加载
│   └── web_loader.py        # 网页加载
├── indexing/
│   ├── __init__.py
│   ├── index_manager.py     # 索引管理
│   └── retriever.py         # 检索器配置
├── agents/
│   ├── __init__.py
│   ├── tools.py             # 工具定义
│   └── assistant.py         # Agent 配置
├── ui/
│   └── gradio_app.py        # Gradio 界面
├── data/                    # 数据目录
├── storage/                 # 索引存储
├── main.py                  # 主入口
└── requirements.txt
```

### 今日产出
- ✅ 完成项目架构设计和代码组织
- ✅ 实现多源数据加载模块
- ✅ 实现优化的检索层
- ✅ 实现 Agent 智能助手
- ✅ 完成 Gradio 交互界面
- ✅ 项目可本地运行和测试

---

## 学习路径图

```
Day1          Day2          Day3          Day4          Day5
入门基础  ──▶  数据加载  ──▶  检索优化  ──▶  智能代理  ──▶  综合实战
   │             │             │             │             │
   ▼             ▼             ▼             ▼             ▼
RAG原理       PDF/API       混合检索      Agent工具     完整项目
Document      元数据        Reranker      多Agent       Gradio界面
Chat Engine   持久化        效果评估      Workflow      最佳实践
   │             │             │             │             │
   ▼             ▼             ▼             ▼             ▼
问答机器人    多源知识库    高精度RAG     智能助手      企业级应用
```

---

## 学习成果

完成五天学习后，你将掌握：

| 能力项 | 掌握程度 |
|--------|---------|
| LlamaIndex 核心概念 | ⭐⭐⭐⭐⭐ |
| 多源数据加载 | ⭐⭐⭐⭐⭐ |
| 自定义 Reader 开发 | ⭐⭐⭐⭐ |
| RAG 检索优化 | ⭐⭐⭐⭐⭐ |
| Agent 工具开发 | ⭐⭐⭐⭐ |
| 多 Agent 协作 | ⭐⭐⭐ |
| 完整项目开发 | ⭐⭐⭐⭐ |

