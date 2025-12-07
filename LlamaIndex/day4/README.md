# Day 4：智能代理 - 工具调用与自主决策

## 📚 学习目标

从 RAG 升级到 Agent，让 AI 能调用工具、多步推理、自主决策。

完成本章后，你将掌握：
- Agent 与 RAG 的区别和联系
- 自定义工具的创建方法
- 将 API 和知识库封装为工具
- 多 Agent 协作模式

## ⏱️ 预计时长

3-4 小时

## 🛠️ 环境准备

### 1. 确保 Ollama 运行

```bash
ollama serve
```

### 2. 安装依赖

```bash
cd LlamaIndex/day4
uv sync
```

### 3. 配置环境变量

确保 `LlamaIndex/.env` 文件已配置：

```env
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen3:8b
OLLAMA_EMBED_MODEL=bge-m3:latest
```

## 📂 内容导航

| 序号 | 文件 | 主题 | 时长 |
|------|------|------|------|
| 1 | `01_first_agent.py` | 第一个 Agent | 45min |
| 2 | `02_custom_tools.py` | 自定义工具 | 45min |
| 3 | `03_rag_as_tool.py` | RAG 作为工具 | 45min |
| 4 | `04_multi_agent.py` | 多 Agent 协作 | 45min |

## 🎯 核心知识点

### 1. Agent vs RAG

```
┌─────────────────────────────────────────────────┐
│                   RAG 模式                       │
├─────────────────────────────────────────────────┤
│  用户问题 → 检索知识库 → 生成回答               │
│  特点：单次检索，基于知识库内容回答              │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│                  Agent 模式                      │
├─────────────────────────────────────────────────┤
│  用户问题 → 思考 → 选择工具 → 执行 → 观察 → ... │
│  特点：多步推理，可调用工具，自主决策            │
└─────────────────────────────────────────────────┘
```

### 2. ReAct 模式

```
Thought → Action → Observation → Thought → ...
  思考  →  行动  →    观察    →  再思考 → ...
```

### 3. 工具类型

| 工具类型 | 说明 | 示例 |
|----------|------|------|
| FunctionTool | 将函数转为工具 | 计算器、天气查询 |
| QueryEngineTool | 将 RAG 转为工具 | 知识库查询 |
| 自定义工具 | 继承 BaseTool | 复杂业务逻辑 |

### 4. 多 Agent 协作

```
┌──────────┐    ┌──────────┐    ┌──────────┐
│ 研究Agent │ ──▶│ 写作Agent │ ──▶│ 审核Agent │
└──────────┘    └──────────┘    └──────────┘
```

## 🚀 快速开始

### 运行第一个示例

```bash
cd LlamaIndex/day4
uv run python src/day4/01_first_agent.py
```

### 运行所有示例

```bash
# 第一个 Agent
uv run python src/day4/01_first_agent.py

# 自定义工具
uv run python src/day4/02_custom_tools.py

# RAG 作为工具
uv run python src/day4/03_rag_as_tool.py

# 多 Agent 协作
uv run python src/day4/04_multi_agent.py
```

## 📁 项目结构

```
day4/
├── pyproject.toml           # 项目配置
├── README.md                # 本文件
├── data/
│   ├── knowledge_base.txt   # Agent 技术知识库
│   └── product_info.txt     # 产品信息库
├── storage/                 # 索引存储
└── src/day4/
    ├── __init__.py
    ├── config.py            # 环境配置
    ├── settings.py          # LlamaIndex 设置
    ├── 01_first_agent.py    # 第一个 Agent
    ├── 02_custom_tools.py   # 自定义工具
    ├── 03_rag_as_tool.py    # RAG 作为工具
    └── 04_multi_agent.py    # 多 Agent 协作
```

## ❓ 常见问题

### Q1: Agent 响应很慢？

Agent 需要多次调用 LLM 进行推理，比 RAG 慢是正常的。优化方法：
- 使用更快的模型
- 减少工具数量
- 优化工具描述，帮助 Agent 更快决策

### Q2: Agent 选错工具了？

检查工具描述是否足够清晰：
- 描述要准确反映功能
- 不同工具的描述要有区分度
- 可以添加使用场景说明

### Q3: Agent 陷入循环？

可能的原因：
- 工具返回值不够明确
- 任务描述不清晰
- 可设置 max_iterations 限制步数

### Q4: 如何调试 Agent？

设置 `verbose=True` 观察推理过程：

```python
agent = ReActAgent.from_tools(
    tools=[...],
    verbose=True,  # 显示思考和行动过程
)
```

## 📝 今日收获

学完本章，你应该能够：

- [x] 理解 Agent 与 RAG 的区别
- [x] 创建自定义工具（FunctionTool）
- [x] 将知识库封装为工具（QueryEngineTool）
- [x] 设计多 Agent 协作系统
- [x] 理解 ReAct 推理模式

## ➡️ 下一步

Day 5 将综合运用所学知识，构建一个完整的企业知识库助手：

- 多源数据加载
- 优化的检索层
- Agent 智能助手
- Gradio 交互界面

