"""
Day 4 - 02_custom_tools.py
==========================
自定义工具

运行方式：
    cd LlamaIndex/day4
    uv run python src/day4/02_custom_tools.py

学习要点：
    1. 函数转工具的多种方法
    2. 工具描述的最佳实践
    3. 参数类型和校验
    4. API 工具封装
"""

import asyncio
import json
from datetime import datetime
from typing import Optional

from llama_index.core.agent import ReActAgent
from llama_index.core.tools import FunctionTool

from day4.config import Config
from day4.settings import init_settings, check_ollama_connection, get_llm


def print_separator(title: str):
    """打印分隔符"""
    print(f"\n{'=' * 60}")
    print(f"Day 4 - 02_custom_tools: {title}")
    print('=' * 60)


# ============================================================
# 1. 基础工具定义
# ============================================================

def get_current_time() -> str:
    """获取当前时间
    
    Returns:
        格式化的当前时间字符串
    """
    now = datetime.now()
    return now.strftime("%Y年%m月%d日 %H:%M:%S")


def get_weather(city: str) -> str:
    """获取指定城市的天气信息（模拟）
    
    Args:
        city: 城市名称
        
    Returns:
        天气信息的 JSON 字符串
    """
    # 模拟天气数据
    weather_data = {
        "北京": {"temp": 15, "condition": "晴", "humidity": 45},
        "上海": {"temp": 18, "condition": "多云", "humidity": 65},
        "广州": {"temp": 25, "condition": "阴", "humidity": 80},
        "深圳": {"temp": 26, "condition": "晴", "humidity": 70},
        "杭州": {"temp": 17, "condition": "小雨", "humidity": 85},
    }
    
    if city in weather_data:
        data = weather_data[city]
        return f"{city}天气：{data['condition']}，温度 {data['temp']}°C，湿度 {data['humidity']}%"
    else:
        return f"抱歉，暂不支持查询 {city} 的天气"


def search_product(keyword: str, max_price: Optional[float] = None) -> str:
    """搜索产品信息
    
    Args:
        keyword: 搜索关键词
        max_price: 最高价格限制（可选）
        
    Returns:
        匹配的产品列表
    """
    # 模拟产品数据
    products = [
        {"name": "MacBook Pro 14", "price": 14999, "category": "电脑"},
        {"name": "MacBook Air 15", "price": 10999, "category": "电脑"},
        {"name": "iPhone 15 Pro", "price": 7999, "category": "手机"},
        {"name": "iPad Pro 11", "price": 6999, "category": "平板"},
        {"name": "AirPods Pro 2", "price": 1899, "category": "耳机"},
    ]
    
    # 搜索匹配
    results = []
    for p in products:
        if keyword.lower() in p["name"].lower() or keyword in p["category"]:
            if max_price is None or p["price"] <= max_price:
                results.append(p)
    
    if results:
        return json.dumps(results, ensure_ascii=False)
    else:
        return f"没有找到匹配 '{keyword}' 的产品"


def calculate_discount(original_price: float, discount_rate: float) -> str:
    """计算折扣后的价格
    
    Args:
        original_price: 原价
        discount_rate: 折扣率（如 0.8 表示 8 折）
        
    Returns:
        折后价格信息
    """
    final_price = original_price * discount_rate
    saved = original_price - final_price
    return f"原价 {original_price} 元，{int(discount_rate*10)} 折后为 {final_price:.2f} 元，节省 {saved:.2f} 元"


# ============================================================
# 2. 演示函数
# ============================================================

def create_utility_agent():
    """创建工具 Agent"""
    # 创建工具
    time_tool = FunctionTool.from_defaults(fn=get_current_time)
    weather_tool = FunctionTool.from_defaults(fn=get_weather)
    search_tool = FunctionTool.from_defaults(fn=search_product)
    discount_tool = FunctionTool.from_defaults(fn=calculate_discount)

    # 创建 Agent（新版 API）
    agent = ReActAgent(
        tools=[time_tool, weather_tool, search_tool, discount_tool],
        llm=get_llm(),
        verbose=True,
    )

    return agent, [time_tool, weather_tool, search_tool, discount_tool]


def demo_basic_tools():
    """演示基础工具使用"""

    print("\n【1. 基础工具创建】")
    print("-" * 40)

    agent, tools = create_utility_agent()

    print("已创建 4 个工具:")
    for tool in tools:
        desc = tool.metadata.description[:50] if tool.metadata.description else "无描述"
        print(f"  - {tool.metadata.name}: {desc}...")

    return agent


async def demo_tool_usage(agent):
    """演示工具使用"""

    print("\n【2. 工具调用演示】")
    print("-" * 40)

    # 测试时间查询
    print("\n" + "=" * 50)
    print("问题 1: 现在几点了？")
    print("=" * 50)
    response = await agent.run("现在几点了？")
    print(f"\n📝 回答: {response}")

    # 测试天气查询（使用新 Agent 避免状态问题）
    new_agent, _ = create_utility_agent()
    print("\n" + "=" * 50)
    print("问题 2: 北京和上海的天气怎么样？")
    print("=" * 50)
    response = await new_agent.run("北京和上海的天气怎么样？")
    print(f"\n📝 回答: {response}")


async def demo_complex_query():
    """演示复杂查询"""

    print("\n【3. 复杂查询演示】")
    print("-" * 40)

    agent, _ = create_utility_agent()

    # 产品搜索 + 折扣计算
    print("\n" + "=" * 50)
    print("问题 3: 帮我搜索价格在 10000 以内的电脑，并计算打 9 折后的价格")
    print("=" * 50)
    response = await agent.run("帮我搜索价格在 10000 元以内的电脑，并计算打 9 折后的价格")
    print(f"\n📝 回答: {response}")


def demo_tool_best_practices():
    """工具设计最佳实践"""
    
    print("\n【4. 工具设计最佳实践】")
    print("-" * 40)
    
    print("""
工具设计的关键原则：

┌─────────────────────────────────────────────────────────────┐
│ 1. 清晰的函数文档                                            │
├─────────────────────────────────────────────────────────────┤
│   def get_weather(city: str) -> str:                        │
│       '''获取指定城市的天气信息                              │
│                                                              │
│       Args:                                                  │
│           city: 城市名称，如"北京"、"上海"                   │
│                                                              │
│       Returns:                                               │
│           包含温度、天气状况的描述字符串                      │
│       '''                                                    │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ 2. 明确的参数类型                                            │
├─────────────────────────────────────────────────────────────┤
│   ✅ 好: def search(keyword: str, limit: int = 10)          │
│   ❌ 差: def search(keyword, limit)                          │
│                                                              │
│   类型提示帮助 Agent 正确传参                                │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ 3. 有意义的返回值                                            │
├─────────────────────────────────────────────────────────────┤
│   ✅ 好: return f"北京天气：晴，15°C"                        │
│   ❌ 差: return {"temp": 15, "code": 1}                      │
│                                                              │
│   返回人类可读的描述，而不是原始数据                          │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ 4. 错误处理                                                  │
├─────────────────────────────────────────────────────────────┤
│   ✅ 好: return "抱歉，无法查询该城市的天气"                  │
│   ❌ 差: raise Exception("City not found")                   │
│                                                              │
│   优雅处理错误，返回有用的错误信息                            │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ 5. 工具职责单一                                              │
├─────────────────────────────────────────────────────────────┤
│   ✅ 好: get_weather(), get_temperature()                   │
│   ❌ 差: get_weather_and_calculate_temp_and_suggest()        │
│                                                              │
│   一个工具做一件事，Agent 会组合使用                          │
└─────────────────────────────────────────────────────────────┘
""")


def demo_custom_tool_with_metadata():
    """演示自定义工具元数据"""
    
    print("\n【5. 自定义工具元数据】")
    print("-" * 40)
    
    # 使用自定义名称和描述
    def my_calculator(expression: str) -> str:
        """这是原始的文档字符串"""
        try:
            # 安全的表达式计算
            result = eval(expression, {"__builtins__": {}}, {})
            return f"计算结果: {result}"
        except Exception:
            return "无法计算该表达式"
    
    # 自定义元数据
    calc_tool = FunctionTool.from_defaults(
        fn=my_calculator,
        name="expression_calculator",
        description="计算数学表达式，支持加减乘除和括号。输入如 '(1+2)*3' 的表达式字符串。"
    )
    
    print("自定义工具元数据:")
    print(f"  名称: {calc_tool.metadata.name}")
    print(f"  描述: {calc_tool.metadata.description}")
    
    print("\n💡 使用场景:")
    print("   - 当函数名不够直观时，使用 name 参数")
    print("   - 当 docstring 不够清晰时，使用 description 参数")
    print("   - 为相似工具起不同的名字以便区分")


# ============================================================
# 主函数
# ============================================================

async def async_main():
    """异步主函数"""
    print_separator("自定义工具")

    # 打印配置
    Config.print_config()

    # 检查 Ollama 连接
    if not check_ollama_connection():
        return

    # 初始化设置
    init_settings()

    # 1. 创建基础工具
    agent = demo_basic_tools()

    # 2. 工具使用演示
    await demo_tool_usage(agent)

    # 3. 复杂查询
    await demo_complex_query()

    # 4. 最佳实践
    demo_tool_best_practices()

    # 5. 自定义元数据
    demo_custom_tool_with_metadata()

    print("\n" + "=" * 60)
    print("✅ 自定义工具学习完成！")
    print("=" * 60)


def main():
    """同步入口"""
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
