"""
ReactAgent 类 - 基于 LangChain 的智能体实现

该类实现了一个具备以下能力的智能客服智能体：
1. 智能问答服务 - 基于知识库回答用户问题
2. 使用报告生成 - 根据用户使用数据生成个性化报告
3. 动态提示词切换 - 根据对话上下文切换提示词

核心组件：
- chat_model: 对话模型（通义千问）
- load_system_prompt: 系统提示词加载函数
- tools: 智能体可用的工具列表
- middleware: 中间件（监控、日志、提示词切换）
"""

import sys
import os

# 强制 huggingface_hub/transformers 只使用本地缓存，不发起任何网络请求
os.environ["HF_HUB_OFFLINE"] = "1"

# 添加项目根目录到 Python 路径，解决模块导入问题
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from langchain.agents import create_agent

from model.factory import chat_model
from utils.prompt_handler import load_system_prompt
from agent.tools.agent_tools import (
    rag_summarize, 
    get_weather, 
    get_user_location, 
    get_user_id,
    get_current_month, 
    fetch_external_data, 
    fill_context_for_report
)
from agent.tools.middleware import monitor_tool, log_before_model, report_prompt_switch
import time


class ReactAgent:
    """
    ReactAgent 智能体类
    
    使用 LangChain 的 create_agent 创建一个具备工具调用能力的智能体。
    支持动态提示词切换，根据用户意图在问答模式和报告生成模式之间切换。
    """
    
    def __init__(self):
        """
        初始化智能体
        
        参数说明：
        - model: 对话模型，用于生成响应
        - system_prompt: 系统提示词，定义智能体的行为和能力
        - tools: 智能体可以调用的工具列表
        - middleware: 中间件列表，用于监控、日志和动态提示词切换
        """
        self.agent = create_agent(
            model=chat_model,
            # 传入字符串形式的系统提示词，middleware 会动态切换
            system_prompt=load_system_prompt(),
            tools=[
                rag_summarize,           # 从向量数据库检索参考资料
                get_weather,             # 获取天气信息
                get_user_location,       # 获取用户位置
                get_user_id,             # 获取用户ID
                get_current_month,       # 获取当前月份
                fetch_external_data,     # 从外部数据源获取数据
                fill_context_for_report  # 为报告生成填充上下文
            ],
            middleware=[
                monitor_tool,           # 监控工具调用
                log_before_model,       # 模型调用前日志记录
                report_prompt_switch    # 动态切换提示词
            ],
        )

    def execute_stream(self, query: str, chat_history: list | None = None):
        """
        执行流式查询

        参数：
        - query: 用户输入的查询内容
        - chat_history: 可选的对话历史列表，元素为 {"role": str, "content": str}

        返回：
        - 生成器，逐块返回响应内容

        说明：
        - 使用 stream 模式进行流式响应
        - context 参数用于传递运行时上下文信息
        - context["report"] 用于标记是否为报告生成模式
        """
        messages = list(chat_history) if chat_history else []
        messages.append({"role": "user", "content": query})

        input_dict = {"messages": messages}

        # 第三个参数 context 就是上下文 runtime 中的信息，用于提示词切换的标记
        # 初始状态下 report 为 False，表示问答模式
        for chunk in self.agent.stream(
            input_dict,
            stream_mode="values",
            context={"report": False}
        ):
            # 获取最新的消息
            latest_message = chunk["messages"][-1]
            if latest_message.content:
                yield latest_message.content.strip() + "\n"


if __name__ == "__main__":
    """
    测试入口
    
    创建智能体实例并执行一个测试查询：
    "给我生成我的使用报告"
    """
    try:
        agent = ReactAgent()
        print("智能体初始化成功，正在处理查询...\n")
        
        # 测试查询：生成使用报告
        for chunk in agent.execute_stream("给我生成我的使用报告"):
            print(chunk, end="", flush=True)
            
    except Exception as e:
        print(f"智能体执行失败: {e}")
        import traceback
        traceback.print_exc()
