"""
中间件模块 - 智能体中间件实现

提供以下中间件功能：
1. monitor_tool - 监控工具调用，记录日志并设置上下文
2. log_before_model - 模型调用前记录日志
3. report_prompt_switch - 动态切换提示词（问答模式/报告生成模式）
"""

import sys
import os

# 添加项目根目录到 Python 路径，解决模块导入问题
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 尝试从不同位置导入中间件装饰器，兼容不同版本的 langchain
try:
    from langchain.agent.middleware import wrap_tool_call
    from langchain.agent.middleware import before_model
    from langchain.agent.middleware import dynamic_prompt
except ImportError:
    try:
        # 尝试其他可能的导入路径
        from langchain.agents.middleware import wrap_tool_call
        from langchain.agents.middleware import before_model
        from langchain.agents.middleware import dynamic_prompt
    except ImportError:
        # 如果无法导入装饰器，定义简单的装饰器替代
        def wrap_tool_call(func):
            def wrapper(request, handler):
                return func(request, handler)
            return wrapper
        
        def before_model(func):
            def wrapper(state, runtime):
                return func(state, runtime)
            return wrapper
        
        def dynamic_prompt(func):
            def wrapper(request):
                return func(request)
            return wrapper

from utils.logger_handler import logger
from utils.prompt_handler import load_system_prompt, load_report_prompt
from agent.tools.agent_tools import set_context


@wrap_tool_call
def monitor_tool(request, handler):
    """
    监控工具调用中间件
    
    功能：
    - 记录工具调用日志（工具名称、参数、结果）
    - 当调用 fill_context_for_report 工具时，设置 report 上下文标志
    - 处理工具调用异常并记录错误日志
    
    参数：
    - request: 工具调用请求对象
    - handler: 工具处理函数
    
    返回：
    - 工具执行结果
    """
    logger.info(f"工具调用：{request.tool_call['name']}")
    logger.info(f"调用参数：{request.tool_call['args']}")
    
    try:
        res = handler(request)
        logger.info(f"工具{request.tool_call['name']}调用成功")

        # 捕获工具调用结果，存入对话上下文
        tool_name = request.tool_call['name']
        if tool_name == "get_user_id":
            set_context("user_id", res)
            logger.info(f"已缓存 user_id={res}")
        elif tool_name == "get_user_location":
            set_context("user_location", res)
            logger.info(f"已缓存 user_location={res}")
        elif tool_name == "get_current_month":
            set_context("current_month", res)
            logger.info(f"已缓存 current_month={res}")
        elif tool_name == "fill_context_for_report":
            request.runtime.context["report"] = True

        return res
    except Exception as e:
        logger.error(f"工具{request.tool_call['name']}调用失败：{e}")
        raise e


@before_model
def log_before_model(state, runtime):
    """
    模型调用前日志记录中间件
    
    功能：
    - 在模型调用前记录日志
    - 记录消息数量和最后一条消息内容
    
    参数：
    - state: 智能体状态（包含消息历史等）
    - runtime: 运行时对象
    
    返回：
    - None（中间件不需要返回值）
    """
    logger.info(f"模型调用，带有{len(state['messages'])}条消息。")
    if state['messages']:
        last_message = state['messages'][-1]
        # 处理不同类型的消息对象
        if hasattr(last_message, 'content'):
            content = last_message.content.strip()
            msg_type = type(last_message).__name__
            logger.debug(f"{msg_type} | {content}")

    return None


@dynamic_prompt
def report_prompt_switch(request):
    """
    动态提示词切换中间件
    
    功能：
    - 根据上下文判断是否需要切换到报告生成模式
    - 如果 context["report"] 为 True，加载报告生成提示词
    - 否则加载系统默认提示词
    
    参数：
    - request: 请求对象，包含 runtime 上下文
    
    返回：
    - 提示词内容（字符串）
    """
    is_report = request.runtime.context.get("report", False)
    logger.info(f"提示词切换判断：report={is_report}")
    
    if is_report:
        logger.info("切换到报告生成提示词")
        return load_report_prompt()
   
    logger.info("使用系统默认提示词")
    return load_system_prompt()
