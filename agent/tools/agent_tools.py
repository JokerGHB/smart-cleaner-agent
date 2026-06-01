import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from langchain_core.tools import tool
from rag.rag_service import RAGSummarizeService
from utils.config_handler import agent_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger
import random


rag = RAGSummarizeService()
user_ids = ["1001","1002","1003","1004","1005","1006","1007","1008","1009","1010"]
month_arr = ["2025-01","2025-02","2025-03","2025-04","2025-05","2025-06","2025-07","2025-08","2025-09","2025-10","2025-11","2025-12"]
external_data = {}

# 对话上下文缓存 — 由中间件在工具调用时自动填充
_conversation_context: dict[str, str] = {}


def set_context(key: str, value: str) -> None:
    """供中间件写入上下文（如 user_id、current_month、user_location）"""
    _conversation_context[key] = value


@tool(description="从向量数据库中检索参考资料")
def rag_summarize(query: str) -> str:
    return rag.rag_summarize(query)


@tool(description="获取天气")
def get_weather(city: str) -> str:
    """
    获取天气
    """
    return f"{city}的天气是晴朗的天气"

@tool(description="获取用户位置")
def get_user_location() -> str:
    return random.choice(["北京","上海","广州","深圳"])

@tool(description="获取用户ID")
def get_user_id() -> str:
    return random.choice(user_ids)


@tool(description="获取当前月份")
def get_current_month() -> str:
    return random.choice(month_arr)

def generate_external_data():
    if not external_data:
        external_data_path = get_abs_path(agent_conf["external_data_path"])

        if not os.path.exists(external_data_path):
            raise FileNotFoundError(f"外部数据文件不存在：{external_data_path}")

        with open(external_data_path, "r", encoding="utf-8") as f:
            for line in f.readlines()[1:]:
                arr: list[str] = line.strip().split(",")
                
                user_id: str = arr[0].replace('"',"")
                feature: str = arr[1].replace('"',"")
                efficieny: str = arr[2].replace('"',"")
                consumbles: str = arr[3].replace('"',"")
                time: str = arr[4].replace('"',"")

                if user_id not in external_data:
                    external_data[user_id] = {}

                external_data[user_id][time]={
                    "特征": feature,
                    "效率": efficieny,
                    "耗材": consumbles,
                }


@tool(description="从外部数据源获取数据，自动使用之前获取的用户ID和月份")
def fetch_external_data() -> str:
    """
    从外部数据源获取数据

    参数：无

    返回：
    - 用户在当前月份的使用数据，如果找不到则返回空字符串
    """
    generate_external_data()

    # 从对话上下文读取，而非随机取值
    user_id = _conversation_context.get("user_id")
    month = _conversation_context.get("current_month")

    if not user_id or not month:
        logger.warning(f"缺少上下文信息：user_id={user_id}, month={month}")
        return "无法获取数据，缺少用户身份或时间信息，请先调用 get_user_id 和 get_current_month"

    try:
        data = external_data[user_id][month]
        return f"用户{user_id}在{month}的使用数据：{data}"
    except KeyError:
        logger.warning(f"未能检索到用户{user_id}在月份{month}的数据")
        return ""

@tool(description="无入参，无返回值，调用后触发中间件自动为报告生成的场景动态注入上下文信息，为后续提示词切换提供上下文信息")
def fill_context_for_report():
    return "fill_context_for_report已调用"

if __name__ == "__main__":
    print(fetch_external_data("1001","2025-01"))



