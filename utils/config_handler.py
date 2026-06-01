import os
import sys
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from path_tool import get_abs_path



def load_chroma_config(config_path: str=get_abs_path("config/chroma.yml"), encoding: str="utf-8"):
    """
    加载配置文件
    :param config_path: 配置文件路径
    :return: 配置文件内容
    """
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)
    
def load_prompts_config(config_path: str=get_abs_path("config/prompts.yml"), encoding: str="utf-8"):
    """
    加载配置文件
    :param config_path: 配置文件路径
    :return: 配置文件内容
    """
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

def load_agent_config(config_path: str=get_abs_path("config/agent.yml"), encoding: str="utf-8"):
    """
    加载配置文件
    :param config_path: 配置文件路径
    :return: 配置文件内容
    """
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

def load_model_config(config_path: str=get_abs_path("config/model.yml"), encoding: str="utf-8"):
    """
    加载模型配置文件
    :param config_path: 配置文件路径
    :return: 配置文件内容
    """
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

def load_rerank_config(config_path: str=get_abs_path("config/rerank.yml"), encoding: str="utf-8"):
    """
    加载 Reranker 配置文件
    :param config_path: 配置文件路径
    :return: 配置文件内容
    """
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

chroma_conf = load_chroma_config()
prompts_conf = load_prompts_config()
agent_conf = load_agent_config()
model_conf = load_model_config()
rerank_conf = load_rerank_config()

if __name__ == "__main__":
    print(prompts_conf["main_prompt_path"])
    print(model_conf["chat_model_name"])
    print(model_conf["embedding_model_name"])
    print(rerank_conf["rerank_model_name"])
    print(rerank_conf.get("rerank_model_name", "BAAI/bge-reranker-v2-m3"))
    print(rerank_conf["rerank_model_name"])
