from typing import Optional

from langchain.chat_models import init_chat_model
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import DashScopeEmbeddings
import os
# 加载环境变量
from dotenv import load_dotenv
load_dotenv()

# 调用百炼大模型
def get_bailian_llm_client(model_name: Optional[str] = None):
    model = model_name or os.getenv("DASHSCOPE_MODEL_QWEN3_MAX")
    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("DASHSCOPE_BASE_URL")
    model_provider = os.getenv("DASHSCOPE_MODEL_PROVIDER")

    # 验证必要参数
    if not model:
        raise ValueError("模型名称未设置，请检查环境变量 DASHSCOPE_MODEL_QWEN3_MAX")
    if not api_key:
        raise ValueError("API密钥未设置，请检查环境变量 DASHSCOPE_API_KEY")
    if not base_url:
        raise ValueError("基础URL未设置，请检查环境变量 DASHSCOPE_BASE_URL")

    try:
        return init_chat_model(
            model=model,
            api_key=api_key,
            base_url=base_url,
            model_provider=model_provider
        )
    except Exception as e:
        raise ValueError(f"初始化百炼大模型实例失败，请检查参数设置，错误信息：{e}")


# 向量化模型
def get_embedding_model_client(model_name: Optional[str] = None):
    model = model_name or os.getenv("DASHSCOPE_MODEL_EMBEDDING")
    api_key = os.getenv("DASHSCOPE_API_KEY")
    model_provider = os.getenv("DASHSCOPE_MODEL_PROVIDER")

    print( model, api_key, model_provider)
    return DashScopeEmbeddings(
        model=model,
        dashscope_api_key=api_key,
    )

# client = get_embedding_model_client()
# print( client.embed_query("hello world"))