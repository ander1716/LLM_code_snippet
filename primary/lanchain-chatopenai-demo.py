import os
from langchain_openai import ChatOpenAI

import config
# 需要安装langchain-openai`
# 初始化百炼大模型实例
model = ChatOpenAI(
    model=os.getenv("DASHSCOPE_MODEL_QWEN3_MAX"),  # 模型名称
    api_key=os.getenv("DASHSCOPE_API_KEY"),        # API密钥
    base_url=os.getenv("DASHSCOPE_BASE_URL")       # API基础URL
)

# 向模型发送请求获取回复
result = model.invoke("What is the meaning of life?")
# 打印模型返回的结果
print(result)
