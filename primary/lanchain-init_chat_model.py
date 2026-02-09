import os
from langchain.chat_models import init_chat_model

import config
# 需要安装langchain-openai`
# 初始化百炼大模型实例
model = init_chat_model(
    model=os.getenv("DASHSCOPE_MODEL_QWEN3_MAX"),  # 模型名称
    api_key=os.getenv("DASHSCOPE_API_KEY"),        # API密钥
    base_url=os.getenv("DASHSCOPE_BASE_URL"),       # API基础URL
    model_provider=os.getenv("DASHSCOPE_MODEL_PROVIDER")  # 模型提供者
)
# 其中：
# model_provider 是模型提供者
# openai: OpenAI协议兼容，国内大部分模型都是
# anthropic：
# gemini
# ollama: 本地部署ollama
# ... ...

# 向模型发送请求获取回复
result = model.invoke("你好?")
# 打印模型返回的结果
print(result)
