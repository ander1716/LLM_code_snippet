import os
from openai import OpenAI

from dotenv import load_dotenv
load_dotenv()  # 加载 .env

# 初始化DeepSeek API客户端
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),   # 从环境变量获取API密钥
    base_url=os.getenv("DEEPSEEK_API_URL")  # 从环境变量获取API基础URL
)

# 发送聊天请求到DeepSeek模型
response = client.chat.completions.create(
    model=os.getenv("DEEPSEEK_MODEL"),  # 从环境变量获取模型名称
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},  # 系统提示消息
        {"role": "user", "content": "一句话介绍DeepSeek?"}  # 用户询问消息
    ]
)

# 打印模型返回的回复内容 根据输入的上下文，来让模型补全对话内容。
print(response)
# ChatCompletion(
#     id='5e005297-b07a-4988-8298-0bca3590ad21',
#     choices=[Choice(finish_reason='stop', index=0, logprobs=None,
#         message=ChatCompletionMessage(
#         content="I am DeepSeek! 😊 I'm an AI assistant created by DeepSeek Company. Here's what you should know about me:\n\n**What I am:**\n- A pure text-based AI model (DeepSeek-Latest version)\n- Completely **free** to use with no charges\n- Capable of processing uploaded files (images, txt, pdf, ppt, word, excel) and reading text content from them\n- Equipped with a 128K context window for handling long conversations\n- Knowledgeable up to July 2024\n\n**What I can do:**\n- Answer questions and engage in detailed conversations\n- Help with writing, analysis, coding, research, and creative tasks\n- Process and analyze content from uploaded files\n- Assist with learning and problem-solving across various domains\n\n**What I don't have:**\n- Voice capabilities\n- Multimodal visual recognition (though I can read text from images)\n- Internet search functionality by default (though you can enable web search manually in the Web/App interface)\n\nYou can access me through the official DeepSeek website or download the app from app stores. I'm here to help you with whatever questions or tasks you have! Is there something specific you'd like to know or need assistance with? 🤗", refusal=None, role='assistant', annotations=None, audio=None, function_call=None, tool_calls=None))],
#         created=1768799720,
#         model='deepseek-chat',
#         object='chat.completion',
#         service_tier=None,
#         system_fingerprint='fp_eaab8d114b_prod0820_fp8_kvcache',
#         usage=CompletionUsage(
#             completion_tokens=262,
#             prompt_tokens=16,
#             total_tokens=278,
#             completion_tokens_details=None,
#             prompt_tokens_details=PromptTokensDetails(audio_tokens=None, cached_tokens=0),
#             prompt_cache_hit_tokens=0,
#             prompt_cache_miss_tokens=16)
#         )
print(response.choices[0].message.content)
