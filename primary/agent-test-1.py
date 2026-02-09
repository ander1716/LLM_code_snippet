from langchain.agents import create_agent
from langchain_core.tools import Tool

from core.bailian_llm_client import get_bailian_llm_client
from primary.tools_utils_demo import getWeather

model = get_bailian_llm_client()

prompt = """
你是一个生活助手，请根据以下问题回答问题：
{question}
"""

tools = [
    Tool(name="getWeather", func=getWeather, description="获取天气信息")
]

agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=prompt,
)

result = agent.invoke({"question": "获取天气信息?"})
print( result)