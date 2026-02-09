from langchain_core.prompts import ChatPromptTemplate

from core.bailian_llm_client import get_bailian_llm_client

model = get_bailian_llm_client()

prompt = ChatPromptTemplate(
    [
        ("system", "你作为一名专业的老师，请根据以下问题回答问题："),
        ("human", "{question}")
    ]
)

chain = prompt | model
result = chain.invoke({"question": "几年级可以学习一元一次方程?"})
print(result)