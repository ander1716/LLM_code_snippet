from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate

from core.bailian_llm_client import get_bailian_llm_client

model = get_bailian_llm_client("deepseek-v3.2")


# ------------------------   v1 prompt 直接调用   -------------------------
# result = model.invoke("你是谁?")
# print(result)


# ------------------------  v2 先构建prompt    -------------------------
# prompt = PromptTemplate(
#     input_variables=["question"],
#     template="{question}",
# )
# message = prompt.format(question="你是哪个版本?")
# print(model.invoke(message))



# ------------------------   v3 从外部传参数   -------------------------
# template1 = """
# 你作为一名专业的老师的角度，根据以下问题回答问题：
# {question}
# """
# prompt = PromptTemplate.from_template(template1)
# result = model.invoke(prompt.format(question="哪个版本的高数最简单?"))
# print(result)


# ------------------------   v3 ChatPromptTemplate   -------------------------
# 使用ChatPromptTemplate的时候，参数会自动拼接成prompt,
# 参数有两种方式：
# 一种是直接传入，
# 另一种是传入一个列表，列表中每个元素是一个元组，元组中第一个元素是参数名称，第二个元素是参数值
prompt = ChatPromptTemplate(
    # 方式一
    # [
    #     ("system", "你是一名专业的老师."),
    #     ("human", "{question}"),
    # ]

    # 方式二
    [
        SystemMessage(content="你作为一名专业的老师，请根据以下问题回答问题："),
        # HumanMessage(content="{question}") # 这样传参无法读取 要使用HumanMessagePromptTemplate.from_template
        HumanMessagePromptTemplate.from_template("{question}")
    ]
)
result = model.invoke(prompt.format(question="几年级有生物课程"))
print(result)

