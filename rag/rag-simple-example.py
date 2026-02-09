# 基础rag案例
# rag的基本流程是将文档向量化存储，然后根据用户问题进行向量检索，获取最匹配的知识，将用户问题和知识组合成提示词给大模型提问。
# 索引构建+检索

# embedding
# 1、文档加载
# 2、文档切分成文档块
# 3、文档向量化
# 4、向量数据库保存向量

# retriever
# 1、用户提问
# 2、用户问题向量化（需要跟此前的文档块使用同一向量化模型）
# 3、向量数据库检索向量、获取最匹配的知识
# 4、将用户问题和知识组合成提示词给大模型提问

from core.bailian_llm_client import get_embedding_model_client, get_bailian_llm_client
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import Docx2txtLoader
from langchain_chroma import Chroma
from pathlib import Path

# 1、文档加载
root_path = Path(__file__).parent.parent
files_path = root_path / "files/交通规划引导城市规划.docx"
loader = Docx2txtLoader(file_path=files_path)
docs = loader.load()
# print(docs)


# 2、文档切分成文档块
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=40,
    separators=["\n\n", "\n", " ", ""]
)
document_chunks = splitter.split_documents(docs)
print(len(document_chunks))
# for x, i in enumerate(document_chunks):
#     print(f"{x}::{i.page_content} \n\n")


# 3、文档向量化
embedding_client = get_embedding_model_client() # 向量化模型
# 向量数据库
vector_store = Chroma(
    collection_name="traffic_plan",
    embedding_function=embedding_client,
    persist_directory="../db/chroma_db_rag_simple_example"
)
# 文档和向量化后的内容存储到向量数据库
texts = [i.page_content for i in document_chunks]
metadatas = [
    {
        "source": i.metadata.get("source", "unknown"),
        "chunk_id":  idx
    }
    for idx, i in enumerate(document_chunks)
]
vector_store.add_texts(
    texts=texts,
    metadatas=metadatas
)


# 4、将用户问题和知识组合成提示词给大模型提问
user_question = "交通规划内容有哪些项？"
# 根据用户问题检索文档，检索数量为5
search_result = vector_store.similarity_search(
    user_question,
    k=5
)
# 将文档整合成prompt给大模型
llm_client = get_bailian_llm_client()
reference_document = [i.page_content for i in search_result]
prompt = f"""
用户的问题：{user_question}
参考文档：{reference_document}
"""
result = llm_client.invoke(prompt)
print("---------------------大模型最终回答--------------------------------")
print(result.content)
