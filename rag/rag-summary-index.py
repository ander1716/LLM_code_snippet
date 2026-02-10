# rag-summary-index.py
# 步骤：
# 1、文档加载
# 2、文档切分成文档块
# 3、文档摘要生成
# 4、摘要向量数据库保存、同时保存原文
# 5、用户提问的时候检索的是摘要
# 6、检索出摘要获得原文档
# 7、将文档和用户问题整合成提示词给大模型提问

from core.bailian_llm_client import get_embedding_model_client, get_bailian_llm_client
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import Docx2txtLoader
from langchain_chroma import Chroma
from pathlib import Path

# 初始化客户端
embedding_client = get_embedding_model_client()
llm_client = get_bailian_llm_client()

# 1、文档加载
root_path = Path(__file__).parent.parent
files_path = root_path / "files/交通规划引导城市规划.docx"
loader = Docx2txtLoader(file_path=files_path)
docs = loader.load()

# 2、文档切分成文档块
summary_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2500,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)
document_chunks = summary_splitter.split_documents(docs)

# 3、为每个文档块生成摘要并存储
summary_store = {}  # 存储原始文档内容（仅存储到内存中——生产中需要持久话存储）
texts_for_vector_db = []  # 存储摘要文本（向量化后存储到向量数据库）
metadatas_for_vector_db = []  # 存储元数据

for idx, chunk in enumerate(document_chunks):
    # 调用大模型生成摘要
    prompt = f"""
    你是一个文档分析助手,请为以下文档生成'检索用的摘要'，要求：
    1、概括主要内容和关键点，
    2、保留领域关键词，
    3、不要重复细节，
    4、不要编造原文没有的信息
    文本内容：
    {chunk.page_content}
    """
    summary = llm_client.invoke(prompt).content.strip()

    # 存储原始文档内容
    summary_store[idx] = chunk.page_content

    # 准备向量数据库的数据
    texts_for_vector_db.append(summary)
    metadatas_for_vector_db.append({
        "source": chunk.metadata.get("source", "unknown"),
        "chunk_id": idx
    })

# 4、将摘要向量化并存储到 Chroma 向量数据库
vector_store = Chroma(
    collection_name="traffic_plan_summary",
    embedding_function=embedding_client,
    persist_directory="../db/chroma_db_summary_index"
)
vector_store.add_texts(texts=texts_for_vector_db, metadatas=metadatas_for_vector_db)

# 5、用户提问流程
def query_with_summary(user_question: str, top_k: int = 5):
    print(f"用户提问的问题：{user_question}")

    # 对用户问题进行向量化并在 Chroma 中检索
    search_results = vector_store.similarity_search_with_score(user_question, k=top_k)

    filtered = [
        r for r, score in search_results if score > 0.75
    ]
    # 打印检索出的摘要和对应的原始文档内容
    reference_documents = []
    for idx, result in enumerate(filtered):
        chunk_id = result.metadata["chunk_id"]
        original_text = summary_store[chunk_id]
        retrieved_summary = result.page_content

        print(f"\n--- 检索结果 {idx + 1} ---")
        print(f"检索出的摘要：{retrieved_summary}")
        print(f"对应的原始文档内容：{original_text}\n")

        reference_documents.append(original_text)

    # 构造提示词并调用大模型
    prompt = f"""
    用户的问题：{user_question}
    参考文档：
    {''.join(reference_documents)}
    """
    final_answer = llm_client.invoke(prompt).content
    return final_answer

# 示例调用
if __name__ == "__main__":
    user_question = "交通规划的主要内容是什么？"
    answer = query_with_summary(user_question)
    print("---------------------大模型最终回答--------------------------------")
    print(answer)
