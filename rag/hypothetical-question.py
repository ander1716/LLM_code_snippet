# hypothetical-question.py
# 假设性问题索引
# 基本思路：
# - 让大模型对每一个文档块生成N个假设性问题，以向量的方式存储假设性问题
# - 当用户提问时，检索限量数据库（假设性问题数据）
# - 根据问题获得原文档块，整合原文档块
# - 将整合后的文档块作为上下文送给大模型回答问题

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
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
    separators=["\n\n", "\n", " ", ""]
)
document_chunks = splitter.split_documents(docs)

# 3、为每个文档块生成假设性问题并存储
question_store = {}  # 存储原始文档内容
texts_for_vector_db = []  # 存储假设性问题文本
metadatas_for_vector_db = []  # 存储元数据

for idx, chunk in enumerate(document_chunks):
    # 调用大模型生成假设性问题
    prompt = f"""
    你是一个文档分析助手，请为以下文档片段生成5个假设性问题，要求：
    1、问题需覆盖文档的核心内容；
    2、问题应具有多样性；
    3、不要编造原文没有的信息。
    文本内容：
    {chunk.page_content}
    """
    questions_response = llm_client.invoke(prompt).content.strip()
    questions = [q.strip() for q in questions_response.split("\n") if q.strip()]

    # 存储原始文档内容
    question_store[idx] = chunk.page_content

    # 准备向量数据库的数据
    for question in questions:
        texts_for_vector_db.append(question)
        metadatas_for_vector_db.append({
            "source": chunk.metadata.get("source", "unknown"),
            "chunk_id": idx
        })

# 4、将假设性问题向量化并存储到 Chroma 向量数据库
vector_store = Chroma(
    collection_name="hypothetical_questions",
    embedding_function=embedding_client,
    persist_directory="../db/chroma_db_hypothetical_questions"
)
vector_store.add_texts(texts=texts_for_vector_db, metadatas=metadatas_for_vector_db)

# 5、用户提问流程
def query_with_hypothetical_questions(user_question: str, top_k: int = 5):
    print(f"用户提问的问题：{user_question}")

    # 对用户问题进行向量化并在 Chroma 中检索
    search_results = vector_store.similarity_search_with_score(user_question, k=top_k)

    # 打印每个检索结果的 score
    for idx, (result, score) in enumerate(search_results):
        print(f"检索结果 {idx + 1} 的 score: {score}")

    filtered = [
        r for r, score in search_results if score > 0.5
    ]
    print(f"检索到的结果数量：{len(search_results)}")
    print(f"过滤后的结果数量：{len(filtered)}")

    # 获取对应的原始文档块
    reference_documents = set()
    for result in filtered:
        chunk_id = result.metadata["chunk_id"]
        original_text = question_store[chunk_id]
        reference_documents.add(original_text)

    # 打印检索出的假设性问题和对应的原始文档块
    for idx, result in enumerate(filtered):
        retrieved_question = result.page_content
        chunk_id = result.metadata["chunk_id"]
        original_text = question_store[chunk_id]

        print(f"\n--- 检索结果 {idx + 1} ---")
        print(f"检索出的假设性问题：{retrieved_question}")
        print(f"对应的原始文档块：{original_text}\n")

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
    user_question = "城市交通说的是哪些？"
    answer = query_with_hypothetical_questions(user_question)
    print("---------------------大模型最终回答--------------------------------")
    print(answer)
