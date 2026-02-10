# parent-child-index.py
# 步骤
# 父子索引是一种分层、多粒度的策略，
# 将文档分成两个层级，父文档存储较大的文本块，提供完整连贯的上下文信息，例如一个章节，一个段落；
# 子索引存储较小的文本块，聚焦具体的事实观点，例如一个句子、一个段落。
# 在向量数据库中存储子索引，当用户提问的时候，先检索子索引，
# 找到相关的文本块，再根据这些文本块去检索父索引，整合更多的上下文信息，返回更全面的回答。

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

# 2、父级切分（大块）
parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=5000,  # 父级块较大
    chunk_overlap=500,
    separators=["\n\n", "\n", " ", ""]
)
parent_chunks = parent_splitter.split_documents(docs)

# 3、子级切分（小块）
child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # 子级块较小
    chunk_overlap=100,
    separators=["\n\n", "\n", " ", ""]
)

# 存储父级内容和子级向量数据
parent_store = {}  # 存储父级原始文档内容（仅存储到内存中）
texts_for_vector_db = []  # 存储子级文本（向量化后存储到向量数据库）
metadatas_for_vector_db = []  # 存储元数据

for parent_idx, parent_chunk in enumerate(parent_chunks):
    # 切分子级块
    child_chunks = child_splitter.split_documents([parent_chunk])

    # 存储父级内容
    parent_store[parent_idx] = parent_chunk.page_content

    # 为每个子级块准备向量数据库数据
    for child_idx, child_chunk in enumerate(child_chunks):
        texts_for_vector_db.append(child_chunk.page_content)
        metadatas_for_vector_db.append({
            "source": child_chunk.metadata.get("source", "unknown"),
            "parent_id": parent_idx,
            "child_id": child_idx
        })

# 4、将子级文本向量化并存储到 Chroma 向量数据库
vector_store = Chroma(
    collection_name="traffic_plan_parent_child",
    embedding_function=embedding_client,
    persist_directory="../db/chroma_db_parent_child_index"
)
vector_store.add_texts(texts=texts_for_vector_db, metadatas=metadatas_for_vector_db)

# 5、用户提问流程
def query_with_parent_child(user_question: str, top_k: int = 5):
    print(f"用户提问的问题：{user_question}")

    # 对用户问题进行向量化并在 Chroma 中检索子级块
    search_results = vector_store.similarity_search_with_score(user_question, k=top_k)

    filtered = [
        r for r, score in search_results if score > 0.75
    ]

    # 获取对应的父级内容
    reference_parents = set()
    for result in filtered:
        parent_id = result.metadata["parent_id"]
        parent_content = parent_store[parent_id]
        reference_parents.add(parent_content)

    # 打印检索出的子级块和对应的父级内容
    for idx, result in enumerate(filtered):
        child_content = result.page_content
        parent_id = result.metadata["parent_id"]
        parent_content = parent_store[parent_id]

        print(f"\n--- 检索结果 {idx + 1} ---")
        print(f"检索出的子级块：{child_content}")
        print(f"对应的父级内容：{parent_content}\n")

    # 构造提示词并调用大模型
    prompt = f"""
    用户的问题：{user_question}
    参考文档：
    {''.join(reference_parents)}
    """
    final_answer = llm_client.invoke(prompt).content
    return final_answer

# 示例调用
if __name__ == "__main__":
    user_question = "交通规划的主要内容是什么？"
    answer = query_with_parent_child(user_question)
    print("---------------------大模型最终回答--------------------------------")
    print(answer)
