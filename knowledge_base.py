import os
import config_data as config
import hashlib
from datetime import datetime  # 注意这里是 from ... import ...
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from narwhals import Object
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_text_splitters import RecursiveCharacterTextSplitter

API_KEY = 'AIzaSyCOG8zEUiXrc0EvRD1PT5oCM-JMMTdJs0k'
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    api_key=API_KEY,
)


def check_md5(md5_str):
    """检查传入的md5字符串是否被处理过了"""
    if not os.path.exists(config.md5_path):
        # 如果没有
        open(config.md5_path, 'w', encoding="utf-8").close()
        return False
    else:
        for line in open(config.md5_path, 'r', encoding="utf-8").readlines():
            line = line.strip()
            if line == md5_str:
                return True
    pass


def save_md5(md5_str: str):
    """将传入的md5字符串，记录到文件内保存"""
    with open(config.md5_path, 'w', encoding="utf-8") as f:
        f.write(md5_str + "\n")


def get_string_md5(input_str: str, encoding="utf-8"):
    """将传入的字符串转换为md5字符串"""
    # 将字符串转换成bytes字节数组
    str_bytes = input_str.encode(encoding=encoding)

    # 创建md5对象
    md5_obj = hashlib.md5()
    md5_obj.update(str_bytes)
    md5_hex = md5_obj.hexdigest()
    return md5_hex

class KnowledgeBaseService(object):

    def __init__(self):
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,      # 分割后文本最大长度
            chunk_overlap=config.chunk_overlap,# 连续文本段之间的字符重叠数量
            separators=config.separators,      # 使用python自带的len函数做长度
            length_function=len
        )

    # 传入字符串实现向量化
    def upload_by_str(self, data: str, filename):
        # 先得到传入字符的md5值
        md5_hex = get_string_md5(data, "utf-8")
        if check_md5(md5_hex):
            return "[Skip] The file is already uploaded."
        if len(data) > config.max_split_char_number:
            knowledge_chunks: list[str] = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]


        metadata = {
            "source": filename,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator": "ansel"
        }

        # 这个方法内部会自动判断：集合不存在就创建，存在就 add_texts。
        self.qdrant = QdrantVectorStore.from_texts(
            texts=knowledge_chunks,
            embedding=embeddings,
            collection_name=config.collection_name,
            path=config.persisted_path,  # 直接传路径，不需要自己实例化 client
            metadatas=[metadata for _ in knowledge_chunks]
        )
        save_md5(md5_hex)
        return "[成功]内容已经成功载入向量库"

if __name__ == '__main__':
    try:
        service = KnowledgeBaseService()
        r = service.upload_by_str("周杰s伦1", "testfile")
        print(r)
        # 显式触发清理
        if hasattr(service, 'qdrant'):
            service.qdrant.client.close()
    except Exception as e:
        import traceback
        print("--- 发现真实报错 ---")
        traceback.print_exc() # 这会告诉你到底是 Embedding 连不上，还是路径没权限

