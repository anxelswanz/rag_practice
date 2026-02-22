from knowledge_base import embeddings

md5_path = "./md5.txt"


# 向量数据库
persisted_path = "./persisted"
collection_name = "rag"
chunk_size=50
chunk_overlap=0
separators=["\n\n", "\n", ",", "!", " ", ""]
max_split_char_number = 50
similarity_threshold = 1  # 检索返回匹配文档的数量
api_key = 'AIzaSyCOG8zEUiXrc0EvRD1PT5oCM-JMMTdJs0k'
embeddings_model = "gemini-embedding-001"
