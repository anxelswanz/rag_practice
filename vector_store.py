from narwhals import Object
from langchain_qdrant import QdrantVectorStore
import config_data as config
import os
class VectorStoreService(object):
    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.qdrant = QdrantVectorStore.from_existing_collection(
            embedding=embeddings,
            collection_name=config.collection_name,
            path=config.persisted_path
        )

    def get_retriever(self, k=1):
        return self.qdrant.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k})


if __name__ == '__main__':
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    retriever = VectorStoreService(GoogleGenerativeAIEmbeddings(
        api_key=config.api_key,
        model="gemini-embedding-001"
    )).get_retriever(k=2)
    res = retriever.invoke("my height is 180, weight: 180, what size do i wear")
    print(res)
    lock_file = os.path.join(config.persisted_path, ".lock")
    if os.path.exists(lock_file):
        os.remove(lock_file)