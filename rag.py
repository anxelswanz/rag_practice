from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import GoogleGenerativeAI
from qdrant_client.http import model

import config_data
from config_data import api_key
from knowledge_base import embeddings
from vector_store import VectorStoreService
from langchain_google_genai import GoogleGenerativeAIEmbeddings


def print_prompt(prompt):
    print("="*20)
    print(prompt.to_string())
    print("="*20)
    return prompt
class RagService(object):

    def __init__(self):
        self.vector_service = VectorStoreService(
            embeddings=GoogleGenerativeAIEmbeddings(
                model=config_data.embeddings_model,
                api_key=config_data.api_key
            )
        )
        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", "以我提供的参考资料为主,简介和专业的回答用户的问题。参考资料: {context}。"),
                ("user", "请回答用户提问 {input}")
            ]
        )
        self.chat_model = GoogleGenerativeAI(
            model="gemini-3-flash-preview",
            api_key=config_data.api_key
        )
        self.chain = self.__get_chain()

    def __get_chain(self):
        """执行最终的链"""
        retriever = self.vector_service.get_retriever()

        def format_document(docs: list[Document]):
            if not docs:
                return "无相关资料"
            formated_str = ""
            for doc in docs:
                formated_str += f"文档片段: {doc.page_content} \n文档元数据: {doc.metadata} \n\n"
            return formated_str

        chain = (
            {
                "input": RunnablePassthrough(),
                "context": retriever | format_document
            } | self.prompt_template | print_prompt | self.chat_model | StrOutputParser()
        )

        return chain

if __name__ == '__main__':
    res = RagService().chain.invoke("my height is 180, weight is 150, give me the size")
    print(res)