from chunking import chunks
from langchain_openai import OpenAIEmbeddings
from langchain_openai import OpenAI
from langchain_qdrant import QdrantVectorStore


from dotenv import load_dotenv

load_dotenv()

client = OpenAI()

embedding_model = OpenAIEmbeddings(
    model='text-embedding-3-large',
)



vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    url='http://localhost:6333',
    collection_name='Agentic RAG',
)

print("Vector Databse is ready")