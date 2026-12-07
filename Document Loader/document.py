from langchain_community.document_loaders import PyPDFLoader

SOURCE_URL='https://www.anuragkapur.com/assets/blog/programming/node/PDF-Guide-Node-Andrew-Mead-v3.pdf'

loader = PyPDFLoader(
    file_path= SOURCE_URL,
    headers={
            "User-Agent":"Mozilla/5.0 Agentic Rag demo"
        }
)

raw_docs = loader.load()

print('length of docs',len(raw_docs))
print("source", raw_docs[0].metadata["source"])
print(raw_docs[0].page_content[:200])