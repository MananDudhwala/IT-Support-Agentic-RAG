from document import raw_docs
from langchain_text_splitters import RecursiveCharacterTextSplitter


splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=True
)

chunks = splitter.split_documents(raw_docs)

print("Total chunks", len(chunks))
print("\n First chunk preview\n")
print(chunks[0].page_content[:20000])