from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Load the document
loader = TextLoader("LLM project docs.txt")
documents = loader.load()

# 2. Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=150
)
docs = text_splitter.split_documents(documents)

# 3. Initialize LangChain's HuggingFace Embeddings wrapper
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# ^ Replace "all-MiniLM-L6-v2" with your specific model ID

# 4. Create vector store (handles encoding automatically)
vector_store = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,  # Note: parameter is 'embedding' or 'embedding_function'
    persist_directory="chroma_db"
)

# 5. Retrieval function
def retrieve_context(query: str):
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5}
    )
    retrieved_docs = retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in retrieved_docs])