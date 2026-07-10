from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
#from config import HF_TOKEN

loader = TextLoader("LLM project docs.txt")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=150
)

docs = text_splitter.split_documents(documents)

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2"
                                  )
vector_store =  Chroma.from_documents(
    docs,
    embedding,
    persist_directory="chroma_db"
)

def retrieve_context(query: str):
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5}
    )
    retrieved_docs = retriever.invoke(query)
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
    return context_text