from dotenv import load_dotenv
import os
from langchain_text_splitters import CharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader

load_dotenv()

if __name__ == "__main__":
    # Initialize components
    print("Ingestion..")

    loader = TextLoader("medium-ai-2024.txt",encoding='utf-8')
    documents = loader.load()
    print(f"Loaded {len(documents)} documents.")

    print("Splitting documents.." )
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    split_documents = text_splitter.split_documents(documents)
    print(f"Split into {len(split_documents)} chunks.")

    print("Creating embeddings and storing in Pinecone..")
    embeddings = OpenAIEmbeddings()

    print("Creating vector store..")
    PineconeVectorStore.from_documents(split_documents,embeddings, index_name=os.getenv("PINECONE_INDEX"))

    print("Ingestion complete.")