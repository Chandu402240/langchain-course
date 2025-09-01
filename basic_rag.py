from dotenv import load_dotenv
import os
from langchain import hub
from langchain_text_splitters import CharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain.chains.combine_documents.stuff import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

load_dotenv()

def main():
    print("Retrieving ... ")
    embeddings = OpenAIEmbeddings()
    llm = ChatOpenAI()

    query = "Can you summarize AI in Data Engineering ?"
    
    vectorstore = PineconeVectorStore(
        index_name=os.getenv("PINECONE_INDEX"), embedding=embeddings
    )

    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)

    retrieval_chain = create_retrieval_chain(retriever=vectorstore.as_retriever(), combine_docs_chain=combine_docs_chain
                                             )

    response = retrieval_chain.invoke({"input": query})

    print(response)

if __name__ == "__main__":
    main()