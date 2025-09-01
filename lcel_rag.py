from dotenv import load_dotenv
import os
from langchain import hub
from langchain_text_splitters import CharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain.chains.combine_documents.stuff import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

def main():
    print("Retrieving ... ")
    embeddings = OpenAIEmbeddings()
    llm = ChatOpenAI()

    query = "Can you summarize AI in Data Engineering ?"
    
    vectorstore = PineconeVectorStore(
        index_name=os.getenv("PINECONE_INDEX"), embedding=embeddings
    )

    prompt_text = """Use the following pieces of context to answer the question at the end.
    If you dont know the answer, just say that you dont know the answer, don't try to make up an answer.
    provide the response in maximum of three statements only. Always say "thanks for asking !" at the end of the answe.

    {context}

    Question:{question}

    Helpful Answer:
    """

    custom_prompt_template = PromptTemplate.from_template(prompt_text)

    rag_chain = (
        {"context": vectorstore.as_retriever() | format_docs , "question": RunnablePassthrough()}
            | custom_prompt_template
            | llm
    )

    response = rag_chain.invoke(query)

    print(response)

if __name__ == "__main__":
    main()