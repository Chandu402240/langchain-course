from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

load_dotenv()

def main():
    
    #print("Hello from langchain-course!")
    
    input_context = """Data & Analytics (D&A) is the process of collecting, organizing, analyzing, 
    and presenting data to uncover insights, patterns, and trends that inform better decision-making 
    and drive business outcomes, such as improved customer experiences, increased efficiency, 
    and enhanced profitability. It involves four main types of analysis—descriptive, diagnostic, predictive, 
    and prescriptive—and uses techniques like data mining, statistical analysis, machine learning, and data visualization 
    to transform raw data into actionable intelligence for various organizational functions."""

    prompt_template = """
    Given the following context: {input_context}, what are the key insights and recommendations?"""

    prompt = PromptTemplate(
        input_variables=["input_context"],
        template=prompt_template
    )

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    #llm = ChatOllama(model="gemma3:270m", temperature=0)

    chain = prompt | llm

    response = chain.invoke(input_context)

    print(response)


if __name__ == "__main__":
    main()
