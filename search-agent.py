from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
from langchain import hub
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent

load_dotenv()

tools = [TavilySearch()]
llm = ChatOpenAI(model="gpt-3.5-turbo")
react_prompt = hub.pull("hwchase17/react")

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=react_prompt
    )

agent_executer = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True
    )

chain = agent_executer

def main():
    result = chain.invoke(
        input = {
            "input": "What is LangChain?"
            }
    )

    print(result)

if __name__ == "__main__":
    main()
