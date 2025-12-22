from dotenv import load_dotenv
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()

@tool
def multiply(a, b):
    """Mutiply a times b"""
    return a * b

if __name__ == "__main__":
    print("Hello Tool Calling")
    prompt = ChatPromptTemplate(
        [
            ("system", "You are a helpful assistant"),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}")
        ]
    )
    tools = [TavilySearchResults(), multiply]
    llm = ChatOpenAI(model="gpt-4.1-nano")
    agent = create_tool_calling_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools)
    result = agent_executor.invoke(
        {"input": "What is the product of 2 and 5"}
    )
    print(result)
