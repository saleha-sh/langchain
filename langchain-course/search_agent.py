from multiprocessing.managers import all_methods
from unittest import result

from dotenv import load_dotenv

load_dotenv()

from langchain import hub
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

llm = ChatOpenAI(temperature=0, model='gpt-4')
react_prompt = hub.pull('hwchase17/react')
tools = [TavilySearch()]
agent = create_react_agent(
  llm=llm,
  tools=tools,
  prompt=react_prompt,
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
chain = agent_executor
def main():
  result = chain.invoke(input={
    'input': 'search for 3 job postings for an AI engineer using langchain in London on LinkedIn and list their detials.'
  })
  print(result)

if __name__ == '__main__':
  main()
