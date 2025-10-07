from multiprocessing.managers import all_methods
from unittest import result

from dotenv import load_dotenv

load_dotenv()

from langchain import hub
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from prompt import REACT_PROMPT
from schemas import AgentResponse

tools = [TavilySearch()]
llm = ChatOpenAI(temperature=0, model='gpt-4')
react_prompt = hub.pull('hwchase17/react')
output_parser = PydanticOutputParser(pydantic_object=AgentResponse)

react_prompt_with_format_instructions = PromptTemplate(
  template=REACT_PROMPT,
  input_variables=['input', 'agent_scratchpad', 'tool_names']
).partial(format_instructions=output_parser.get_format_instructions())

agent = create_react_agent(
  llm=llm,
  tools=tools,
  prompt=react_prompt_with_format_instructions,
)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
extract_output = RunnableLambda(lambda x: x['output'])
parse_output = RunnableLambda(lambda x: output_parser.parse(x))
chain = agent_executor | extract_output | parse_output
def main():
  result = chain.invoke(input={
    'input': 'search for 3 job postings for an AI engineer using langchain in London on LinkedIn and list their detials.'
  })
  print(result)

if __name__ == '__main__':
  main()
