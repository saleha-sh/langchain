from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
load_dotenv(".env")


def main():
    novel = "Jannat k patay"
    author = "Nimrah Ahmed"

    summary_prompt = """
    Generate a short summary of the novel {novel} written by {author}.
    """
    summary_prompt_template = PromptTemplate(input_variables=[novel, author], template=summary_prompt)
    llm = ChatOpenAI(temperature=0, model='gpt-5')
    # llm = ChatOllama(temperature=0, model='gemma3:270m')
    chain = summary_prompt_template | llm
    response = chain.invoke(input={
      'novel': novel,
      'author': author,
    })
    print(response.content)
if __name__ == "__main__":
    main()
