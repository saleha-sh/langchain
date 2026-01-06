import os
from operator import itemgetter

from dotenv import load_dotenv
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
load_dotenv()
print("Initializing Components...")
embeddings = OpenAIEmbeddings()
llm = ChatOpenAI(model="o4-mini-2025-04-16")
vector_store = PineconeVectorStore(index_name=os.environ.get('INDEX_NAME'), embedding=embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})
prompt_template = ChatPromptTemplate.from_template(
    """ Answer the question based on the following context:
    {context}
    Question: {question}
    Provide a detailed answer:
    """
)
def format_docs(docs):
    """Format retrieved documents into a single string"""
    return "\n\n".join(doc.page_content for doc in docs)

def retrieval_chain_without_lcel(query:str):
    docs = retriever.invoke(query)
    context = format_docs(docs)
    messages = prompt_template.format_messages(context=context, question=query)
    response = llm.invoke(messages)
    return response.content

def create_retrieval_chain_with_lcel():
    retrieval_chain = (
        RunnablePassthrough.assign(context=itemgetter("question") | retriever | format_docs)
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain
if __name__ == "__main__":
    print("Retrieving")
    query = "Imama Salar k saath kahan gayi thi?"
    print("\n"+ "=" * 70)
    print("Implementing 0: Raw Invocation (No RAG)")
    print("=" * 70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content)

    print("\n" + "=" * 70)
    print("Implementing 1: without lcel")
    print("=" * 70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(result_without_lcel)

    print("\n" + "=" * 70)
    print("Implementing 2: With LCEL")
    print("=" * 70)
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result = chain_with_lcel.invoke({"question":query})
    print("\nAnswer:")
    print(result)
    print("\n" + "=" * 70)