import asyncio
import os
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core import Settings

from dotenv import load_dotenv

load_dotenv()
Settings.llm = OpenAI(model='gpt-4o-mini')

documents = SimpleDirectoryReader('data').load_data()
index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine()

# Define a sample calculator tool

def multiply(a: float, b: float) -> float:
    """Useful for multiplying two numbers"""
    return a * b

async def search_documents(query: str) -> str:
    """Useful for answering natural language questions about an personal essay writte n by Paul Graham"""
    response = await query_engine.aquery(query)
    return str(response)

# Create an agent workflow with our calculator tool
agent = FunctionAgent(
    tools=[multiply, search_documents],
    llm=OpenAI(model='gpt-4o-mini'),
    system_prompt='you are a helpful assistant that can perform calculations and search through documents to answer questions'
)

# Now we can ask questions about the documents or do calculations
async def main():
    # Run the agent
    response = await agent.run(
        "What did the author do in college? Also, what's 7 * 8?"
        )
    print(response)

# Save the index
index.storage_context.persist('storage')

# later load the index
# storage_context = StorageContext.from_defaults(persist_dir = 'storage')
# index = load_index_from_storage(storage_context)
# query_engine = index.as_query_engine()

# Run the agent
if __name__ == '__main__':
    asyncio.run(main())
