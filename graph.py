import getpass
import os

from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama
from langchain_neo4j import Neo4jGraph
from langchain_core.documents import Document
from groq import Groq
from langchain_groq import ChatGroq

from dotenv import load_dotenv
load_dotenv()

# GROQ_API_KEY, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD must be set in .env
#os.environ["OPENAI_API_KEY"] = getpass.getpass()


# # Initialize the Llama 3.3 model via Groq
# class ChatGroq:
#     def __init__(self, model_name, temperature=0):
#         self.model_name = model_name
#         self.temperature = temperature
#         self.api_key = os.getenv("GROQ_API_KEY")
#         self.api_url = "https://api.groq.com/openai/v1/chat/completions"

#     def generate(self, prompt):
#         headers = {
#             "Authorization": f"Bearer {self.api_key}",
#             "Content-Type": "application/json"
#         }
#         payload = {
#             "model": self.model_name,
#             "messages": [{"role": "user", "content": prompt}],
#             "temperature": self.temperature
#         }
#         response = requests.post(self.api_url, headers=headers, json=payload)
#         response.raise_for_status()
#         return response.json()["choices"][0]["message"]["content"]

# llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0)

# llm = ChatGroq(
#     model="llama-3.3-70b-versatile",
#     temperature=0,
#     max_tokens=None,
#     timeout=None,
#     max_retries=2,
#     # other params...
# )

graph = Neo4jGraph(refresh_schema=False)
llm = ChatOllama(model="qwen2.5:7b", temperature=0)
#llm = ChatOpenAI(temperature=0, model_name="gpt-4-turbo")
llm_transformer = LLMGraphTransformer(llm=llm)


text = """
Marie Curie, born in 1867, was a Polish and naturalised-French physicist and chemist who conducted pioneering research on radioactivity.
She was the first woman to win a Nobel Prize, the first person to win a Nobel Prize twice, and the only person to win a Nobel Prize in two scientific fields.
Her husband, Pierre Curie, was a co-winner of her first Nobel Prize, making them the first-ever married couple to win the Nobel Prize and launching the Curie family legacy of five Nobel Prizes.
She was, in 1906, the first woman to become a professor at the University of Paris.
"""
documents = [Document(page_content=text)]
graph_documents = llm_transformer.convert_to_graph_documents(documents)
print(f"Nodes:{graph_documents[0].nodes}")
print(f"Relationships:{graph_documents[0].relationships}")

#graph.add_graph_documents(graph_documents, baseEntityLabel=True, include_source = True)