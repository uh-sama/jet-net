

import os
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph, GraphCypherQAChain
from langchain.prompts import PromptTemplate
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from weaviate import Client
import time
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from infomaniak import combined_query

load_dotenv()
#from sentence_transformers import SentenceTransformer, util 

def format_with_history(user_question: str, chat_history: list, max_history_length: int = 5) -> str:
    # Limit the history to the last `max_history_length` entries
    truncated_history = chat_history[-max_history_length:]

    
    if not truncated_history:
        return user_question

    # Build a simple readable context
    formatted_history = "\n".join(
        [f"User: {entry['role']}\nAssistant: {entry['content']}" for entry in truncated_history]
    )
    return f"Given the conversation history below, answer the user's question.\n\nConversation:\n{formatted_history}\n\nUser: {user_question}"

class InfomaniakLLMWrap(Runnable):
    def invoke(self, input, config=None):
        prompt_text = str(input)  # Ensures serialization-safe
        result, _ = combined_query(prompt_text)
        #result, _ = combined_query(input)
        #return {"content": result}
        return AIMessage(content=result)

def load_rag_retrievers(
    user_input,
    history,
    #llm,
    embedding_model,
    base_url: str = "https://ailab.cic-swiss.ch",
    weaviate_url: str = "http://localhost:8080",
    index_name: str = "DocumentIndex",
    neo4j_url: str = None,
    neo4j_user: str = None,
    neo4j_password: str = None,
    max_history_length: int = 5,

    
):
    neo4j_url = neo4j_url or os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user = neo4j_user or os.getenv("NEO4J_USERNAME", "neo4j")
    neo4j_password = neo4j_password or os.getenv("NEO4J_PASSWORD")

    formatted_history = format_with_history(user_input, history, max_history_length)
    # Vector retriever from Weaviate

    client = Client(
       url= "http://127.0.0.1:8080" 
    )
    # vectorstore = WeaviateVectorStore(
    #     embedding=embedding_model,
    #     client=client,  # your existing `weaviate.Client(...)`
    #     text_key="text",
    #     index_name=index_name
    # )


    # query_vector = embedding_model.embed_query(user_input)
    # print("Query Vector: ", query_vector[:5])  

    wrapped_input = f"Instruct: Retrieve relevant passages for the query.\nQuery: {user_input}"
    query_vector = embedding_model.embed_query(wrapped_input)
    print("Query Vector: ", query_vector[:5]) 

    response = client.query.get(
        class_name=index_name,
        properties=["text", "source", "chunk_index", "custom_id"]
    ).with_near_vector({"vector": query_vector}).with_limit(5).do()

    

    retrieved_docs = response["data"]["Get"].get(index_name, [])
    print("Retrieved Documents: ", retrieved_docs)
    metadatas = set([doc.get("source", "Unknown") for doc in retrieved_docs])
    print("Metadatas: ", metadatas)
    contexts = [
        f"Source: {doc.get('source', 'Unknown')}\n\n{doc.get('text', '')}"
        for doc in retrieved_docs
    ]
    #contexts = [doc.page_content for doc in retrieved_docs[:2]]  # only take top 2


    context_text = "\n\n".join(contexts)
    prompt = f"""You are an assistant. Use the following context to answer the question. If that query is not relevant to context, simply say this information is not related to my knowledge base. 
    Provide a **detailed and informative answer** based only on the context. Mention relevant points clearly. Avoid general or vague responses.
    If the answer involves people (e.g., names of individuals who passed, failed, were mentioned, etc.), **make sure to include their names as mentioned in the context**.

    Context:
    {context_text}

    Question:
    {user_input}

    History:
    {formatted_history}

    Answer:"""
    start = time.time()
    #vector_answer = llm.invoke(prompt).content
    vector_answer, _ = combined_query(prompt)
    print("LLM Call for Vector DB: ", time.time()- start)

    
    # Graph retriever from Neo4j
    graph = Neo4jGraph(
        url=neo4j_url,
        username=neo4j_user,
        password=neo4j_password
    )

    llm = InfomaniakLLMWrap()

    graph_chain = GraphCypherQAChain.from_llm(
    llm = InfomaniakLLMWrap(),
    graph=graph,
    verbose=True,
    return_intermediate_steps=True,
    allow_dangerous_requests=True
)

    system_message = SystemMessagePromptTemplate.from_template("""
    Generate Cypher queries safely:
    - DO NOT use multiple RETURN clauses.
    - Define all variables before using them.
    - Only use RETURN once, at the end.
    - Ensure variables in RETURN exist in MATCH or OPTIONAL MATCH above.
    """)

    human_message = HumanMessagePromptTemplate.from_template("{query}")

    chat_prompt = ChatPromptTemplate.from_messages([system_message, human_message])


    try:
        #graph_result = graph_chain.invoke({"query": user_input})
        graph_result = graph_chain.invoke({"query": str(user_input)})
        graph_answer = graph_result.get("result", "No graph answer returned.")
    except Exception as e:
        print(f"[Graph Error] {e}")
        graph_answer = "Graph query failed due to syntax error."
    return {
        "vector_answer":vector_answer,
        "graph_answer":graph_answer,
        "context": contexts,
        "metadatas": list(metadatas)
        
    }





