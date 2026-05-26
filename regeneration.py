import os
import re
import requests
from docling.document_converter import DocumentConverter
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Weaviate
from langchain_community.chat_models import ChatOllama
from langchain.chains import RetrievalQA
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Regeneration config
THRESHOLD = 85
MAX_RETRIES = 2

# 1. Document Conversion and Ingestion
converter = DocumentConverter()
file_path = "Data\\Artificial Intelligence.pdf"
print("Initiating...")
result = converter.convert(file_path)
doc_text = result.document.export_to_markdown()
print(doc_text)

# Split text into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.create_documents([doc_text])
print(f"Total Chunks Ingested: {len(docs)}")

# Use Ollama E5 embeddings
embedding_model = OllamaEmbeddings(model="jeffh/intfloat-multilingual-e5-large-instruct:f16")

# Format texts for E5
texts = [f"passage: {doc.page_content}" for doc in docs]
metadatas = [doc.metadata for doc in docs]

weaviate_url = "http://localhost:8080"
index_name = "DocumentIndex"
delete_url = f"{weaviate_url}/v1/schema/{index_name}"

# Clean existing schema
response = requests.delete(delete_url)
if response.status_code == 200:
    print(f"Cleared existing schema: {index_name}")
else:
    print(f"Failed to clear schema: {response.status_code} - {response.text}")

# Store in Weaviate
vectorstore = Weaviate.from_texts(
    texts=texts,
    embedding=embedding_model,
    metadatas=metadatas,
    weaviate_url=weaviate_url,
    index_name=index_name
)

print("Ingestion Done")
total = vectorstore._client.query.aggregate(index_name).with_meta_count().do()
print(f"Total Objects in Weaviate: {total['data']['Aggregate'][index_name][0]['meta']['count']}")

# 2. QA Chain Setup
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
llm = ChatOllama(model="llama3.1:8b", temperature=0)
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)

# 3. Ground Truth LLM
llm_ground_truth = ChatOllama(model="llama3.2", temperature=0)

def generate_ground_truth(query):
    prompt = f"Provide a factual and concise answer to the following question:\n\n{query}"
    return llm_ground_truth.invoke(prompt).content

def embed_text(text):
    return embedding_model.embed_query(text)

def compute_response_relevancy(query, generated_answer):
    prompt = f"""
You are an evaluator.

A user asked the following question:
\"\"\"{query}\"\"\"

The system responded with:
\"\"\"{generated_answer}\"\"\"

Evaluate how directly relevant the answer is to the user's question — ONLY consider whether the answer addresses the topic or intent of the question. Do NOT consider whether the answer is factually complete, grounded, or correct. Only judge topical and directional relevance.

Score from 0 to 100:
- 100 means the answer is clearly and directly about the question.
- 50 means it's somewhat related but drifts off-topic.
- 0 means it's completely irrelevant to the question.

Respond only with:
- Response Relevancy Score: <score>
"""
    response = llm_ground_truth.invoke(prompt).content
    match = re.search(r'Response Relevancy Score:\s*(\d+(\.\d+)?)', response)
    if match:
        return float(match.group(1))
    else:
        print(" Could not extract relevancy score. Raw response:\n", response)
        return None

def compute_context_recall(query, ground_truth, context_chunks):
    context_text = "\n".join(context_chunks)
    prompt = f"""
You are an evaluator. A user asked a question and the system retrieved some context.

Here is the original question:
\"\"\"{query}\"\"\"

Here is the retrieved context:
\"\"\"{context_text}\"\"\"

Here is the ideal answer (ground truth):
\"\"\"{ground_truth}\"\"\"

On a scale from 0 to 100, how much of the required information for answering the question correctly was present in the context?

Respond only with:
- Context Recall Score: <score>
"""
    response = llm_ground_truth.invoke(prompt).content
    match = re.search(r'Context Recall Score:\s*(\d+(\.\d+)?)', response)
    if match:
        return float(match.group(1))
    else:
        print(" Could not extract recall score. Raw response:\n", response)
        return None

def compute_context_precision(answer, context_chunks):
    context_text = "\n".join(context_chunks)
    prompt = f"""
You are an evaluator.

Here is the generated answer:
\"\"\"{answer}\"\"\"

Here is the context that was retrieved:
\"\"\"{context_text}\"\"\"

Rate how much of the generated answer is based strictly on the retrieved context, on a scale from 0 to 100.

If the answer does not use the context or adds unrelated information, the score should be low.
If it closely follows and only uses the context, the score should be high.

Respond only with:
- Context Precision Score: <score>
"""
    response = llm_ground_truth.invoke(prompt).content
    match = re.search(r'Context Precision Score:\s*(\d+(\.\d+)?)', response)
    if match:
        return float(match.group(1))
    else:
        print(" Could not extract precision score. Raw response:\n", response)
        return None

# Faithfulness Check
def check_faithfulness(answer, context_chunks):
    context_text = "\n".join(context_chunks)
    prompt = f"""
You are a fact checker.

Given the retrieved context:
\"\"\"{context_text}\"\"\"

And the generated answer:
\"\"\"{answer}\"\"\"

Rate the **faithfulness** of the answer to the context on a scale from 0 to 100.

Scoring criteria:
- 100: The answer is entirely based on the context OR it refuses to answer because the context lacks necessary information.
- 70–90: The answer is mostly accurate but misses some important points from the context.
- 30–60: The answer mixes grounded info with unrelated or hallucinated claims.
- 0–20: The answer includes false or hallucinated information with no grounding in the context.

Respond only with:
- Faithfulness Score: <score>
"""
    response = llm_ground_truth.invoke(prompt).content
    match = re.search(r'Faithfulness Score:\s*(\d+(\.\d+)?)', response)
    if match:
        return float(match.group(1))
    else:
        print(" Could not extract faithfulness score. Raw response:\n", response)
        return None

# 4. Evaluation Loop with Regeneration
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Bye!")
        break

    retry = 0
    while retry < MAX_RETRIES:
        formatted_query = f"query: {user_input}"
        result = qa_chain.invoke({"query": formatted_query})
        answer = result["result"]
        retrieved_docs = result["source_documents"]
        contexts = [doc.page_content for doc in retrieved_docs]

        print(f"\nAttempt {retry + 1}")
        print("\n Retrieved Context:")
        for i, doc in enumerate(retrieved_docs):
            print(f"\n[Chunk {i+1}]")
            print(f"Content:\n{doc.page_content}")
            print(f"Metadata: {doc.metadata}\n")

        ground_truth = generate_ground_truth(user_input)
        relevancy_score = compute_response_relevancy(user_input, answer)
        faithful = check_faithfulness(answer, contexts)
        context_recall_score = compute_context_recall(user_input, ground_truth, contexts)
        context_precision_score = compute_context_precision(answer, contexts)

        print("\n Original Query:", user_input)
        print("\n Generated Answer:\n", answer)
        print("\n Ground Truth (LLaMA 3.2):\n", ground_truth)
        print(f"\n Response Relevancy Score: {relevancy_score}%")
        print(f" Faithfulness to Context: {faithful}%")
        print(f" Context Recall Score : {context_recall_score}%")
        print(f" Context Precision Score : {context_precision_score}%")

        if (
            relevancy_score >= THRESHOLD and
            faithful >= THRESHOLD and
            context_recall_score >= THRESHOLD and
            context_precision_score >= THRESHOLD
        ):
            print("\n All metrics passed. Answer accepted.\n")
            break
        else:
            retry += 1
            if retry < MAX_RETRIES:
                print("\n One or more metrics failed. Regenerating...\n")
            else:
                print("\n Max retries reached. Using last attempt.\n")
