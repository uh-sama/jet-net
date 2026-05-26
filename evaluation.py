
import os
import re
import requests
import json
import time
from docling.document_converter import DocumentConverter
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


from infomaniak import call_infomaniak, extract_assistant_content, LARGE_MODEL

# Config
THRESHOLD = 80
MAX_RETRIES = 2

def generate_ground_truth(query, contexts):
    context_text = "\n\n".join(contexts)
    #context_text = "\n\n".join(contexts[:3])
    
    prompt = f"""You are an assistant. Use the following context to answer the question. If that query is not relevant to context, simply say, "This query is not related to my knowledge base." Do not go out of the context. Give a short, necessary answer — no long lines.

Context:
{context_text}

Question:
{query}

Answer:"""

    response = extract_assistant_content(call_infomaniak(LARGE_MODEL, [{"role": "user", "content": prompt}]))
    return response


def evaluate_query(user_input, generated_answer, index_name, contexts):
    start = time.time()
    ground_truth = generate_ground_truth(user_input, contexts)
    gt_time = time.time()
    print("Ground Truth Generation takes: ", gt_time - start)

    
    context_text = "\n\n".join(contexts)
    #context_text = "\n\n".join(contexts[:2])

    
    prompt = f"""
You are an evaluator assistant. Given a question, a generated answer, a ground-truth answer, and a retrieved context, evaluate the following 4 metrics:

1. **Response Relevancy** — How directly relevant is the generated answer to the user's question?
2. **Faithfulness** — Does the answer accurately reflect the information from the context?
3. **Context Recall** — How much of the information needed to answer the question was present in the retrieved context?
4. **Context Precision** — How much of the generated answer is based strictly on the context?

Respond only with this JSON format:
{{
    "relevancy": <score from 0 to 100>,
    "faithfulness": <score from 0 to 100>,
    "context_recall": <score from 0 to 100>,
    "context_precision": <score from 0 to 100>
}}

---

Question:
\"\"\"{user_input}\"\"\"

Generated Answer:
\"\"\"{generated_answer}\"\"\"

Ground Truth Answer:
\"\"\"{ground_truth}\"\"\"

Retrieved Context:
\"\"\"{context_text}\"\"\"
"""

    response = extract_assistant_content(call_infomaniak(LARGE_MODEL, [{"role": "user", "content": prompt}])).strip()
    end = time.time()
    print("Evaluation LLM Call takes: ", end - gt_time)

    response = re.sub(r"^```(?:json)?|```$", "", response.strip(), flags=re.IGNORECASE).strip()
    try:
        scores = json.loads(response)
        relevancy_score = float(scores.get("relevancy"))
        context_recall_score = float(scores.get("context_recall"))
        context_precision_score = float(scores.get("context_precision"))
        faithful = float(scores.get("faithfulness"))
    except Exception as e:
        print("Failed to parse LLM output. Raw response:\n", response)
        relevancy_score = context_recall_score = context_precision_score = faithful = 0

    final_res = {
        "query": user_input,
        "answer": generated_answer,
        "ground_truth": ground_truth,
        "relevancy": relevancy_score,
        "faithfulness": faithful,
        "context_recall": context_recall_score,
        "context_precision": context_precision_score,
    }

    print(final_res)
    if (
        relevancy_score >= THRESHOLD and
        faithful >= THRESHOLD and
        context_recall_score >= THRESHOLD and
        context_precision_score >= THRESHOLD
    ):
        print("\n All metrics passed. Answer accepted.\n")
        return final_res
    else:
        print("\n One or more test failed.\n")
        return final_res
