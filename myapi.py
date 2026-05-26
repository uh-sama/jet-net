
from fastapi import FastAPI, Query
from pydantic import BaseModel
from langchain_ollama import OllamaEmbeddings
from fastapi.responses import StreamingResponse
import json
from ingestion import ingest_documents
from evaluation import evaluate_query
from typing import List
from langdetect import detect
from latency import load_rag_retrievers
from latency import format_with_history
import time
from infomaniak import combined_query
import shutil
from fastapi import UploadFile, File
import os

app = FastAPI()

class QueryRequest(BaseModel):
    question: str
    index_name: str
    history: List[dict] = []

@app.post("/merge-and-answer")
async def merge_and_answer(payload: QueryRequest):
    question = payload.question
    user_lang = detect(question)
    index = payload.index_name
    history = payload.history
    embedding_model = OllamaEmbeddings(model="jeffh/intfloat-multilingual-e5-large-instruct:f32")

    max_history_length = 5
    truncated_history = history[-max_history_length:]
    history_text = format_with_history(question, truncated_history, max_history_length)

    start = time.time()

    responses = load_rag_retrievers(question, truncated_history, embedding_model, index_name = index)
    vector_answer = responses["vector_answer"]
    graph_answer = responses["graph_answer"]
    context = responses["context"]
    extracted_metadatas = responses["metadatas"]

    merged_prompt = f"""
    Conversation so far:
    {history_text}

    Now, answer the following using both sources.
    User Query: {question}
    Knowledge Graph Answer: {graph_answer}
    Vector Database Answer: {vector_answer}
    stricly follow the user query language and respond in the same language {user_lang}.
    """

    def generate_answer():
        merged_answer, model_used = combined_query(merged_prompt, lang=user_lang)
        print("Merged Answer:", merged_answer)
        print("MODEL_USED:", model_used)

        llm_time = time.time()
        print("Until LLM merged: ", llm_time - start)
        eval_result = evaluate_query(question, merged_answer, index, context)
        eval_time = time.time()
        print("Until Evaluation: ", eval_time - start)
        # evaluation_summary = f"""
        # ---
        # Metadata:
        # Sources: {', '.join(extracted_metadatas)}
        # ---
        # Evaluation Metrics:
        # Relevancy: {eval_result['relevancy']}% |  
        # Faithfulness: {eval_result['faithfulness']}% |  
        # Recall: {eval_result['context_recall']}% |  
        # Precision: {eval_result['context_precision']}%
        # """.strip()

        # Handle source fallback suppression based on evaluation
        if eval_result["relevancy"] == 0.0 and eval_result["context_recall"] == 0.0:
            sources_used = "This is a Generic response, the information you are looking for is not mention in any of the uploaded documents."
        else:
            sources_used = ', '.join(extracted_metadatas)

        evaluation_summary = f"""
        ---
        Metadata:
        Sources: {sources_used}
        ---
        Evaluation Metrics:
        Relevancy: {eval_result['relevancy']}% |  
        Faithfulness: {eval_result['faithfulness']}% |  
        Recall: {eval_result['context_recall']}% |  
        Precision: {eval_result['context_precision']}%
        """.strip()


        final_response = f"{merged_answer}\n\n{evaluation_summary}"
        yield json.dumps({"text": final_response}) + "\n"

    return StreamingResponse(generate_answer(), media_type="application/json")

@app.post("/ingest")
def ingest(Name: str = Query(default="Pascal RAG")):
    result = ingest_documents(name=Name)
    return result


