import os
import json
from pathlib import Path
from docling.document_converter import DocumentConverter
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Weaviate
from langchain_community.chat_models import ChatOllama
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph
from langchain_core.documents import Document
from infomaniak_llm import ChatInfomaniak
from utility import sanitize_name
from write_pipeline import write_pipeline_file

# Setup
base_url = "http://127.0.0.1:11434"
RESERVED_WEAVIATE_KEYS = {"id", "class", "vector", "creationTimeUnix"}
TRACKING_FILE = "ingested_files.json"  

def sanitize_graph_document_labels(graph_docs):
    for gdoc in graph_docs:
        for node in gdoc.nodes:
            node_type = getattr(node, "type", None)
            if not node_type or not node_type.strip() or '\x00' in node_type:
                print(f"[WARNING] Invalid node type found: '{node_type}' — setting to 'Unknown'")
                node.type = "Unknown"
    return graph_docs



def deep_sanitize_metadata(doc: Document) -> Document:
    reserved_keys = {"id", "class", "vector", "creationTimeUnix"}
    clean_meta = {}
    for k, v in doc.metadata.items():
        if k in reserved_keys:
            clean_meta[f"custom_{k}"] = v
        else:
            clean_meta[k] = v
    return Document(page_content=doc.page_content, metadata=clean_meta)

#  Load previously ingested file list
def load_ingested_files():
    if os.path.exists(TRACKING_FILE):
        with open(TRACKING_FILE, 'r') as f:
            return set(json.load(f))
    return set()

#  Save updated list
def save_ingested_files(ingested_files):
    with open(TRACKING_FILE, 'w') as f:
        json.dump(list(ingested_files), f)

#  Main ingestion function (unchanged structure)
def ingest_documents(folder_path: str = "./documents", name: str = "Pascal RAG"):
    index_name = sanitize_name(name)
    folder = Path(folder_path)
    converter = DocumentConverter()
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    embedding_model = OllamaEmbeddings(
        model="jeffh/intfloat-multilingual-e5-large-instruct:f32",
        base_url=base_url
    )
    weaviate_url = "http://localhost:8080"

    # Neo4j setup
    os.environ["NEO4J_URI"] = "bolt://localhost:7687"
    os.environ["NEO4J_USERNAME"] = "neo4j"
    os.environ["NEO4J_PASSWORD"] = "Janiraoy@565"
    graph = Neo4jGraph(refresh_schema=False)
    llm = ChatInfomaniak(model="llama3", temperature=0.7)
    llm_transformer = LLMGraphTransformer(llm=llm)

    all_documents = []
    ingested_files = load_ingested_files()     
    newly_ingested = set()                    

    for file_path in folder.iterdir():
        if file_path.suffix.lower() in [".pdf", ".docx", ".txt", ".xlsx", ".csv"]:
            if file_path.name in ingested_files:
                print(f"⏭️ Skipping already ingested file: {file_path.name}")
                continue

            try:
                # ✅ PATCHED .txt fallback handling here
                if file_path.suffix.lower() == ".txt":
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            doc_text = f.read()
                    except UnicodeDecodeError:
                        print(f"[WARNING] Retrying with utf-16 for {file_path.name}")
                        with open(file_path, 'r', encoding='utf-16') as f:
                            doc_text = f.read()
                else:
                    result = converter.convert(file_path)
                    doc_text = result.document.export_to_markdown()

                docs = splitter.split_text(doc_text)
                #texts = [f"passage: {doc}" for doc in docs]
                texts = [f"passage: {doc.strip()}" for doc in docs]

                metadatas = [{"source": str(file_path.name), "chunk_index": idx} for idx, doc in enumerate(docs)]
                documents = [Document(page_content=text, metadata=meta) for text, meta in zip(texts, metadatas)]
                all_documents.extend(documents)

                graph_documents = llm_transformer.convert_to_graph_documents(documents)
                graph_documents = sanitize_graph_document_labels(graph_documents)
                print(f"Processing {file_path.name} - Nodes: {len(graph_documents[0].nodes)}, Relationships: {len(graph_documents[0].relationships)}")
                if graph_documents:
                    print(f"Adding {len(graph_documents)} graph documents for {file_path.name}")
                    graph.add_graph_documents(graph_documents, baseEntityLabel=True, include_source=True)

                newly_ingested.add(file_path.name)

            except Exception as e:
                print(f"❌ Error processing {file_path.name}: {e}")

    cleaned_documents = [deep_sanitize_metadata(doc) for doc in all_documents]
    if cleaned_documents:
        for doc in cleaned_documents:
            if "id" in doc.metadata:
                print(f"[WARNING] Reserved key 'id' found in metadata: {doc.metadata}")
        print(f"Chunks Ingested: {len(cleaned_documents)}")        
        vectorstore = Weaviate.from_documents(
            documents=cleaned_documents,
            embedding=embedding_model,
            weaviate_url=weaviate_url,
            index_name=index_name
        )
        print("✅ Ingestion Done")
    else:
        print("ℹ️ No new documents to ingest.")

    #  Save updated tracking file
    ingested_files.update(newly_ingested)
    save_ingested_files(ingested_files)

    write_pipeline_file(user_input_name=name, index_name=index_name)
