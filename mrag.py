import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
#from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
import httpx
import os
from dotenv import load_dotenv
import json
import tiktoken
from langchain_core.documents import Document

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# Set a local cache directory for tiktoken to avoid download issues
tiktoken_cache_dir = "./token"
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

client = httpx.Client(verify=False) 

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# Embedding setup - Correct API key parameter
embedding_model = OpenAIEmbeddings(
    base_url="https://genailab.tcs.in",
    model="azure/genailab-maas-text-embedding-3-large",
    openai_api_key=api_key,
    http_client=client,
    )

# def get_vector_db(chunks, _embedding_model):
#     """Embeds text chunks and stores them in ChromaDB."""
#     vectordb = Chroma.from_texts(chunks, _embedding_model, persist_directory="./chroma_index")
#     vectordb.persist()
#     return vectordb

vector_store=Chroma(
    collection_name="Municipal_Employee_records",
    persist_directory="./chroma_records",
    embedding_function=embedding_model
)

if __name__ == "__main__":
    employee_list = []

    with open("data/info.json", 'r') as file:
        data = json.load(file)
        employee_list = data['employees']  
        metadata = data['metadata']  


    # Process and add documents to the vector store
    documents = []

    for idx, employee in enumerate(employee_list):
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=200)
        chunk = text_splitter.split_text(json.dumps(employee))
        
        

        # Create Document objects for each chunk
        for chunk in chunk:
            documents.append(Document(
                page_content=chunk,
                metadata=metadata
            ))


    # Add to vector store
    vector_store.add_documents(documents)
    

    print(f"Successfully added {len(vector_store.get()['documents'])} employee records to the vector store.")

    # Step 4: RAG QA Chain
    #retriever = vectordb.as_retriever()