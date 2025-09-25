import streamlit as st
from pdfminer.high_level import extract_text
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
import tempfile
import os
import httpx
import tiktoken

# Set a local cache directory for tiktoken to avoid download issues
tiktoken_cache_dir = "./token"
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir

# Use a standard httpx client. Use verify=False only if absolutely necessary for testing.
client = httpx.Client(verify=False) 

# Set up the Streamlit page
st.set_page_config(page_title="RAG PDF Summarizer")
st.title("RAG-powered PDF Summarizer")

# --- Caching expensive resources ---
# This decorator caches the expensive models so they are only initialized once.
def get_llm_and_embeddings():
    """Initializes and caches the LLM and embedding model."""
    # LLM setup - Correct API key parameter
    llm = ChatOpenAI(
        base_url="https://genailab.tcs.in",
        model="azure_ai/genailab-maas-DeepSeek-V3-0324",
        openai_api_key="sk-dOTF1oBlCkp0lhzzavGTXA", # <--- Correct parameter name, replace "YOUR_KEY"
        http_client=client
    )
    # Embedding setup - Correct API key parameter
    _embedding_model = OpenAIEmbeddings(
        base_url="https://genailab.tcs.in",
        model="azure/genailab-maas-text-embedding-3-large",
        openai_api_key="sk-dOTF1oBlCkp0lhzzavGTXA", # <--- Correct parameter name
        http_client=client
    )
    return llm, _embedding_model

llm, _embedding_model = get_llm_and_embeddings()

# This decorator caches the vector store after processing the PDF.

def get_vector_db(chunks, _embedding_model):
    """Embeds text chunks and stores them in ChromaDB."""
    vectordb = Chroma.from_texts(chunks, _embedding_model, persist_directory="./chroma_index")
    vectordb.persist()
    return vectordb

# --- Streamlit application logic ---
upload_file = st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt"])

if upload_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(upload_file.name)[-1]) as temp_file:
        temp_file.write(upload_file.read())
        temp_file_path = temp_file.name

    # --- Processing steps ---
    with st.spinner("Processing document..."):
        # Step 1: Extract text based on file type
        if upload_file.name.lower().endswith(".pdf"):
            raw_text = extract_text(temp_file_path)
        elif upload_file.name.lower().endswith(".txt"):
            with open(temp_file_path, "r", encoding="utf-8") as f:
                raw_text = f.read()
        else:
            st.error("Unsupported file type.")
            os.unlink(temp_file_path)
            st.stop()

        # Step 2: Chunking
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_text(raw_text)

        # Step 3: Embed and store in Chroma (now cached)
        vectordb = get_vector_db(chunks, _embedding_model)

        # Step 4: RAG QA Chain
        retriever = vectordb.as_retriever()
        rag_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            return_source_documents=True
        )

    # --- Summarization step ---
    summary_prompt = "Please summarize this document based on the key topics:"
    with st.spinner("Running RAG summarization..."):
        result = rag_chain.invoke({"query": summary_prompt})

    # --- Display the summary ---
    st.subheader("Summary")

    if 'result' in result:
        st.write(result['result'])
    else:
        st.error("Could not retrieve summary from the model.")

    os.unlink(temp_file_path)
