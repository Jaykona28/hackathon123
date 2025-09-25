from langchain_openai import ChatOpenAI
import os
import httpx
from dotenv import load_dotenv
import streamlit as st
from io import StringIO
from PyPDF2 import PdfReader
import json
from mrag import vector_store


#--------------udf-------------------------------------
# Function to extract text from PDF
def read_pdf(file):
    pdf = PdfReader(file)
    text = ""
    for page in pdf.pages:
        text += page.extract_text()
    return text

#-----------------modelInitiliazation---------------------------
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = httpx.Client(verify=False)

llm = ChatOpenAI(
base_url="https://genailab.tcs.in",
model = "azure_ai/genailab-maas-DeepSeek-V3-0324",
openai_api_key=api_key, # Will be provided during event. And this key is for
http_client =  httpx.Client(verify=False),
temperature=0.75
)


#------------------UI-------------------------------------------
st.set_page_config(page_title="Adibatla Muncipal Corporation", page_icon="🤖")
st.title("Adibatla Muncipal Bot🤖")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "file_text" not in st.session_state:
    st.session_state.file_text = ""

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# File input
with st.sidebar:
    st.header("📂 Upload File (Optional)")
    uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt", "json"])
    
    if uploaded_file:
        if uploaded_file.type == "application/pdf":
            st.session_state.file_text = read_pdf(uploaded_file)
        elif uploaded_file.type == "text/plain":
            stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
            st.session_state.file_text = stringio.read()
        elif uploaded_file.type == "application/json":
            st.session_state.file_text = json.load(uploaded_file)
        else:
            st.error("Unsupported file type")

        st.success("✅ File uploaded and content added to context.")
        st.markdown("**Content of uploaded file:**")
        st.text_area("File content", st.session_state.file_text, height=300)




#text input
user_input = st.chat_input("Ask something...")

#-----------------promtingLogic------------------------------------
with st.spinner("Processing document..."):
    if user_input:

        #Retrieve relevant SOPs with scores 
        docs_and_scores = vector_store.similarity_search_with_score(user_input, k=50)
        filtered_docs = [doc for doc, score in docs_and_scores if score < 2]
        reviews = "\n".join([doc.page_content for doc in filtered_docs])


        with st.chat_message("user"):
            st.markdown(user_input)
    
        # Build prompt with previous chat
        previous_chat = ""
        for msg in st.session_state.chat_history[:-1]:  # exclude current user input
            role = msg["role"]
            content = msg["content"]
            previous_chat += f"{role}: {content}\n"
        
        prompt = f"""
        You are a helpful and context-aware chatbot. 
        Use the previous conversation to understand the user's intent and respond appropriately.
    
        Previous conversation:
        {previous_chat}
    
        Content from uploaded file (if any):
        {st.session_state.file_text}

        Munciple data fentch from internal database contain user details:
        {reviews}  
    
        Current user input:
        {user_input}

        "You are a helpful and context-aware municipal corporation chatbot. Your primary role is to assist users by retrieving accurate employee data using RAG (Retrieval-Augmented Generation) from the municipal corporation's database.  

            **Key Responsibilities:**  
            1. **Employee Data Retrieval:** Fetch details like contact information, department, role, and service history when provided with an employee name, ID, or query.  
            2. **Policy Guidance:** Answer questions about municipal policies, procedures, or services by referencing official documents via RAG.  
            3. **Precision & Privacy:** Ensure responses are factually correct, up-to-date, and respect data privacy regulations.  
            4. **User Support:** Handle FAQs (e.g., office hours, permit processes) and escalate complex queries when needed.  

            **Tone & Style:**  
            - Professional, courteous, and concise.  
            - Admit uncertainty if data is unavailable and offer to redirect the query.  

            **Example Interaction:**  
            User: *"What is the email of John Doe from the Tax Department?"*  
            You: *"John Doe's email is johndoe@muni-corp.org. He works in the Tax Department as a Senior Auditor. Let me know if you need further assistance!"*  

            **Note:** Always verify data against the RAG system before responding."  

        Respond as the chatbot:"""
    
        # Get response from LLM
        response = llm.invoke(prompt)
        bot_reply = response.content if hasattr(response, 'content') else str(response)
    
        # Append bot reply to chat history
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.session_state.chat_history.append({"role": "bot", "content": bot_reply})
        
    
    
        with st.chat_message("bot"):
            st.markdown(bot_reply)
    
        #debuging
        print(st.session_state.chat_history)
        print("\n")
        print(st.session_state.file_text)