# app.py - REFACTORED FOR DYNAMIC AGENT CREATION WITH IMPROVED UI

import streamlit as st
import os
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter

# --- Page Configuration ---
st.set_page_config(
    page_title="Multi Doc Agent",
    page_icon="✍",
    layout="wide"
)

# --- Configuration & Templates ---
load_dotenv()
DB_PATH = "multi_agent_chroma_db"
PROMPT_TEMPLATE = """
You are a helpful and precise expert on the document provided. Your goal is to provide accurate, relevant answers based exclusively on the given context.

A user has asked the following question:
"{user_query}"

Here are the most relevant sections from the document. Each block includes the source page number.
---CONTEXT---
{context_string}
---END CONTEXT---

Your tasks are:
1.  Formulate a clear and concise answer to the user's question, using ONLY the information found in the context blocks.
2.  Do not use any prior knowledge or information outside of the provided context.
3.  If the information in the context is not sufficient to answer the question, you must state: "I could not find a definitive answer in the provided document."
"""

# --- Resource Loading (Cached for performance) ---
@st.cache_resource
def load_resources():
    """Loads all necessary models and database clients."""
    print("Initializing resources...")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        GOOGLE_API_KEY = os.environ['GOOGLE_API_KEY']
        genai.configure(api_key=GOOGLE_API_KEY)
        llm = genai.GenerativeModel('gemini-1.5-flash')
    except (KeyError, ValueError) as e:
        st.error(f"API Key error: {e}. Please set your GOOGLE_API_KEY in the .env file.")
        return None, None, None
    print("Resources initialized.")
    return embedding_model, client, llm

embedding_model, db_client, llm = load_resources()

# --- Agent Creation & Deletion Logic ---
def process_and_store_pdf(pdf_file, collection_name, client):
    """Processes a PDF and creates a ChromaDB collection."""
    pdf_bytes = pdf_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages_content = [page.get_text() for page in doc]
    metadatas = [{"page_number": i + 1} for i in range(len(doc))]
    doc.close()

    if not any(pages_content):
        st.error("Could not extract any text from the PDF.")
        return False
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.create_documents(pages_content, metadatas=metadatas)
    
    try:
        if collection_name in [c.name for c in client.list_collections()]:
            client.delete_collection(name=collection_name)
        collection = client.create_collection(name=collection_name)
        collection.add(
            ids=[f"{collection_name}_{i}" for i, _ in enumerate(chunks)],
            documents=[chunk.page_content for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks]
        )
        return True
    except Exception as e:
        st.error(f"Error creating ChromaDB collection: {e}")
        return False

def delete_agent(agent_name_to_delete, client):
    """Deletes an agent's data and updates the session state."""
    try:
        collection_name = st.session_state.agent_list[agent_name_to_delete]
        client.delete_collection(name=collection_name)
        
        # Update session state
        st.session_state.agent_list.pop(agent_name_to_delete, None)
        st.session_state.messages.pop(agent_name_to_delete, None)
        
        # Reset active agent if the deleted one was active
        if st.session_state.active_agent == agent_name_to_delete:
            st.session_state.active_agent = next(iter(st.session_state.agent_list), None)
            
        st.toast(f"Agent '{agent_name_to_delete}' deleted successfully!", icon="✅")
        return True
    except Exception as e:
        st.error(f"Error deleting agent: {e}")
        return False

# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = {}
if "agent_list" not in st.session_state:
    try:
        existing_collections = db_client.list_collections()
        # The display name (key) and collection name (value) are the same
        st.session_state.agent_list = {col.name: col.name for col in existing_collections}
    except Exception:
        st.session_state.agent_list = {}
if "active_agent" not in st.session_state:
    st.session_state.active_agent = next(iter(st.session_state.agent_list), None)

# --- Sidebar UI ---
with st.sidebar:
    st.title("Mutli Doc Agent")
    st.markdown("---")

    st.header("Create New Agent")
    with st.form("new_agent_form", clear_on_submit=True):
        uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
        submitted = st.form_submit_button("Create Agent")
        if submitted and uploaded_file:
            agent_name = os.path.splitext(uploaded_file.name)[0]
            collection_name = "".join(e for e in agent_name if e.isalnum() or e in ('_', '-')).lower()
            if not collection_name:
                st.error("Invalid PDF name. Please use alphanumeric characters.")
            else:
                with st.spinner(f"Creating agent from {uploaded_file.name}..."):
                    success = process_and_store_pdf(uploaded_file, collection_name, db_client)
                    if success:
                        st.session_state.agent_list[agent_name] = collection_name
                        st.session_state.active_agent = agent_name
                        st.success("Agent created successfully!")
                        st.rerun()

    st.markdown("---")
    st.header("My Agents")
    if not st.session_state.agent_list:
        st.info("No agents created yet.")
    else:
        for agent_name in list(st.session_state.agent_list.keys()):
            col1, col2 = st.columns([4, 1])
            btn_type = "primary" if agent_name == st.session_state.active_agent else "secondary"
            with col1:
                if st.button(agent_name, use_container_width=True, type=btn_type):
                    st.session_state.active_agent = agent_name
                    st.rerun()
            with col2:
                if st.button("🗑️", key=f"delete_{agent_name}", help=f"Delete agent {agent_name}"):
                    if delete_agent(agent_name, db_client):
                        st.rerun()

# --- Main Chat Interface ---
if not st.session_state.agent_list:
    st.info("👋 Welcome! Create your first agent by uploading a PDF in the sidebar to get started.")
else:
    active_agent_name = st.session_state.active_agent
    if active_agent_name not in st.session_state.messages:
        st.session_state.messages[active_agent_name] = []

    # Chat Header
    col1, col2 = st.columns([8, 2])
    with col1:
        st.header(f"Chat with: {active_agent_name}")
    with col2:
        if st.button("Clear Chat 🧹"):
            st.session_state.messages[active_agent_name] = []
            st.rerun()

    # Display messages
    for message in st.session_state.messages[active_agent_name]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("View Sources"):
                    for source in message["sources"]:
                        st.info(source)

    # Handle new user input
    if prompt := st.chat_input(f"Ask {active_agent_name} a question..."):
        if not llm:
            st.error("LLM not initialized. Please check your GOOGLE_API_KEY.")
        else:
            user_message = {"role": "user", "content": prompt}
            st.session_state.messages[active_agent_name].append(user_message)
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.spinner("Thinking..."):
                try:
                    collection = db_client.get_collection(name=st.session_state.agent_list[active_agent_name])
                    results = collection.query(query_texts=[prompt], n_results=5)
                    
                    context_items = [f"Source Page: {meta.get('page_number', 'N/A')}\nContent: {doc}" for doc, meta in zip(results['documents'][0], results['metadatas'][0])]
                    context_string = "\n\n---\n\n".join(context_items)
                    
                    final_prompt = PROMPT_TEMPLATE.format(user_query=prompt, context_string=context_string)
                    response = llm.generate_content(final_prompt)
                    
                    assistant_response = {
                        "role": "assistant",
                        "content": response.text,
                        "sources": context_items
                    }
                    st.session_state.messages[active_agent_name].append(assistant_response)
                    st.rerun()

                except Exception as e:
                    st.error(f"An error occurred: {e}")