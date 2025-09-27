import streamlit as st
import requests
import os
from dotenv import load_dotenv
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.docstore.document import Document
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {api_key}",
    "HTTP-Referer": "http://localhost",
    "X-Title": "KnowledgeBot"
}

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embedding(text):
    return embed_model.encode(text).tolist()

class CustomEmbeddings:
    def embed_documents(self, texts):
        return [get_embedding(t) for t in texts]

    def embed_query(self, text):
        return get_embedding(text)

def build_vector_db(chunks):
    embeddings = CustomEmbeddings()
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=None 
    )

def get_reply(prompt):
    payload = {
        "model": "mistralai/mistral-7b-instruct",
        "messages": [
            {"role": "system", "content": "You are a bratty, cocky bot who answers with sass but stays correct."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
        "max_tokens": 200
    }
    r = requests.post(BASE_URL, headers=headers, json=payload)
    try:
        return r.json()["choices"][0]["message"]["content"]
    except Exception:
        return f"Chat API error: {r.text}"

st.set_page_config(page_title="Knowledge Bot")
st.title("Knowledge Bot")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file is not None:
    reader = PdfReader(uploaded_file) #Extracting text
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    splitter = CharacterTextSplitter(chunk_size=800, chunk_overlap=100) #Chunking
    chunks = splitter.split_text(text)
    docs = [Document(page_content=chunk) for chunk in chunks]
    st.success(f"PDF loaded with {len(docs)} chunks")

    @st.cache_resource
    def get_vector_db(_docs):
        return build_vector_db(_docs)

    vector_db = get_vector_db(docs)

    user_query = st.text_input("Ask me something from your PDF:")

    if user_query and st.button("Go"):
        with st.spinner("Thinking..."):

            query_emb = get_embedding(user_query)
            results = vector_db.similarity_search_by_vector(query_emb, k=3)
            context = " ".join([r.page_content for r in results])
            prompt = f"Use this context to answer:\n{context}\n\nUser question: {user_query}"
            reply = get_reply(prompt)
            st.success(reply)
