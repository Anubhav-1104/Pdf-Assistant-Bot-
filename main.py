import streamlit as st
import os
import time
from langchain_groq import ChatGroq
from langchain_community.embeddings import OllamaEmbeddings
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from dotenv import load_dotenv

load_dotenv()

# explicit embeddings model
DEFAULT_EMB_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'

embeddings = HuggingFaceEmbeddings(model_name=DEFAULT_EMB_MODEL)

# load the GROQ API Key
os.environ['GROQ_API_KEY'] = os.getenv('GROQ_API_KEY')
groq_api_key = os.getenv('GROQ_API_KEY')
llm = ChatGroq(api_key=groq_api_key, model='openai/gpt-oss-120b')

prompt = ChatPromptTemplate.from_template(
    """
    Answer the Questions based on the provided context only.
    Please provide the most accurate response based on the question
    <context>
    {context}
    </context>
    Question:{input}
    """
)

# --- FIXED PATH HERE ---
# Since main.py is inside "RAG Document", we just look for the "Research paper" folder directly.
def create_vector_embeddings(pdf_dir="Research paper"):
    if "vectors" in st.session_state:
        st.session_state.vectors = None 

    st.session_state.embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    
    # Debugging: Print current working directory to Streamlit to help you see where it's running
    # st.write(f"Current Working Directory: {os.getcwd()}")
    
    if not os.path.exists(pdf_dir):
        st.error(f"Directory not found: {pdf_dir}")
        st.error(f"Please ensure a folder named '{pdf_dir}' exists next to your main.py file.")
        return False

    st.session_state.loader = PyPDFDirectoryLoader(pdf_dir)
    st.session_state.documents = st.session_state.loader.load()
    
    if not st.session_state.documents:
        st.error(f"No documents found in {pdf_dir}")
        return False

    st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.documents[:50])
    
    try:
        st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings)
        return True
    except Exception as e:
        st.error(f"Failed to create FAISS index: {str(e)}")
        return False


st.write('RAG Document Q&A with GROQ')
user_prompt = st.text_input('Enter Your Query from Research paper')

if st.button('Document Embedding'):
    # --- FIXED PATH HERE TOO ---
    ok = create_vector_embeddings(pdf_dir="Research paper")
    if ok:
        st.success('Vector Database is ready')
    else:
        st.error('Vector Database creation failed — check messages above.')

if user_prompt:
    if "vectors" not in st.session_state:
        st.warning("⚠️ Vector Database is not ready. Please click the 'Document Embedding' button first.")
    else:
        document_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
        retriever = st.session_state.vectors.as_retriever()
        retrieval_chain = create_retrieval_chain(retriever, document_chain)

        start = time.process_time()
        response = retrieval_chain.invoke({'input': user_prompt})
        st.write(f"Response time: {time.process_time() - start:.3f}s")
        st.write(response.get('answer', 'No answer returned.'))

        with st.expander("Similarity Search"):
            for i, doc in enumerate(response.get('context', [])):
                st.write(doc.page_content)
                st.write('-------------------------------------------')