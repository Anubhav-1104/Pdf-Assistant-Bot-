# 📄 PDF Assistant Bot  
A Retrieval-Augmented Generation (RAG) application built using **Streamlit**, **Groq LLMs**, **HuggingFace Embeddings**, and **FAISS Vector Database**.  
This bot allows users to upload and query research papers or any PDF documents with accurate, context-aware answers.

---

## 🚀 Features

- 🔍 **RAG-based Question Answering** on PDF documents  
- ⚡ **FAISS Vector Search** for fast retrieval  
- 🧠 **HuggingFace Embeddings** (`all-MiniLM-L6-v2`)  
- 🤖 **Groq LLM** (`Gemma-7b-It`) for high-speed responses  
- ✂️ **Automatic text chunking** using `RecursiveCharacterTextSplitter`  
- 🧾 **Context-aware answers** with similarity search preview  
- 🎨 Built with **Streamlit UI**  

---

## 🏗️ Tech Stack

| Component | Technology |
|----------|------------|
| Framework | Streamlit |
| LLM | Groq (`Gemma-7b-It`) |
| Embeddings | HuggingFace Transformers |
| Vector Store | FAISS |
| Document Loader | PyPDFDirectoryLoader |
| Chunking | RecursiveCharacterTextSplitter |
| RAG Pipeline | LangChain + your custom chain |

---

## 📁 Project Structure

.
├── app.py # Main Streamlit app
├── research_paper/ # Folder containing PDFs
├── requirements.txt # Dependencies
└── README.md # Project documentation

---

## 🔧 Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/Anubhav-1104/Pdf-Assistant-Bot-.git
cd Pdf-Assistant-Bot-

python -m venv .venv
source .venv/bin/activate       # Mac/Linux
.venv\Scripts\activate          # Windows


pip install -r requirements.txt
GROQ_API_KEY=your_groq_api_key_here
streamlit run app.py
