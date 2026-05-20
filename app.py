import streamlit as st
import json
import ollama
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Page config MUST be first
st.set_page_config(page_title="SKNCOE Marathi Chatbot", layout="wide")

# Google Fonts for Devanagari
st.markdown('<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;500;600;700&display=swap" rel="stylesheet">', unsafe_allow_html=True)

# Keyboard CSS
_keyboard_css = """
<style>
div[data-testid='stExpander'] {
    border: 2px solid #6c63ff;
    border-radius: 16px;
    background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%);
    box-shadow: 0 8px 32px rgba(108, 99, 255, 0.15);
}

.keyboard-label {
    color: #a78bfa;
    font-weight: 700;
    font-size: 0.85rem;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin: 6px 0 4px 0;
    padding: 4px 12px;
    background: rgba(167, 139, 250, 0.08);
    border-left: 3px solid #a78bfa;
    border-radius: 0 6px 6px 0;
    display: inline-block;
}

div[data-testid='stExpander'] button[kind='secondary'] {
    background: linear-gradient(145deg, #2a2a4a, #1e1e3a) !important;
    color: #e2e8f0 !important;
    border: 1px solid rgba(108, 99, 255, 0.3) !important;
    border-radius: 10px !important;
    font-size: 1.25rem !important;
    font-weight: 600 !important;
    font-family: 'Noto Sans Devanagari', sans-serif !important;
    min-width: 48px !important;
    height: 50px !important;
    padding: 0 !important;
    transition: all 0.15s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-shadow: 0 2px 4px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.05) !important;
}

div[data-testid='stExpander'] button[kind='secondary']:hover {
    background: linear-gradient(145deg, #3d3d6b, #2d2d5a) !important;
    border-color: #a78bfa !important;
    transform: translateY(-2px) scale(1.05) !important;
    box-shadow: 0 6px 16px rgba(167, 139, 250, 0.25), inset 0 1px 0 rgba(255,255,255,0.1) !important;
    color: #ffffff !important;
}

div[data-testid='stExpander'] button[kind='primary'] {
    background: linear-gradient(145deg, #10b981, #059669) !important;
    color: white !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 8px 24px !important;
    box-shadow: 0 4px 12px rgba(16, 185, 129, 0.3) !important;
    transition: all 0.2s ease !important;
}

div[data-testid='stExpander'] button[kind='primary']:hover {
    background: linear-gradient(145deg, #34d399, #10b981) !important;
    box-shadow: 0 6px 18px rgba(52, 211, 153, 0.4) !important;
    transform: translateY(-1px) !important;
}

.quick-phrase-btn button {
    background: linear-gradient(145deg, #1e3a5f, #162d4a) !important;
    border: 1px solid rgba(59, 130, 246, 0.3) !important;
    border-radius: 20px !important;
    font-size: 0.9rem !important;
    height: auto !important;
    padding: 6px 14px !important;
    color: #93c5fd !important;
    white-space: nowrap !important;
}

.quick-phrase-btn button:hover {
    background: linear-gradient(145deg, #2563eb, #1d4ed8) !important;
    color: #ffffff !important;
    border-color: #60a5fa !important;
}
</style>
"""
st.markdown(_keyboard_css, unsafe_allow_html=True)

# Load JSON data
try:
    with open("college_data.json", "r", encoding="utf-8") as file:
        data = json.load(file)
except FileNotFoundError:
    st.error("college_data.json not found!")
    st.stop()

# Convert JSON to Documents
def load_documents(data):
    """Convert JSON data to LangChain Documents"""
    docs = []
    
    def flatten_data(obj, prefix=""):
        """Recursively flatten nested JSON"""
        if isinstance(obj, dict):
            for key, value in obj.items():
                new_prefix = f"{prefix} - {key}" if prefix else key
                if isinstance(value, (dict, list)):
                    flatten_data(value, new_prefix)
                else:
                    content = f"{new_prefix}: {value}"
                    docs.append(Document(page_content=content, metadata={"source": key}))
        elif isinstance(obj, list):
            for item in obj:
                flatten_data(item, prefix)
    
    flatten_data(data)
    return docs if docs else [Document(page_content=json.dumps(data, ensure_ascii=False))]

# Setup RAG with Chroma
@st.cache_resource
def setup_rag():
    """Create vector store and retriever"""
    docs = load_documents(data)
    
    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    split_docs = text_splitter.split_documents(docs)
    
    # Create embeddings and vector store
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_store = Chroma.from_documents(
        split_docs,
        embeddings,
        persist_directory="./chroma_db"
    )
    
    return vector_store.as_retriever(search_kwargs={"k": 5})

retriever = setup_rag()

# Title and Info
st.title("🎓 SKNCOE मराठी हेल्पडेस्क चॅटबॉट")
st.info("नमस्कार! कृपया तुमचा प्रश्न विचारा.")

# Sidebar
st.sidebar.title("About Chatbot")
st.sidebar.write("""
This chatbot provides information about:
- **Admissions** - प्रवेश प्रक्रिया
- **Courses** - कोर्स माहिती
- **Placements** - नोकरी व्यवस्था
- **Scholarships** - शिष्यवृत्ती
- **Facilities** - सुविधा
""")

st.sidebar.markdown("---")
st.sidebar.markdown("### ℹ️ How to Use")
st.sidebar.write("Type your question in Marathi or English below.")

# Get LLM Response
def get_response(question):
    """Generate response using RAG + Ollama"""
    try:
        # Retrieve relevant documents
        docs = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in docs])
        
        if not context.strip():
            return "क्षमस्व, या विषयावर माहिती उपलब्ध नाही."
        
        # Query Ollama
        response = ollama.chat(
            model="llama3",
            messages=[
                {
                    "role": "system",
                    "content": f"""तुम्ही SKNCOE कॉलेजचा मराठी हेल्पडेस्क चॅटबॉट आहात.
तुम्ही केवळ कॉलेजबद्दल माहिती देता.

खाली दिलेल्या माहितीवर आधारित उत्तर द्या:

{context}

नियम:
1. फक्त मराठीत उत्तर द्या
2. केवळ दिलेली माहिती वापरा
3. जर माहिती नसेल तर सांगा: "ही माहिती उपलब्ध नाही"
4. संक्षिप्त आणि स्पष्ट उत्तर द्या"""
                },
                {"role": "user", "content": question}
            ],
            stream=False
        )
        
        answer = response.get("message", {}).get("content", "")
        return answer if answer.strip() else "उत्तर मिळाले नाही. कृपया पुन्हा प्रयत्न करा."
        
    except Exception as e:
        st.error(f"त्रुटी: {str(e)}")
        return "सध्या उत्तर मिळत नाही. कृपया पुन्हा प्रयत्न करा."

# Chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
user_input = st.chat_input("तुमचा प्रश्न लिहा...")

if user_input:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    
    # Get and display response
    with st.chat_message("assistant"):
        with st.spinner("विचार करत आहे..."):
            response = get_response(user_input)
            st.markdown(response)
    
    # Add assistant message
    st.session_state.messages.append({"role": "assistant", "content": response})