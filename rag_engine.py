import json
import os
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import ollama

# -------------------------------
# Convert JSON → Documents (improved flattening)
# -------------------------------
def load_documents(data):
    """Convert JSON data into Documents with rich, readable content for each key."""
    docs = []
    for key, value in data.items():
        label = key.replace("_", " ").title()

        if isinstance(value, list):
            # Join list items with bullet points for clarity
            items = "\n- ".join(map(str, value))
            content = f"{label}:\n- {items}"
        elif isinstance(value, dict):
            # Flatten dict into readable key-value pairs
            lines = []
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, list):
                    sub_items = ", ".join(map(str, sub_value))
                    lines.append(f"  {sub_key}: {sub_items}")
                elif isinstance(sub_value, dict):
                    lines.append(f"  {sub_key}: {json.dumps(sub_value, ensure_ascii=False)}")
                else:
                    lines.append(f"  {sub_key}: {sub_value}")
            content = f"{label}:\n" + "\n".join(lines)
        else:
            content = f"{label}: {value}"

        docs.append(Document(page_content=content, metadata={"source": key}))
    return docs

# -------------------------------
# Initial Setup
# -------------------------------
def setup_rag():
    """Build retriever from college_data.json. Uses in-memory ChromaDB to avoid file-locking issues on Windows."""

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    with open("college_data.json", "r", encoding="utf-8") as file:
        data = json.load(file)

    documents = load_documents(data)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents(documents)

    # Use in-memory Chroma to avoid Windows file-locking issues with persist_directory
    vector_store = Chroma.from_documents(
        docs,
        embedding=embeddings
    )

    return vector_store.as_retriever(search_kwargs={"k": 5})

# Lazy init — only build once per process
_retriever = None
def get_retriever():
    global _retriever
    if _retriever is None:
        print("[RAG] Building vector store from college_data.json...")
        _retriever = setup_rag()
        print("[RAG] Vector store ready!")
    return _retriever

def get_answer(question):
    try:
        retriever = get_retriever()
        docs = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in docs])

        print(f"[RAG] Question: {question}")
        print(f"[RAG] Retrieved {len(docs)} chunks")

        response = ollama.chat(
            model="gemma3:4b",
            messages=[
                {
                    "role": "system",
                    "content": f"""तुम्ही SKNCOE कॉलेजचा मराठी हेल्पडेस्क चॅटबॉट आहात.

नियम:
- फक्त मराठीत उत्तर द्या
- खाली दिलेल्या माहितीवर आधारित उत्तर द्या
- जर माहिती नसेल तर सांगा: "ही माहिती उपलब्ध नाही"
- संक्षिप्त आणि स्पष्ट उत्तर द्या

माहिती:
{context}
"""
                },
                {"role": "user", "content": question}
            ]
        )

        ans = response.get("message", {}).get("content", "")

        if not ans.strip():
            return "क्षमस्व, कृपया प्रश्न पुन्हा विचारा."

        return ans
    except Exception as e:
        print(f"[RAG] Error: {e}")
        return f"सध्या उत्तर मिळत नाही. त्रुटी: {e}"
