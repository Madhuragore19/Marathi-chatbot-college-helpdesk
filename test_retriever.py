import json
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
vector_store = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

retriever = vector_store.as_retriever(search_kwargs={"k": 5})

question = "तुमच्याकडे कोणते अभ्यासक्रम (courses) आहेत?"
print(f"QUESTION: {question}")
docs = retriever.invoke(question)
print(f"FOUND {len(docs)} DOCUMENTS")
for idx, doc in enumerate(docs):
    print(f"--- DOC {idx} ---")
    print(doc.page_content)
    print("------------------")
