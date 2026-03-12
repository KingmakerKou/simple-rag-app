from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from transformers import pipeline as hf_pipeline
import os

def load_document(file_path):
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()
    print(f"[✓] Loaded document: {file_path}")
    return documents

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    print(f"[✓] Split into {len(chunks)} chunks")
    return chunks

def build_vectorstore(chunks, persist_dir="./chroma_db"):
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents=chunks, embedding=embedding_model, persist_directory=persist_dir)
    print(f"[✓] Vector store built and saved")
    return vectorstore

def load_llm():
    pipe = hf_pipeline(
        "text-generation",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        max_new_tokens=200,
        do_sample=False,
        temperature=None,
        top_p=None,
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    print("[✓] LLM loaded (TinyLlama)")
    return llm

def build_rag_chain(vectorstore, llm):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    prompt = PromptTemplate.from_template(
        "Use the context below to answer the question. Be brief and direct.\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"
    )
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    print("[✓] RAG chain ready")
    return chain, retriever

def ask(chain, retriever, question):
    print(f"\n❓ Question: {question}")
    answer = chain.invoke(question)
    print(f"💡 Answer: {answer.strip()}")
    docs = retriever.invoke(question)
    print("📄 Sources used:")
    for doc in docs:
        snippet = doc.page_content[:120].replace("\n", " ")
        print(f"   → {snippet}...")

if __name__ == "__main__":
    DOC_PATH = "sample_data.txt"
    if not os.path.exists(DOC_PATH):
        with open(DOC_PATH, "w") as f:
            f.write("""
Artificial Intelligence (AI) is intelligence demonstrated by machines.
Machine Learning is a subset of AI that enables systems to learn from data.
Deep Learning uses neural networks with many layers to learn complex patterns.

Large Language Models (LLMs) like GPT and BERT are trained on massive text datasets.
They can generate text, answer questions, summarize documents, and more.

Retrieval-Augmented Generation (RAG) combines information retrieval with text generation.
In RAG, relevant documents are first retrieved from a knowledge base using embeddings.
The retrieved context is then passed to an LLM to generate a grounded, accurate answer.

ChromaDB is an open-source vector database used to store and retrieve text embeddings.
LangChain is a framework for building LLM-powered applications including RAG pipelines.
Sentence Transformers convert sentences into dense vector embeddings for similarity search.
""")
        print(f"[✓] Sample data created")

    docs    = load_document(DOC_PATH)
    chunks  = split_documents(docs)
    store   = build_vectorstore(chunks)
    llm     = load_llm()
    chain, retriever = build_rag_chain(store, llm)

    ask(chain, retriever, "What is RAG?")
    ask(chain, retriever, "What is ChromaDB used for?")
    ask(chain, retriever, "How does LangChain help in building AI apps?")
    print("\n[✓] RAG pipeline complete!")
