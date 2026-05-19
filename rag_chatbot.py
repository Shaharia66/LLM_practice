from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

# ✅ Setup AI
llm = ChatGroq(
    api_key="GROQ_API_KEY",
    model="llama-3.3-70b-versatile"
)

# ✅ Setup Embeddings (converts text to vectors)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ✅ Load all PDFs from folder
def load_pdfs(folder):
    all_docs = []
    pdf_files = [f for f in os.listdir(folder) if f.endswith(".pdf")]

    print(f"📄 Found {len(pdf_files)} PDF files:")
    for pdf in pdf_files:
        print(f"   → {pdf}")
        loader = PyPDFLoader(os.path.join(folder, pdf))
        docs = loader.load()
        all_docs.extend(docs)
        print(f"   ✅ Loaded: {pdf} ({len(docs)} pages)")

    return all_docs

# ✅ Split into chunks
def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,      # 500 characters per chunk
        chunk_overlap=50     # 50 characters overlap between chunks
    )
    chunks = splitter.split_documents(docs)
    print(f"\n✅ Split into {len(chunks)} chunks!")
    return chunks

# ✅ Create Vector Database
def create_vector_db(chunks):
    print("\n⏳ Creating Vector Database...")
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"  # save to disk
    )
    print("✅ Vector Database created!")
    return vector_db

# ✅ Search relevant chunks
def search_docs(vector_db, question, k=3):
    results = vector_db.similarity_search(question, k=k)
    return results

# ✅ Setup prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant that answers 
    questions based on the provided context.
    
    Context: {context}
    
    Rules:
    1. Only answer from the context
    2. If answer not found say 'Not found in documents!'
    3. Be concise and clear
    """),
    ("human", "{question}")
])

parser = StrOutputParser()
chain = prompt | llm | parser

# ✅ Main RAG Chatbot
def main():
    print("=" * 50)
    print("🤖 RAG PDF Chatbot - Day 10")
    print("=" * 50)

    # Load PDFs
    print("\n📚 Loading PDFs...")
    docs = load_pdfs(".")

    # Split into chunks
    print("\n✂️ Splitting into chunks...")
    chunks = split_docs(docs)

    # Create vector database
    vector_db = create_vector_db(chunks)

    print("\n🤖 RAG Chatbot Ready!")
    print("Commands: 'quit' to exit")
    print("-" * 50)

    while True:
        question = input("\nYou: ")

        if question.lower() == "quit":
            print("Goodbye! 👋")
            break

        # ✅ Search relevant chunks
        print("🔍 Searching relevant information...")
        relevant_docs = search_docs(vector_db, question)

        # ✅ Combine relevant chunks
        context = "\n\n".join([doc.page_content for doc in relevant_docs])

        # ✅ Get AI answer
        response = chain.invoke({
            "context": context,
            "question": question
        })

        print(f"\n🤖 AI: {response}")
        print("\n📌 Sources used:")
        for i, doc in enumerate(relevant_docs):
            print(f"   {i+1}. {doc.metadata.get('source', 'Unknown')} - Page {doc.metadata.get('page', '?')}")
        print("-" * 50)

if __name__ == "__main__":
    main()

