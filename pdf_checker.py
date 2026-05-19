from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.document_loaders import PyPDFLoader
import os

# ✅ Setup AI
llm = ChatGroq(
    api_key="GROQ_API_KEY",
    model="llama-3.3-70b-versatile"
)

# ✅ Load ONE PDF
def load_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    text = ""
    for page in pages:
        text += page.page_content
    return text

# ✅ Load MULTIPLE PDFs
def load_multiple_pdfs(pdf_folder):
    all_text = ""
    pdf_files = []

    # Find all PDF files in folder
    for file in os.listdir(pdf_folder):
        if file.endswith(".pdf"):
            pdf_files.append(file)

    if not pdf_files:
        print("❌ No PDF files found!")
        return ""

    print(f"📄 Found {len(pdf_files)} PDF files:")
    for i, pdf in enumerate(pdf_files):
        print(f"   {i+1}. {pdf}")

    # Load each PDF
    for pdf_file in pdf_files:
        pdf_path = os.path.join(pdf_folder, pdf_file)
        print(f"\n📖 Loading: {pdf_file}...")
        text = load_pdf(pdf_path)
        all_text += f"\n\n--- Document: {pdf_file} ---\n\n{text}"
        print(f"✅ Loaded: {pdf_file} ({len(text)} characters)")

    return all_text

# ✅ Main chatbot
def main():
    # Load all PDFs from current folder
    pdf_folder = "."   # current folder
    
    print("=" * 50)
    print("📚 Multiple PDF Chatbot")
    print("=" * 50)

    all_text = load_multiple_pdfs(pdf_folder)

    if not all_text:
        return

    print(f"\n✅ All PDFs loaded!")
    print(f"📊 Total characters: {len(all_text)}")
    print("-" * 50)

    # Memory with all PDF content
    messages = [
        SystemMessage(content=f"""You are a helpful assistant 
        that answers questions based on these documents:

        {all_text}

        Rules:
        1. Only answer from the documents
        2. If answer not found say 'Not found in documents!'
        3. If answer is from specific document, mention which document
        """)
    ]

    print("\n🤖 PDF Chatbot Ready!")
    print("Commands:")
    print("  'quit'  → exit")
    print("  'clear' → reset conversation")
    print("  'docs'  → show loaded documents")
    print("-" * 50)

    # Track loaded pdfs
    loaded_pdfs = [f for f in os.listdir(pdf_folder) if f.endswith(".pdf")]

    while True:
        question = input("\nYou: ")

        # Quit
        if question.lower() == "quit":
            print("Goodbye! 👋")
            break

        # Clear conversation
        elif question.lower() == "clear":
            messages = messages[:1]  # keep system message only
            print("🗑️ Conversation cleared!")
            continue

        # Show loaded documents
        elif question.lower() == "docs":
            print("\n📚 Loaded Documents:")
            for i, doc in enumerate(loaded_pdfs):
                print(f"   {i+1}. {doc}")
            continue

        # Add question
        messages.append(HumanMessage(content=question))

        # Get answer
        response = llm.invoke(messages)

        # Add to memory
        messages.append(response)

        print(f"\n🤖 AI: {response.content}")
        print("-" * 50)

if __name__ == "__main__":
    main()
