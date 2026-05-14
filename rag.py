from dotenv import load_dotenv
from langchain_community.document_loaders import PDFMinerLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()
print("Loading PDFs...")
loader1 = PDFMinerLoader("docs.pdf")
loader2 = PDFMinerLoader("bert.pdf")
pages = loader1.load() + loader2.load()
print(f"Loaded {len(pages)} pages")
print("Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(pages)
print(f"Created {len(chunks)} chunks")

print("Creating embeddings and storing in FAISS...")
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
print("Vector store ready")

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the context below.
If you don't know, say you don't know.

Context: {context}

Question: {question}
""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("\nRAG pipeline ready! Ask questions about your lecture notes.")
print("Type 'quit' to exit\n")

while True:
    question = input("Your question: ")
    if question.lower() == "quit":
        break
    answer = chain.invoke(question)
    print(f"\nAnswer: {answer}\n")