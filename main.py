from langchain_community.document_loaders import WebBaseLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_pinecone import PineconeVectorStore
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEndpointEmbeddings, HuggingFaceEndpoint
from pinecone import Pinecone
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain
from dotenv import load_dotenv
import os
os.environ["USER_AGENT"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
# Load environment variables
load_dotenv()

# Retrieve API keys from environment variables
huggingface_api = os.getenv('api')
pinecone_api = os.getenv('pinecone_api')
gemini_api = os.getenv('gemini_api')

# Initialize embedding model
embedding_model = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=huggingface_api
)

# Get website URL from user input
url = input("Please enter the URL of the website: ")
loader = WebBaseLoader(url)
documents = loader.load()

# Semantic chunking
text_splitter = SemanticChunker(
    embeddings=embedding_model,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=0.7
)
doc_splits = text_splitter.split_documents(documents)

# Set up Pinecone vector store
os.environ["PINECONE_API_KEY"] = pinecone_api

# Load documents into Pinecone index
vectorstore = PineconeVectorStore.from_documents(
    documents=doc_splits,
    embedding=embedding_model,
    index_name="hassan5-index",
    namespace="rag-namespace"
)

# Print number of documents added to Pinecone
print(f"Added {len(doc_splits)} documents to Pinecone.")

# Add documents to vector store (optional, if needed again)
vectorstore.add_documents(doc_splits)

# Set up retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5, "namespace": "rag-namespace"}
)

# Get user query and retrieve relevant documents
query = input("Please enter your query: ")
# results = retriever.get_relevant_documents(query)
results = retriever.invoke(query)

# Display retrieved documents
if not results:
    print("❌ No documents retrieved!")
else:
    for i, doc in enumerate(results):
        print(f"\nResult {i+1}:\n{doc.page_content[:300]}...")  # Preview 300 chars

# Combine retrieved documents into context
context = "\n\n".join(doc.page_content for doc in results)

# Define RAG prompt template
rag_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are an expert assistant helping answer questions using a document transcript.

STRICT RULES:
- ONLY use the provided context to answer. Do NOT guess.
- If you don't know the answer from the context, say: "I don't know based on the transcript."
- Be detailed, clear, and structured in your response.

Transcript Context:
--------------------
{context}
--------------------

User Question:
{question}

Your Detailed Answer:
"""
)

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="models/gemini-1.5-flash",
    temperature=0.3,
    google_api_key=gemini_api
)

# Set up LLM chain with prompt
qa_chain = LLMChain(llm=llm, prompt=rag_prompt)

# Get follow-up question from user
follow_up_question = input("Please enter your follow-up question: ")

# Invoke chain to get answer
response = qa_chain.invoke({
    "context": context,
    "question": follow_up_question
})

# Print Gemini's answer
print("\nGemini Answer:\n", response["text"])