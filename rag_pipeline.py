# rag_pipeline.py

from langchain_community.document_loaders import WebBaseLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from pinecone import Pinecone
from dotenv import load_dotenv
import os

# Load API keys from .env
load_dotenv()
huggingface_api = os.getenv('api')
pinecone_api = os.getenv('pinecone_api')
gemini_api = os.getenv('gemini_api')

# Global retriever
retriever = None


def load_url_to_pinecone(url: str):
    """
    Load a website, chunk content, embed it, and store in Pinecone
    """
    global retriever

    # Load website
    user_agent = os.getenv("USER_AGENT", "Mozilla/5.0")
    loader = WebBaseLoader(
        url,
        requests_kwargs={
            "timeout": 30,
            "headers": {"User-Agent": user_agent}
        }
    )
    documents = loader.load()
    if not documents:
        raise ValueError("❌ No content could be loaded from the website.")

    # Initialize embeddings
    embedding_model = HuggingFaceEndpointEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        huggingfacehub_api_token=huggingface_api
    )

    # Semantic chunking
    splitter = SemanticChunker(
        embeddings=embedding_model,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=0.95
    )
    splits = splitter.split_documents(documents)

    # Pinecone setup
    os.environ["PINECONE_API_KEY"] = pinecone_api
    pc = Pinecone(api_key=pinecone_api)
    index_name = "simple-rag-index"

    # Rebuild index to avoid duplicates
    if index_name in pc.list_indexes().names():
        pc.delete_index(index_name)
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec={"serverless": {"cloud": "aws", "region": "us-east-1"}}
    )

    # Store splits in Pinecone
    vectorstore = PineconeVectorStore.from_documents(
        documents=splits,
        embedding=embedding_model,
        index_name=index_name,
        namespace="simple-rag-namespace"
    )

    # Create retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 15, "namespace": "simple-rag-namespace"}
    )


def get_answer_from_question(question: str) -> str:
    """
    Use Gemini to answer question based on documents retrieved
    """
    global retriever
    if not retriever:
        return "❌ Please load a website first using the 'Execute' button."

    # Get relevant docs
    results = retriever.invoke(question)
    if not results:
        return "I don't know based on the transcript."

    # Join context
    context = "\n\n".join(doc.page_content for doc in results if doc.page_content.strip())

    # Prompt template
    rag_prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are an expert assistant answering questions based on a document transcript.

STRICT RULES:
- ONLY use the provided context to answer. Do NOT guess or use external knowledge.
- If the answer is not in the context, say: "I don't know based on the transcript."
- Provide a detailed, clear, and structured response.

Transcript Context:
--------------------
{context}
--------------------

User Question:
{question}

Your Detailed Answer:
"""
    )

    # LLM setup
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.3,
        google_api_key=gemini_api,
        timeout=30
    )

    # Chain execution
    chain = rag_prompt | llm
    response = chain.invoke({
        "context": context,
        "question": question
    })

    # Fix AIMessage error
    if hasattr(response, "content"):
        return response.content.strip()
    return str(response).strip()
