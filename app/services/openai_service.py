import os
from dotenv import load_dotenv
import chromadb
from openai import AzureOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter


load_dotenv()

# Models
EMBEDDING_MODEL = os.getenv("AZURE_OPENAI_EMBEDDING", "text-embedding-3-small")
CHAT_MODEL = os.getenv("AZURE_OPENAI_DEPLOYMENT")
AZURE_OPENAI_ENDPOINT_Testing=os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_KEY=os.getenv("AZURE_OPENAI_KEY")

print("chat model:", CHAT_MODEL )
print("chat model:",AZURE_OPENAI_ENDPOINT_Testing )
print("AZURE_OPENAI_API_KEY",AZURE_OPENAI_KEY)



client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_KEY"),
    api_version="2024-02-01",   
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
)

chroma_client = chromadb.PersistentClient(path="data/chroma")
collection = chroma_client.get_or_create_collection("docs")


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50):
    """Split text into smaller chunks for embeddings."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_text(text)


def create_embedding(text: str) -> list:
    """Generate embedding for a single piece of text."""
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return response.data[0].embedding


def store_document(doc_id: str, text: str):
    """Create embeddings for document chunks and store in Chroma."""
    chunks = chunk_text(text)
    for i, chunk in enumerate(chunks):
        embedding = create_embedding(chunk)
        collection.add(
            ids=[f"{doc_id}_chunk_{i}"],
            embeddings=[embedding],
            documents=[chunk],
            metadatas=[{"doc_id": doc_id}],
        )

def ask_openai(question: str, context: str = "") -> str:
    """
    Call GPT with optional context.
    (Better used after retrieving embeddings from Chroma.)
    """
    try:
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on context."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
            ],
            temperature=0.3,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error calling OpenAI API: {e}"


def query_document(question: str, top_k: int = 3) -> str:
    """
    Retrieve top-k chunks from Chroma using embeddings,
    then call GPT with those chunks as context.
    """
    try:
        # Step 1: Embed the query
        query_emb = create_embedding(question)

        # Step 2: Search in Chroma
        results = collection.query(
            query_embeddings=[query_emb],
            n_results=top_k,
        )

        # Step 3: Build context
        retrieved_chunks = results["documents"][0] if results["documents"] else []
        context = "\n".join(retrieved_chunks)

        # Step 4: Call GPT with context
        return ask_openai(question, context)

    except Exception as e:
        return f"Error querying document: {e}"
