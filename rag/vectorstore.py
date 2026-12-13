from pathlib import Path
import hashlib

from langchain_chroma import Chroma

from rag.ingestion import ingest_documents
from rag.embedding import embeddings


# ChromaDB configuration
CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "deep_research_knowledge"


def create_vectorstore():

    # Step 1: Load and split all documents
    print("Loading documents...")

    chunks = ingest_documents()

    if not chunks:
        print("No document chunks found!")
        return None

    print(f"Total chunks: {len(chunks)}")

    # Step 2: Connect to or create ChromaDB
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    # Step 3: Generate stable IDs for chunks
    ids = []

    for index, chunk in enumerate(chunks):

        unique_text = (
            f"{chunk.metadata.get('source', '')}|"
            f"{chunk.metadata.get('page', '')}|"
            f"{index}|"
            f"{chunk.page_content}"
        )

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    # Step 4: Store chunks and generate embeddings
    vectorstore.add_documents(
        documents=chunks,
        ids=ids
    )

    print("\nDocuments stored successfully!")
    print("ChromaDB location:", CHROMA_DIR)
    print("Total records in database:", vectorstore._collection.count())

    return vectorstore


# Step 2: Create retriever

def get_retriever(k=4):

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )

    return retriever


def retrieve_documents(query, k=4):

    retriever = get_retriever(k)
    documents = retriever.invoke(query)

    return documents
