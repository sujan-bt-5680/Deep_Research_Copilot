from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
    BSHTMLLoader,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter


# Project document directory
DOCUMENTS_DIR = Path(__file__).parent / "documents"


# --------------------------------------------------
# 1. LOAD ALL DOCUMENTS
# --------------------------------------------------

def load_all_documents():

    documents = []

    for file_path in DOCUMENTS_DIR.rglob("*"):

        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()

        print(f"Loading: {file_path}")

        try:

            if extension == ".pdf":
                loader = PyPDFLoader(str(file_path))

            elif extension == ".docx":
                loader = Docx2txtLoader(str(file_path))

            elif extension in [".txt", ".md"]:
                loader = TextLoader(
                    str(file_path),
                    encoding="utf-8"
                )

            elif extension == ".csv":
                loader = CSVLoader(
                    str(file_path),
                    encoding="utf-8"
                )

            elif extension in [".html", ".htm"]:
                loader = BSHTMLLoader(
                    str(file_path),
                    open_encoding="utf-8"
                )

            else:
                print(f"Skipping unsupported file: {file_path}")
                continue

            loaded_docs = loader.load()

            # Add topic folder as metadata
            topic = file_path.parent.name

            for doc in loaded_docs:
                doc.metadata["topic"] = topic
                doc.metadata["file_type"] = extension.lstrip(".")

            documents.extend(loaded_docs)

        except Exception as e:
            print(f"Error loading {file_path}: {e}")

    return documents


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    return chunks


def ingest_documents():

    print("\nLoading documents...")

    documents = load_all_documents()

    print(f"\nTotal documents/pages/rows loaded: {len(documents)}")

    if not documents:
        print("No documents found!")
        return []

    print("\nSplitting documents...")

    chunks = split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    return chunks


