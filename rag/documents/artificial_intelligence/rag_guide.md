# RAG Guide for the Deep Research Copilot

A practical guide to building the Retrieval-Augmented Generation (RAG)
part of the project with Python, LangChain, Gemini, and ChromaDB.

## 1. What is RAG?

Retrieval-Augmented Generation (RAG) lets an LLM answer a question using
information retrieved from your own documents.

A normal LLM answers from its learned parameters and the context in the
prompt. A RAG application first searches a knowledge base, then gives
the relevant passages to the LLM as context.

**Basic flow**

``` text
Your question
    |
    v
Retriever searches the vector database
    |
    v
Relevant document chunks
    |
    v
LLM receives question + retrieved context
    |
    v
Grounded answer
```

RAG does not train or fine-tune the LLM. It retrieves relevant
information at question time.

## 2. The two phases of RAG

RAG has two separate workflows.

### Phase A: Document ingestion (run when adding or updating documents)

``` text
PDF / DOCX / TXT / Markdown / CSV / HTML
                    |
                    v
              Document loaders
                    |
                    v
               Text splitting
                    |
                    v
             Embedding model
                    |
                    v
                ChromaDB
```

Ingestion prepares your knowledge base. You usually run it when you add
new documents or update existing ones---not for every user question.

### Phase B: Retrieval and answer generation (run for each research task)

``` text
Research task
     |
     v
Embed the task
     |
     v
Search ChromaDB
     |
     v
Retrieve relevant chunks + metadata
     |
     v
Gemini generates a grounded research result
     |
     v
Return result to LangGraph state
```

## 3. Suggested project structure

``` text
deep_research_copilot/
|
├── rag/
│   ├── documents/
│   │   ├── pdf/
│   │   ├── docx/
│   │   ├── txt/
│   │   ├── markdown/
│   │   ├── csv/
│   │   └── html/
│   │
│   ├── ingestion.py
│   ├── vectorstore.py
│   └── retriever.py
│
├── nodes/
│   └── rag_research_node.py
│
├── graph/
│   └── state.py
│
├── .env
└── main.py
```

Keep original files inside `rag/documents/`. Keep the persistent
ChromaDB directory separate from the source documents.

## 4. What is a Document in LangChain?

A LangChain `Document` is a small object containing:

-   `page_content`: the actual text.
-   `metadata`: extra information describing where the text came from.

Example:

``` python
Document(
    page_content="Retrieval-Augmented Generation combines retrieval with generation...",
    metadata={
        "source": "rag_guide.md",
        "file_type": "markdown",
        "page": 1
    }
)
```

Metadata is important because later you may want to show the source
file, page number, or section used to support an answer.

## 5. Document loaders

A loader reads a file and converts its content into LangChain `Document`
objects.

  File type   Example loader     Extra package
  ----------- ------------------ -------------------------------------------
  PDF         `PyPDFLoader`      `pypdf`
  DOCX        `Docx2txtLoader`   `docx2txt`
  TXT         `TextLoader`       Usually included with LangChain Community
  Markdown    `TextLoader`       Usually included with LangChain Community
  CSV         `CSVLoader`        Usually included with LangChain Community
  HTML        `BSHTMLLoader`     `beautifulsoup4`

Install the packages you need:

``` powershell
uv add langchain langchain-community pypdf docx2txt beautifulsoup4
```

Loaders are format-specific. A PDF loader cannot be expected to read a
DOCX file. Your ingestion code should choose a loader based on the file
extension.

## 6. Text splitting (chunking)

A document may contain many pages. Sending the entire document to an LLM
for every question is inefficient and may exceed the model's context
limit.

A text splitter divides documents into smaller pieces called **chunks**.

Example:

``` python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

chunks = splitter.split_documents(documents)
```

-   `chunk_size=1000`: aims to keep each chunk around 1,000 characters.
-   `chunk_overlap=150`: repeats some text between neighboring chunks so
    context is less likely to be lost at a boundary.

These are starting values, not universal best settings. Tune them using
retrieval tests. For structured content such as tables, code, or
academic papers, consider structure-aware splitting.

## 7. Embeddings

An embedding model converts text into a list of numbers (a vector).

For example:

``` text
"RAG retrieves relevant information"
                |
                v
       Embedding model
                |
                v
       [0.12, -0.31, 0.08, ...]
```

Texts with similar meanings tend to have vectors that are close in the
embedding space.

At retrieval time, the user's research task is embedded using the same
embedding model. ChromaDB compares that query vector with stored
document vectors and finds relevant chunks.

**Important:** Use a compatible, consistent embedding model for both
indexing and querying. If you change embedding models, rebuild or
migrate the collection using the new model.

## 8. Vector database: ChromaDB

ChromaDB stores vectors alongside the original text and metadata.

A typical record conceptually contains:

``` text
ID: chunk-001
Text: "RAG combines retrieval and generation..."
Embedding: [0.12, -0.31, 0.08, ...]
Metadata:
    source: ai_research.docx
    file_type: docx
```

The vector is used for similarity search. The original text is what you
pass to the LLM. Metadata helps identify and cite the source.

Use a persistent directory so the knowledge base remains available after
your Python process exits.

## 9. Retrieval

Retrieval searches the vector database for chunks relevant to a query.

Conceptual example:

``` python
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)

documents = retriever.invoke(
    "How is RAG used in financial research?"
)
```

`k=4` asks for four relevant chunks. It is a starting point; the best
value depends on your documents and task.

A good retriever should return passages that directly help answer the
task---not merely passages containing the same keywords.

Later improvements can include:

-   Metadata filtering (for example, search only finance documents).
-   Hybrid search (vector similarity plus keyword/BM25 search).
-   Reranking retrieved chunks.
-   Similarity thresholds.
-   Deduplication and source diversity.

Add these only after basic retrieval works and you can evaluate its
results.

## 10. RAG research node in LangGraph

In the Deep Research Copilot, the coordinator creates specialist tasks.
The router uses `Send` to pass a specific task to the RAG worker.

A worker invocation receives a payload similar to:

``` python
{
    "question": "How is AI changing financial services?",
    "task": "Find evidence about AI fraud detection in banking."
}
```

The RAG node retrieves knowledge relevant to that assigned task.

Illustrative node:

``` python
def rag_research_node(state):
    question = state["question"]
    task = state["task"]

    retrieved_docs = retriever.invoke(task)

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    prompt = f"""
    You are an internal Knowledge Base Research Specialist.

    Original research question:
    {question}

    Your assigned task:
    {task}

    Retrieved knowledge:
    {context}

    Instructions:
    - Use the retrieved knowledge as evidence.
    - Do not invent facts or sources.
    - If the context does not answer the task, say so.
    - Identify the source documents where possible.
    - Keep the result focused on the assigned task.
    """

    response = llm.invoke(prompt)

    return {
        "rag_results": [
            {
                "task": task,
                "research": response.content,
                "sources": [
                    doc.metadata for doc in retrieved_docs
                ]
            }
        ]
    }
```

This is an illustrative starting point. It assumes `retriever` and `llm`
have already been initialized elsewhere.

If your graph state declares:

``` python
from typing import Annotated
import operator

rag_results: Annotated[list, operator.add]
```

then each parallel worker should return a list containing its result.
The reducer combines results from multiple worker invocations.

## 11. Source-grounded answers and citations

Do not discard source metadata during ingestion or retrieval.

For each retrieved chunk, preserve useful fields such as:

-   `source`: original filename or URL.
-   `page`: page number, when available.
-   `file_type`: PDF, DOCX, Markdown, etc.
-   `chunk_id`: stable identifier for the chunk.
-   `section`: heading or section, when available.

The LLM's answer is not itself proof that a claim is supported. A later
citation-auditing step should check whether each important claim is
supported by the retrieved source material.

For web research, preserve the original URLs separately. Do not treat an
LLM-generated URL as a verified source.

## 12. Common mistakes

1.  **Indexing the same documents repeatedly:** this can create
    duplicate chunks. Use stable IDs and an update strategy.
2.  **Changing embedding models without rebuilding:** stored vectors and
    query vectors may no longer be compatible.
3.  **Using huge chunks:** retrieval may return too much unrelated
    content.
4.  **Using tiny chunks:** important context may be split apart.
5.  **Dropping metadata:** source attribution and citation auditing
    become difficult.
6.  **Assuming retrieval guarantees truth:** retrieved passages can be
    incomplete, outdated, or irrelevant.
7.  **Running ingestion for every question:** ingestion and query-time
    retrieval are separate processes.
8.  **Starting with too many advanced techniques:** first test a small,
    understandable knowledge base.

## 13. Recommended implementation order

Build and test one layer at a time:

-   [ ] Create the `rag/documents/` folders.
-   [ ] Add a few sample PDF, DOCX, TXT, and Markdown files.
-   [ ] Implement `ingestion.py` to load files and preserve metadata.
-   [ ] Print and inspect the loaded documents.
-   [ ] Implement chunking and inspect several chunks.
-   [ ] Configure an embedding model.
-   [ ] Store chunks in a persistent ChromaDB collection.
-   [ ] Query ChromaDB and inspect the retrieved text and metadata.
-   [ ] Implement `rag_research_node.py`.
-   [ ] Connect the node to the LangGraph router.
-   [ ] Test whether answers are actually supported by retrieved
    sources.

**Recommended first milestone:** successfully load a few files, split
them, store them in ChromaDB, and retrieve relevant passages for a test
question. Do not add the full multi-agent workflow until this basic RAG
path works.

## 14. Further reading

-   LangChain documentation: https://python.langchain.com/docs/
-   Chroma documentation: https://docs.trychroma.com/
-   LangGraph documentation:
    https://docs.langchain.com/oss/python/langgraph/overview
-   PyPDF documentation: https://pypdf.readthedocs.io/
