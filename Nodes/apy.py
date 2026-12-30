
import os
import traceback
from uuid import uuid4
from typing import Optional
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from langgraph.types import Command

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from langchain_openai import OpenAIEmbeddings

from Nodes.ok import build_graph


load_dotenv()


# =====================================
# CONFIGURATION
# =====================================

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing from .env")

# Development user ID
DEFAULT_USER_ID = "user_1"

embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

graph = None
pool = None


# =====================================
# POSTGRESQL + LANGGRAPH LIFESPAN
# =====================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    global graph, pool

    pool = ConnectionPool(
        conninfo=DATABASE_URL,
        min_size=1,
        max_size=10,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row
        },
        open=False
    )

    try:

        pool.open(wait=True)

        # PostgreSQL checkpoint persistence
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()

        # PostgreSQL long-term memory storage
        store = PostgresStore(
            pool,
            index={
                "embed": embeddings,
                "dims": 1536,
                "fields": ["data"]
            }
        )

        store.setup()

        # Compile graph with both persistence systems
        graph = build_graph(
            checkpointer=checkpointer,
            store=store
        )

        print("PostgreSQL connected successfully!")
        print("LangGraph checkpointer initialized!")
        print("LangGraph long-term memory store initialized!")

        yield

    finally:

        pool.close()
        graph = None

        print("PostgreSQL connection pool closed!")


# =====================================
# FASTAPI INITIALIZATION
# =====================================

app = FastAPI(
    title="Deep Research Copilot API",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =====================================
# REQUEST MODELS
# =====================================

class ResearchRequest(BaseModel):
    question: str
    user_id: str = DEFAULT_USER_ID


class ReviewRequest(BaseModel):
    thread_id: str
    approved: bool
    feedback: Optional[str] = None
    user_id: str = DEFAULT_USER_ID


class ChatRequest(BaseModel):
    thread_id: str
    message: str
    user_id: str = DEFAULT_USER_ID


# =====================================
# GRAPH CONFIGURATION HELPER
# =====================================

def get_graph_config(thread_id: str, user_id: str):

    return {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id
        },
        "recursion_limit": 50
    }


def get_graph():

    if graph is None:
        raise HTTPException(
            status_code=503,
            detail="Graph is not initialized"
        )

    return graph


# =====================================
# GRAPH EXECUTION HELPER
# =====================================

def run_graph_workflow(graph_input, config, thread_id):

    current_graph = get_graph()

    try:

        print("\n========== GRAPH STARTED ==========", flush=True)

        # Execute graph
        current_graph.invoke(
            graph_input,
            config=config
        )

        print(
            "\n========== GRAPH EXECUTION FINISHED ==========",
            flush=True
        )

        # Retrieve latest state
        snapshot = current_graph.get_state(config)

        state = snapshot.values or {}

        # Check pending human review
        interrupts = []

        for task in snapshot.tasks:

            for interrupt in task.interrupts:
                interrupts.append(interrupt.value)

        if interrupts:

            print("Human review is required.", flush=True)

            return {
                "status": "review",
                "thread_id": thread_id,
                "review": interrupts[0]
            }

        # Prepare final result
        result = {
            "question": state.get("question"),
            "final_report": state.get("final_report"),
            "structured_report": state.get("structured_report"),
            "citation_sources": state.get("citation_sources"),
            "citation_valid": state.get("citation_valid"),
            "evidence_score": state.get("evidence_score")
        }

        # Save AI response to message history
        final_report = state.get("final_report")

        if final_report:

            current_graph.update_state(
                config,
                {
                    "messages": [
                        AIMessage(content=final_report)
                    ]
                }
            )

        return {
            "status": "completed",
            "thread_id": thread_id,
            "result": result
        }
         
    except HTTPException:
        raise

    except Exception as error:

        print(
            "\n========== GRAPH EXECUTION ERROR ==========",
            flush=True
        )

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# =====================================
# 1. START RESEARCH
# =====================================

@app.post("/research")
def research(request: ResearchRequest):

    current_graph = get_graph()

    initial_state = {

        "question": request.question,

        "messages": [
            HumanMessage(content=request.question)
        ],

        "research_plan": [],
        "research_tasks": [],
        "web_results": [],
        "rag_results": [],
        "evidence": [],
        "retry_count": 0
    }

    thread_id = str(uuid4())

    config = get_graph_config(
        thread_id=thread_id,
        user_id=request.user_id
    )

    return run_graph_workflow(
        initial_state,
        config,
        thread_id
    )


# =====================================
# 2. HUMAN REVIEW
# =====================================

@app.post("/review")
def review(request: ReviewRequest):

    current_graph = get_graph()

    config = get_graph_config(
        thread_id=request.thread_id,
        user_id=request.user_id
    )

    command = Command(
        resume={
            "approved": request.approved,
            "feedback": request.feedback
        }
    )

    return run_graph_workflow(
        command,
        config,
        request.thread_id
    )


# =====================================
# 3. CONTINUE CONVERSATION
# =====================================

@app.post("/chat")
def chat(request: ChatRequest):

    current_graph = get_graph()

    config = get_graph_config(
        thread_id=request.thread_id,
        user_id=request.user_id
    )

    # Retrieve previous conversation
    snapshot = current_graph.get_state(config)

    if not snapshot.values:
        raise HTTPException(
            status_code=404,
            detail="Research conversation not found."
        )

    # Prevent chat during pending human review
    if any(task.interrupts for task in snapshot.tasks):

        raise HTTPException(
            status_code=409,
            detail="Complete human review first."
        )

    # Execute the graph with the follow-up message
    current_graph.invoke(
        {
            "question": request.message,
            "messages": [
                HumanMessage(content=request.message)
            ]
        },
        config=config
    )

    # Retrieve updated state
    updated_state = current_graph.get_state(config).values or {}

    messages = updated_state.get("messages", [])

    # Find latest AI response
    answer = None

    for message in reversed(messages):

        if isinstance(message, AIMessage):

            answer = message.content
            break

    return {
        "status": "completed",
        "thread_id": request.thread_id,
        "answer": answer
    }


# =====================================
# 4. GET ALL CONVERSATIONS
# =====================================


@app.get("/conversations")
def get_all_conversations(user_id: str = DEFAULT_USER_ID):

    current_graph = get_graph()

    try:

        # Retrieve all saved thread IDs
        with pool.connection() as conn:

            with conn.cursor() as cur:

                cur.execute(
                    """
                    SELECT DISTINCT thread_id
                    FROM checkpoints
                    WHERE checkpoint_ns = ''
                    ORDER BY thread_id DESC
                    """
                )

                rows = cur.fetchall()

        conversations = []

        for row in rows:

            thread_id = row["thread_id"]

            config = get_graph_config(
                thread_id=thread_id,
                user_id=user_id
            )

            # Retrieve latest saved state
            snapshot = current_graph.get_state(config)

            if not snapshot.values:
                continue

            state = snapshot.values

            messages = state.get("messages", [])

            # Original research question
            question = state.get(
                "conversation_title",
                state.get("question", "New conversation")
            )

            conversations.append({
                "thread_id": thread_id,
                "question": question,
                "message_count": len(messages)
            })

        return {
            "user_id": user_id,
            "conversations": conversations
        }

    except HTTPException:
        raise

    except Exception as error:

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )



# =====================================
# 5. GET ONE CONVERSATION HISTORY
# =====================================

@app.get("/conversations/{thread_id}")
def get_conversation_history(
    thread_id: str,
    user_id: str = DEFAULT_USER_ID
):

    current_graph = get_graph()

    try:

        config = get_graph_config(
            thread_id=thread_id,
            user_id=user_id
        )

        snapshot = current_graph.get_state(config)

        if not snapshot.values:

            raise HTTPException(
                status_code=404,
                detail="Conversation not found"
            )

        state = snapshot.values

        messages = state.get("messages", [])

        return {
            "thread_id": thread_id,
            "messages": [
                {
                    "role": message.type,
                    "content": message.content
                }
                for message in messages
            ]
        }

    except HTTPException:
        raise

    except Exception:

        traceback.print_exc()
        raise
