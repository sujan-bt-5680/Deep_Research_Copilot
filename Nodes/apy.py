
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel
from typing import Optional
from uuid import uuid4
import json

from langgraph.types import Command

from Nodes.ok import build_graph


# ==========================================
# 1. INITIALIZE FASTAPI AND LANGGRAPH
# ==========================================

app = FastAPI(
    title="Deep Research Copilot API"
)

# Build graph only once
graph = build_graph()


# ==========================================
# 2. CORS CONFIGURATION
# ==========================================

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


# ==========================================
# 3. REQUEST MODELS
# ==========================================

class ResearchRequest(BaseModel):

    question: str


class ReviewRequest(BaseModel):

    thread_id: str

    approved: bool

    feedback: Optional[str] = None


# ==========================================
# 4. SSE HELPER
# ==========================================

def send_event(data: dict):

    return (
        f"data: {json.dumps(data, default=str)}\n\n"
    )


# ==========================================
# 5. STREAMING HELPER
# ==========================================

def stream_graph_events(graph_input, config, thread_id):

    try:

        # Stream node-level graph updates

        for chunk in graph.stream(
            graph_input,
            config=config,
            stream_mode="updates"
        ):

            for node_name, update in chunk.items():

                # Interrupts are handled separately below
                if node_name == "__interrupt__":
                    continue

                message = node_name.replace(
                    "_", " "
                ).title()

                yield send_event({

                    "type": "progress",

                    "node": node_name,

                    "message": f"{message} completed"

                })

        # ======================================
        # GET LATEST GRAPH STATE
        # ======================================

        snapshot = graph.get_state(config)

        state = snapshot.values

        # ======================================
        # CHECK HUMAN INTERRUPT
        # ======================================

        interrupts = []

        for task in snapshot.tasks:

            for interrupt in task.interrupts:

                interrupts.append(interrupt.value)

        if interrupts:

            yield send_event({

                "type": "review",

                "status": "waiting_for_human_review",

                "thread_id": thread_id,

                "review": interrupts[0]

            })

            return

        # ======================================
        # PREPARE FINAL REPORT
        # ======================================

        result = {

            "question": state.get("question"),

            "final_report": state.get("final_report"),

            "structured_report": state.get("structured_report"),

            "citation_sources": state.get("citation_sources"),

            "citation_valid": state.get("citation_valid"),

            "evidence_score": state.get("evidence_score")

        }

        # ======================================
        # COMPLETED EVENT
        # ======================================

        yield send_event({

            "type": "completed",

            "status": "completed",

            "thread_id": thread_id,

            "result": result

        })

    except Exception as error:

        yield send_event({

            "type": "error",

            "message": str(error)

        })


# ==========================================
# 6. START RESEARCH STREAM
# ==========================================

@app.post("/research/stream")
def research_stream(request: ResearchRequest):

    # Initial LangGraph state

    initial_state = {

        "question": request.question,

        "research_plan": [],

        "research_tasks": [],

        "web_results": [],

        "rag_results": [],

        "evidence": [],

        "retry_count": 0

    }

    # Create a new thread for every research request

    thread_id = str(uuid4())

    config = {

        "configurable": {

            "thread_id": thread_id

        },

        "recursion_limit": 50

    }

    return StreamingResponse(

        stream_graph_events(
            initial_state,
            config,
            thread_id
        ),

        media_type="text/event-stream",

        headers={

            "Cache-Control": "no-cache",

            "X-Accel-Buffering": "no"

        }

    )


# ==========================================
# 7. RESUME HUMAN REVIEW STREAM
# ==========================================

@app.post("/review/stream")
def review_stream(request: ReviewRequest):

    # Reuse the original research thread

    config = {

        "configurable": {

            "thread_id": request.thread_id

        },

        "recursion_limit": 50

    }

    # Resume LangGraph interrupt

    command = Command(

        resume={

            "approved": request.approved,

            "feedback": request.feedback

        }

    )

    return StreamingResponse(

        stream_graph_events(

            command,

            config,

            request.thread_id

        ),

        media_type="text/event-stream",

        headers={

            "Cache-Control": "no-cache",

            "X-Accel-Buffering": "no"

        }

    )


# ==========================================
# 8. ROOT ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {

        "message": "Deep Research Copilot API is running"

    }
