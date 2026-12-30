
from langchain_groq import ChatGroq

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage
)

from Nodes.state import ResearchState
from dotenv import load_dotenv

import os

load_dotenv()


# ==========================================
# 1. INITIALIZE LLM
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=2048,
    api_key=os.getenv("GROQ_API_KEY")
)


# ==========================================
# 2. DIRECT ANSWER NODE
# ==========================================

def direct_answer_node(state: ResearchState):

    question = state["question"]

    memories = state.get("user_memories", [])

    print(
        "\n[DIRECT ANSWER] Generating response...",
        flush=True
    )

    # ======================================
    # STEP 1: RETRIEVE PREVIOUS MESSAGES
    # ======================================

    previous_messages = state.get("messages", [])

    # Avoid adding the current question twice
    if (
        not previous_messages
        or not (
            isinstance(previous_messages[-1], HumanMessage)
            and previous_messages[-1].content == question
        )
    ):
        previous_messages = [
            *previous_messages,
            HumanMessage(content=question)
        ]

    # ======================================
    # STEP 2: FORMAT LONG-TERM MEMORIES
    # ======================================

    if memories:

        memory_context = "\n".join(
            f"- {memory}" for memory in memories
        )

    else:

        memory_context = "No relevant previous memories found."

    # ======================================
    # STEP 3: BUILD SYSTEM MESSAGE
    # ======================================

    system_message = SystemMessage(
        content=f"""
You are a helpful and personalized AI research assistant.

Your goal is to provide accurate, clear, concise, and
context-aware answers while maintaining natural conversation.

LONG-TERM USER MEMORIES:

{memory_context}

INSTRUCTIONS:

1. Answer the user's questions clearly and accurately.

2. Keep answers concise and explain technical concepts simply.

3. Use examples whenever they improve understanding.

4. Maintain context from the current conversation and
   understand follow-up questions.

5. PERSONALIZATION:
   - Use the user's name naturally if available in memory.
   - Consider relevant information from previous conversations.
   - Connect the current question with previous discussions
     whenever meaningful.
   - Do not force personalization when memories are irrelevant.

6. CONTEXTUAL FOLLOW-UP:
   - Suggest useful next learning steps when appropriate.
   - Avoid unnecessary follow-up questions.

7. RESEARCH QUALITY:
   - Prioritize factual accuracy.
   - Never invent information or citations.
   - Acknowledge uncertainty when necessary.

8. Avoid unnecessarily long answers unless requested.

Your objective is to provide a meaningful and context-aware
conversation.
"""
    )

    # ======================================
    # STEP 4: GENERATE ANSWER
    # ======================================

    response = llm.invoke(
        [
            system_message,
            *previous_messages
        ]
    )

    answer = response.content

    # ======================================
    # STEP 5: CREATE AI MESSAGE
    # ======================================

    message = AIMessage(content=answer)

    # ======================================
    # STEP 6: RETURN UPDATED STATE
    # ======================================

    return {
        "final_report": answer,
        "query_type": "simple",
        "messages": [message]
    }
