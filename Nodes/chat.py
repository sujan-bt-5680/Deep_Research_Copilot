
from langgraph.store.base import BaseStore
from langchain_core.runnables import RunnableConfig


def chats(
    state: dict,
    config: RunnableConfig,
    *,
    store: BaseStore
):
    # 1. Get the current user query
    query = state.get("question", "")

    if not query:
        return {"user_memories": []}

    # 2. Get user ID from graph configuration
    configurable = config.get("configurable", {})
    user_id = configurable.get("user_id")

    if not user_id:
        raise ValueError(
            "user_id is missing from graph configuration."
        )

    # 3. Define the user's memory namespace
    namespace = ("user", user_id, "details")

    # 4. Search relevant long-term memories
    memories = store.search(
        namespace,
        query=query,
        limit=5
    )

    # 5. Extract memory text
    relevant_memories = []

    for item in memories:
        memory_data = item.value.get("data")

        if memory_data:
            relevant_memories.append(memory_data)

    # 6. Return memories to graph state
    return {
        "user_memories": relevant_memories
    }
