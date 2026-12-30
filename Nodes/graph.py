from Nodes.ok import build_graph
graph = build_graph()
if __name__ == "__main__":

    question = "hello what up man?"

    initial_state = {
        "question": question,
        "research_plan": [],
        "research_tasks": [],
        "web_results": [],
        "rag_results": [],
        "evidence": [],
        "retry_count": 0
    }

    config = {
        "configurable": {
            "thread_id": "test-001"
        }
    }

    result = graph.invoke(
        initial_state,
        config=config,
        recursion_limit=50
    )


    print(result["messages"])
    print(result["messages"][0])
    print(result["messages"][0].content)
    print(result["messages"][-1].content)