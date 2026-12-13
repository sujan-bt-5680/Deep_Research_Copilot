## Architecture

Deep Research Copilot uses a **conditional multi-agent architecture** orchestrated by LangGraph.

Instead of processing every query through the same workflow, the system first routes incoming questions based on their complexity.

### 1. Query Routing

The Query Router analyzes the incoming question and determines the appropriate execution path.

It supports two primary paths:

**Path A: Simple Questions — Direct Answer**

For straightforward questions, the Query Router directs the request to the Direct Answer Node.

- Avoids unnecessary multi-agent orchestration.
- Generates a response directly using an LLM.
- Reduces unnecessary research operations and workflow complexity.

**Path B: Complex Questions — Multi-Agent Research**

For complex questions requiring investigation, the Query Router sends the request to the Coordinator Agent.

The Coordinator Agent analyzes the question, develops a research plan, and delegates research tasks to specialized agents.

### 2. Multi-Agent Research Workflow

Once a complex question reaches the Coordinator Agent, the research workflow proceeds through the following stages:

1. **Coordinator Agent:** Understands the research question, creates a research plan, and delegates tasks.
2. **Web Research Agent:** Searches external sources for relevant information.
3. **RAG Research Agent:** Retrieves relevant information from the local knowledge base.
4. **Result Collector:** Collects and combines research findings and supporting evidence.
5. **Evidence Grader:** Evaluates the quality and sufficiency of collected evidence.
6. **Conditional Research Router:** Determines whether additional research is required or whether the system can proceed.
7. **Synthesis Agent:** Generates a structured research report based on collected evidence.
8. **Citation Auditor:** Checks citation validity and source support.
9. **Human-in-the-Loop Review:** Enables human feedback, approval, and review before finalization.

### 3. Conditional Execution

The graph uses conditional edges and routing logic to control execution.

Depending on the question complexity, evidence quality, and review decisions, the workflow can take different paths instead of following a fixed sequence.

### Architecture Flow

```text
              User Question
                    |
                    v
               Query Router
                    |
           +--------+--------+
           |                 |
       Simple Query      Complex Query
           |                 |
           v                 v
    Direct Answer       Coordinator
         Node                |
           |          +------+------+
           |          |             |
           |          v             v
           |      Web Research   RAG Research
           |          |             |
           |          +------+------+
           |                 |
           |                 v
           |          Result Collector
           |                 |
           |                 v
           |          Evidence Grader
           |                 |
           |          Conditional Router
           |                 |
           |          Sufficient?
           |           /       \\
           |         No         Yes
           |         |           |
           |    More Research   v
           |              Synthesis Agent
           |                     |
           |                     v
           |              Citation Auditor
           |                     |
           |                     v
           |              Human Review
           |                     |
           +----------+----------+
                      |
                      v
                 Final Output
```

