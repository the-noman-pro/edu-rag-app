"""Router node — decides if a question needs Wikipedia search or can use memory."""

from langchain_core.runnables import RunnableLambda

from infrastructure.llm.chains import router_chain


def _route(state: dict) -> dict:
    """Classify the question as 'search' or 'memory'."""
    return {"route": router_chain.invoke({"question": state["question"]})}


router_node = RunnableLambda(_route)
