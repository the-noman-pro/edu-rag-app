"""Supervisor node — routes the question to the correct agent (education or math)."""

from langchain_core.runnables import RunnableLambda

from infrastructure.llm.chains import supervisor_chain


def _supervise(state: dict) -> dict:
    """Classify the question as 'education' or 'math'."""
    return {"agent": supervisor_chain.invoke({"question": state["question"]})}


supervisor_node = RunnableLambda(_supervise)
