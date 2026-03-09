"""workflow package — exports the compiled LangGraph application.

The graph is built lazily to prevent import-time side effects
(env validation, DB connections) from breaking test collection.
"""

app = None

def get_app():
    """Return the compiled graph, building it on first call."""
    global app
    if app is None:
        from workflow.graph import build_graph
        app = build_graph()
    return app
