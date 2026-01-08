from pathlib import Path
from typing import Dict, List, Optional

from .reader import collect_texts, search_for_text_in_dir
from .pipeline import summarize_texts_with_llm


class MissingLangGraphError(RuntimeError):
    pass


def node_find_matching_files(query: str, base_dir: Path) -> List[Path]:
    """LangGraph-compatible node: returns list of Paths matching the query."""
    return search_for_text_in_dir(query, base_dir)


def node_collect_texts_from_paths(paths: List[Path]) -> Dict[str, str]:
    """LangGraph-compatible node: reads text for the provided paths."""
    out = {}
    for p in paths:
        texts = collect_texts(p.parent, extensions=None)
        # prefer exact match
        if p in texts:
            out[str(p)] = texts[p]
        else:
            # attempt to read directly
            extracted = collect_texts(p.parent)
            if str(p) in {str(k) for k in extracted}:
                out[str(p)] = extracted[p]
            else:
                # fallback: try to read by filename
                # attempt to find by name
                for k, v in extracted.items():
                    if k.name == p.name:
                        out[str(k)] = v
    return out


def node_summarize_texts(texts_map: Dict[str, str], llm=None) -> Optional[str]:
    """LangGraph-compatible node: summarize map of path->text and return final summary string."""
    if not texts_map:
        return None
    texts = list(texts_map.values())
    return summarize_texts_with_llm(texts, llm=llm)


def node_answer_questions(query: str, base_dir: Path, questions: List[str], llm=None):
    """LangGraph-compatible node: answer questions for a query/base_dir."""
    from .pipeline import answer_questions_for_query

    return answer_questions_for_query(query, base_dir, questions, llm=llm)





# Lightweight sequential runner to demonstrate graph behaviour without langgraph
def run_sequential_graph(query: str, base_dir: Path, llm=None) -> Optional[str]:
    """Execute the simple pipeline: find files matching query -> collect texts -> summarize."""
    files = node_find_matching_files(query, base_dir)
    if not files:
        # fallback to all files
        all_texts = collect_texts(base_dir)
        if not all_texts:
            return None
        texts_map = {str(k): v for k, v in all_texts.items()}
    else:
        texts_map = node_collect_texts_from_paths(files)
    return node_summarize_texts(texts_map, llm=llm)


def build_langgraph_graph(example_name: str = "adjugation_example"):
    """Attempt to build a LangGraph graph using the project's nodes.

    This function will try to import `langgraph` and create a graph that wires
    the three nodes together. If LangGraph isn't installed or the API differs,
    this will raise a helpful error and the lightweight runner can still be used.
    """
    try:
        import langgraph
    except Exception as e:  # pragma: no cover - optional dependency
        raise MissingLangGraphError(
            "LangGraph is not installed or could not be imported. Install it with `poetry add langgraph` and refer to README for an example." 
        ) from e

    # Note: LangGraph APIs may be different between versions. We do a best-effort
    # integration: attempt to construct a simple graph using common names.
    Graph = getattr(langgraph, "Graph", None)
    if Graph is None:
        raise MissingLangGraphError(
            "LangGraph API changed or 'Graph' class not found. Please consult LangGraph docs for constructing a graph with Python function nodes."
        )

    g = Graph(name=example_name)

    # Try to add python function nodes
    try:
        # Many LangGraph versions provide a way to wrap Python callables
        # into nodes, here we attempt to use a generic 'python' node creator.
        add_fn_node = getattr(langgraph, "python_node", None) or getattr(langgraph, "FunctionNode", None)
        if add_fn_node is None:
            raise AttributeError("no python node factory")

        find_node = add_fn_node(node_find_matching_files, name="find_files")
        collect_node = add_fn_node(node_collect_texts_from_paths, name="collect_texts")
        summarize_node = add_fn_node(node_summarize_texts, name="summarize")

        # Wire them together: find -> collect -> summarize
        g.add_node(find_node)
        g.add_node(collect_node)
        g.add_node(summarize_node)

        g.add_edge(find_node, collect_node)
        g.add_edge(collect_node, summarize_node)

        return g
    except Exception as e:  # pragma: no cover - optional integration
        raise MissingLangGraphError(
            "Failed to construct a LangGraph graph programmatically. Please check LangGraph version and consult docs."
        ) from e
