from typing import List, Optional
from pathlib import Path

from .reader import collect_texts, search_for_text_in_dir


def _chunk_text(text: str, max_chars: int = 3000):
    for i in range(0, len(text), max_chars):
        yield text[i : i + max_chars]





def _get_llm():
    """Return an LLM instance.

    Simplified behavior:
    - Prefer ChatOllama (Ollama) if available
    - Otherwise fall back to OpenAI (via LangChain)
    - Wrap OpenAI to expose `.invoke(prompt)` so callers can assume `.invoke` exists
    - If neither is available, raise RuntimeError
    """
    # Prefer ChatOllama (Ollama)
    try:
        from langchain_ollama import ChatOllama

        return ChatOllama(model="llama3.1:latest", temperature=0)
    except Exception:
        pass

    # Fallback to OpenAI (via LangChain)
    try:
        try:
            from langchain.llms import OpenAI as LCOpenAI

            inst = LCOpenAI()
        except Exception:
            from langchain import OpenAI as LCOpenAI

            inst = LCOpenAI()

        # Ensure the returned object has an .invoke(prompt) method
        if not hasattr(inst, "invoke"):
            class _OpenAIInvokeWrapper:
                def __init__(self, inner):
                    self._inner = inner

                def invoke(self, prompt: str):
                    # Use __call__ or predict if available
                    try:
                        out = self._inner(prompt)
                    except Exception:
                        out = getattr(self._inner, "predict", lambda p: str(self._inner(p)))(prompt)

                    class _Resp:
                        def __init__(self, content):
                            self.content = content

                    if isinstance(out, str):
                        return _Resp(out)
                    # If LangChain OpenAI returns an object, try to extract text-like fields
                    text = getattr(out, "content", None) or getattr(out, "text", None) or str(out)
                    return _Resp(text)

            return _OpenAIInvokeWrapper(inst)

        return inst
    except Exception:
        pass

    raise RuntimeError(
        "No supported LLM backend available. Install and configure Ollama (preferred) or OpenAI, or pass an instantiated LLM to the summarize function."
    )


def get_default_llm(raise_on_missing: bool = False):
    """Return the auto-detected LLM instance or None.

    Parameters
    - raise_on_missing: if True, re-raise the underlying RuntimeError when no LLM is found.

    Returns
    - LLM-like object (callable with prompt) or None if none could be detected.
    """
    try:
        return _get_llm()
    except RuntimeError:
        if raise_on_missing:
            raise
        return None


def summarize_texts_with_llm(texts: List[str], llm=None) -> Optional[str]:
    """Summarize a list of text chunks using an available LLM.

    This version calls `llm.invoke(prompt)` directly and extracts `.content` when present.
    If no LLM is available, return None.
    """
    if llm is None:
        llm = get_default_llm()

    if llm is None:
        return None

    if not hasattr(llm, "invoke"):
        raise RuntimeError("Provided LLM does not implement .invoke(prompt); pass a compatible LLM")

    # Simple strategy: summarize chunks then summarize summaries
    summaries = []
    for t in texts:
        for chunk in _chunk_text(t, max_chars=3000):
            prompt = (
                "You are a concise summarizer. Given the following text delimited by triple backticks, "
                "provide a short, clear summary (3-5 sentences).\n\n```"
            ) + chunk + "```"

            try:
                s_obj = llm.invoke(prompt)
            except Exception as e:
                raise RuntimeError("LLM invocation failed during intermediate summarization") from e

            s_text = getattr(s_obj, "content", str(s_obj))
            summaries.append(s_text.strip())

    # Final summary
    combined = "\n".join(summaries)
    final_prompt = (
        "You are a concise summarizer. Given the following intermediate summaries, "
        "produce a final concise summary (3-5 sentences).\n\n```"
    ) + combined + "```"

    try:
        final_obj = llm.invoke(final_prompt)
    except Exception as e:
        raise RuntimeError("LLM invocation failed during final summarization") from e

    final_text = getattr(final_obj, "content", str(final_obj))

    return final_text.strip()


def summarize_for_query(query: str, base_dir: Path, llm=None) -> Optional[str]:
    """Search files in base_dir that contain `query` and summarize them using an LLM.

    If no files match, summarise all discovered files under base_dir.
    Returns None if no text could be found.
    """
    matches = search_for_text_in_dir(query, base_dir)

    if matches:
        texts = [collect_texts(base_dir, extensions=None)[p] for p in matches]
    else:
        all_texts_map = collect_texts(base_dir)
        if not all_texts_map:
            return None
        texts = list(all_texts_map.values())

    return summarize_texts_with_llm(texts, llm=llm)


def answer_questions_for_query(query: str, base_dir: Path, questions: List[str], llm=None, max_context_chars: int = 2000) -> dict:
    """Answer a list of questions based on files matching `query` (or all files if no match).

    Returns a dict mapping question -> answer (or None if LLM not available or no text found).
    """
    if not questions:
        return {}

    # Determine LLM
    if llm is None:
        try:
            llm = get_default_llm()
        except Exception:
            llm = None
    if llm is None:
        # No LLM available, return None for each question
        return {q: None for q in questions}

    matches = search_for_text_in_dir(query, base_dir)
    if matches:
        texts_map = {str(p): collect_texts(base_dir, extensions=None)[p] for p in matches}
    else:
        all_texts_map = collect_texts(base_dir)
        if not all_texts_map:
            return {q: None for q in questions}
        texts_map = {str(k): v for k, v in all_texts_map.items()}

    # Combine context up to max_context_chars
    combined = "\n\n".join(texts_map.values())
    if len(combined) > max_context_chars:
        combined = combined[:max_context_chars]

    results = {}
    for q in questions:
        prompt = (
            "You are a helpful assistant. Use the context delimited by triple backticks to answer the question concisely. "
            "If the answer cannot be found in the context, reply with: 'I don't know'.\n\nContext:\n```"
        ) + combined + "```\n\nQuestion: " + q + "\n\nAnswer:"

        try:
            out = llm.invoke(prompt)
            ans = getattr(out, "content", str(out))
        except Exception:
            ans = None

        results[q] = ans

    return results



