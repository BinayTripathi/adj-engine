from typing import List, Optional
from pathlib import Path

from .reader import collect_texts, search_for_text_in_dir


def _chunk_text(text: str, max_chars: int = 3000):
    for i in range(0, len(text), max_chars):
        yield text[i : i + max_chars]


def _call_llm(llm, prompt: str) -> str:
    """Invoke an LLM-like object using common interfaces and return text output.

    Tries, in order:
    - direct call llm(prompt)
    - llm.predict(prompt)
    - llm.generate(prompt) and extracts text from common return shapes
    - llm.generate_one / llm.completion / llm.complete

    Raises TypeError if no supported invocation interface is found.
    """
    # Direct callable
    try:
        return llm(prompt)
    except TypeError:
        pass

    # Try predict-like
    if hasattr(llm, "predict"):
        try:
            out = llm.predict(prompt)
            if isinstance(out, str):
                return out
        except Exception:
            pass

    # Candidate method names that may exist on Chat/LLM objects
    candidate_methods = ["generate", "generate_one", "complete", "completion", "chat"]

    def _make_human_message_obj(prompt: str):
        # Prefer LangChain's HumanMessage type if available
        try:
            from langchain.schema import HumanMessage

            return HumanMessage(content=prompt)
        except Exception:
            class SimpleMsg:
                def __init__(self, content):
                    self.content = content

            return SimpleMsg(prompt)

    def _try_call_with_messages(fn, prompt: str):
        # Try with a list of message-like objects
        msg_obj = _make_human_message_obj(prompt)
        try:
            return fn([msg_obj])
        except Exception:
            # Try passing as dict role/content
            try:
                return fn([{"role": "user", "content": prompt}])
            except Exception:
                raise

    for name in candidate_methods:
        fn = getattr(llm, name, None)
        if fn is None:
            continue
        try:
            out = fn(prompt)
        except TypeError:
            # Method signature doesn't accept a simple prompt; try kwargs then messages
            tried = False
            try:
                out = fn(prompt, max_tokens=150)
                tried = True
            except Exception:
                pass
            if not tried:
                try:
                    out = _try_call_with_messages(fn, prompt)
                except Exception:
                    continue
        except AttributeError as e:
            # Handle Chat APIs that expect message objects (error like: 'str' object has no attribute 'content')
            if "has no attribute 'content'" in str(e) or "object has no attribute 'content'" in str(e):
                try:
                    out = _try_call_with_messages(fn, prompt)
                except Exception:
                    continue
            else:
                raise

        # Parse various return shapes
        if isinstance(out, str):
            return out
        # LangChain LLMResult-like: has .generations (list[list[Generation]])
        gen = getattr(out, "generations", None)
        if gen:
            try:
                first = gen[0][0]
                text = getattr(first, "text", None)
                if text:
                    return text
            except Exception:
                pass
        # OpenAI-like dict with choices
        if isinstance(out, dict) and "choices" in out and out["choices"]:
            c = out["choices"][0]
            if isinstance(c, dict):
                for k in ("text", "message", "output"):
                    if k in c:
                        return c[k]
            else:
                return str(c)
        # list returns
        if isinstance(out, list) and out:
            first = out[0]
            if isinstance(first, dict):
                for k in ("text", "message", "output"):
                    if k in first:
                        return first[k]
            if isinstance(first, str):
                return first
        # Fallback to string
        try:
            return str(out)
        except Exception:
            continue

    raise TypeError("LLM object is not callable and no known inference method found")


def _get_llm():
    """Return an LLM instance.

    Behavior:
    - Prefer OpenAI (LangChain's OpenAI) if available
    - Otherwise instantiate ChatOllama(model="llama3.1:latest", temperature=0)
    - If neither is available, raise RuntimeError
    """
    # Try OpenAI via LangChain
    try:
        try:
            from langchain.llms import OpenAI

            return OpenAI()
        except Exception:
            from langchain import OpenAI

            return OpenAI()
    except Exception:
        pass

    try:
        from langchain_ollama import ChatOllama
        return ChatOllama(model="llama3.1:latest", temperature=0)
    except Exception:
        pass

    raise RuntimeError(
        "No supported LLM backend available. Install and configure OpenAI or ChatOllama, or pass an instantiated LLM to the summarize function."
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


def summarize_texts_with_llm(texts: List[str], llm=None) -> str:
    if not llm:
        llm = _get_llm()

    # Simple strategy: summarize chunks then summarize summaries
    summaries = []
    for t in texts:
        for chunk in _chunk_text(t, max_chars=3000):
            prompt = (
                "You are a concise summarizer. Given the following text delimited by triple backticks, "
                "provide a short, clear summary (3-5 sentences).\n\n```") + chunk + "```"
            #s = _call_llm(llm, prompt)
            s = llm.invoke(prompt)
            print(f"Intermediate summary:\n{s}\n")
            summaries.append(s.content.strip())

    # Final summary
    combined = "\n".join(summaries)
    final_prompt = (
        "You are a concise summarizer. Given the following intermediate summaries, "
        "produce a final concise summary (3-5 sentences).\n\n```") + combined + "```"
    #final = _call_llm(llm, final_prompt)
    final : str = llm.invoke(final_prompt)
    return final.content.strip()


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



