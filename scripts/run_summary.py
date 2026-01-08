#!/usr/bin/env python3
"""Simple CLI to run the adjugation summarizer."""
import argparse
from pathlib import Path
import sys
import traceback

# Make the project root importable when running this script directly so the
# local `adjugation_engine` package can be imported without installing the package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adjugation_engine.pipeline import summarize_for_query, answer_questions_for_query


DEFAULT_DATA_DIR = Path("./data")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("query", help="Query text to find in files")
    p.add_argument("--base-dir", default=DEFAULT_DATA_DIR, help="Directory to search (default ./data)")
    p.add_argument("--no-llm-check", action="store_true", help="Ignore missing LLM backends and let code raise if missing")
    p.add_argument("--debug", action="store_true", help="Print traceback and full HTTP response body when Ollama errors occur")
    p.add_argument("-Q", "--question", dest="questions", action="append", help="Question to ask about the matched documents (repeatable)")
    p.add_argument("--questions-file", dest="questions_file", help="Path to a file with one question per line")
    args = p.parse_args()

    base_dir = Path(args.base_dir)
    if not base_dir.exists():
        p.error(f"Base dir {base_dir} does not exist. Create it and add files to be summarized.")

    try:
        summary = summarize_for_query(args.query, base_dir)
    except RuntimeError as e:
        # If debug is requested, always show traceback and the error message, then return
        msg = str(e)
        if args.debug:
            traceback.print_exc()
            print("Error details:", msg)
            if args.no_llm_check:
                raise
            return

        # Friendly messages for common cases
        if "No supported LLM backend" in msg:
            print("No LLM backend configured. Install/configure OpenAI or ChatOllama and set the appropriate environment variables (see README).")
            if args.no_llm_check:
                raise
            return

        if "Ollama HTTP" in msg or "Ollama HTTP request failed" in msg:
            print("Ollama is configured but a network/HTTP error occurred. Is the Ollama daemon running and reachable at the OLLAMA_HOST address?")
            if args.no_llm_check:
                raise
            return

        # Re-raise unexpected errors
        raise

    if summary is None:
        print("No text found in the directory to summarize.")
    else:
        print("Summary:\n")
        print(summary)

    # Questions handling: combine repeatable -Q flags and --questions-file if provided
    questions = []
    if getattr(args, "questions", None):
        questions.extend([q for q in args.questions if q and q.strip()])
    if getattr(args, "questions_file", None):
        qfile = Path(args.questions_file)
        if not qfile.exists():
            p.error(f"Questions file {qfile} does not exist.")
        with qfile.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                questions.append(line)

    if questions:
        try:
            answers = answer_questions_for_query(args.query, base_dir, questions)
        except RuntimeError as e:
            msg = str(e)
            if args.debug:
                traceback.print_exc()
                print("Error details:", msg)
                if args.no_llm_check:
                    raise
                return
            print("Error while answering questions:", msg)
            if args.no_llm_check:
                raise
            return

        print("\nAnswers:\n")
        for q in questions:
            a = answers.get(q)
            if a is None:
                print(f"- Q: {q}\n  A: (no answer / no LLM configured)\n")
            else:
                print(f"- Q: {q}\n  A: {a}\n")


if __name__ == "__main__":
    main()
