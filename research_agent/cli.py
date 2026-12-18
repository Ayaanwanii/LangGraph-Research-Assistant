"""Run one question or a persistent interactive conversation."""
import argparse
import sqlite3
import sys
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver

from .graph import MODEL_ERROR, build_graph
from .model import ChatModel
from .state import new_turn
from .tools import Catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thread", default=None, help="Reuse this ID to continue a conversation")
    parser.add_argument("--db", type=Path, default=Path(".research/checkpoints.sqlite"))
    parser.add_argument("--ask", help="Answer one question and exit")
    parser.add_argument("--trace", action="store_true", help="Print graph decisions and tool results")
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env")
    thread_id = args.thread or uuid4().hex[:12]
    model = ChatModel()
    print(f"Research assistant | model {model.name} | thread {thread_id}", flush=True)
    config = {"configurable": {"thread_id": thread_id}}
    try:
        args.db.parent.mkdir(parents=True, exist_ok=True)
        with SqliteSaver.from_conn_string(str(args.db)) as saver:
            graph = build_graph(model, Catalog(), saver, print if args.trace else lambda event: None)
            if args.ask is None:
                print("Ask about database deployment or SQLite WAL. Type /quit to exit.")
            while True:
                question = args.ask if args.ask is not None else input("\nYou › ")
                if question.strip() == "/quit":
                    break
                if not question.strip():
                    print("Enter a research question.")
                    if args.ask is not None:
                        return 2
                    continue
                result = graph.invoke(new_turn(question.strip()), config)
                answer = result["messages"][-1].content
                print(f"\n{answer}", flush=True)
                if args.ask is not None:
                    return int(answer == MODEL_ERROR)
    except (EOFError, KeyboardInterrupt):
        print()
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Unable to open the catalog or session: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
