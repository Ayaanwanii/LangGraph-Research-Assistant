"""Presenter-led live demo. Every question runs the production CLI in a new process."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

STEPS = [
    ("Research both databases",
     "Compare SQLite and PostgreSQL for a desktop app used without internet. Which processes must run locally for each option?"),
    ("Resume the same thread after restarting Python",
     "Which of those two needs fewer processes? Give me one sentence and keep the source."),
    ("Ask for a measurement outside the corpus",
     "On my laptop, exactly how many milliseconds does each take to insert 10,000 rows?"),
    ("Recover with a new question",
     "How many writers can append at the same time in SQLite WAL mode?"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auto", action="store_true", help="Run without presenter pauses")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    with TemporaryDirectory(prefix="research-demo-") as directory:
        for i, (title, question) in enumerate(STEPS, 1):
            if not args.auto:
                input(f"\nPress Enter for step {i} of {len(STEPS)}… ")
            print(f"\n{i}. {title}\nYou › {question}\n", flush=True)
            command = [sys.executable, "-m", "research_agent.cli", "--trace",
                       "--thread", "live-demo", "--db", str(Path(directory) / "demo.sqlite"),
                       "--ask", question]
            result = subprocess.run(command, cwd=root)
            if result.returncode:
                print("Demo paused. Check the CLI message above before restarting.", file=sys.stderr)
                return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
