"""Only history and source snapshots carry forward into a new turn."""
from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Action(Schema):
    kind: Literal["search", "read", "answer", "ask", "report_gap"]
    argument: str  # Search query, single passage ID, or a clarification question.
    evidence_ids: list[str]  # Populated for answers.


class Claim(Schema):
    text: str
    evidence_ids: list[str]


class Draft(Schema):
    claims: list[Claim]
    incomplete: bool


class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    evidence: dict
    last_cited: list[str]
    question: str
    candidates: dict
    attempts: list[str]
    read_ids: list[str]
    observation: str
    action: dict
    failure: str


def new_turn(question):
    # Called once at input, never on the Researcher -> Planner edge.
    return {
        "messages": [("user", question)], "question": question, "attempts": [],
        "candidates": {}, "read_ids": [], "observation": "", "failure": "", "action": {},
    }
