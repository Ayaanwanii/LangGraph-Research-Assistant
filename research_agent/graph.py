"""The model proposes actions. The graph owns dispatch, budgets and citations."""
import json
import re

from langgraph.graph import END, START, StateGraph

from .model import ModelFailure
from .state import Action, State

TOOL_BUDGET = 6
GAP = "The available passages do not establish the requested information."
MODEL_ERROR = "The model could not complete this turn. Check the model endpoint and configuration, then try again."


def recent_history(state):
    return [{"role": m.type, "text": m.content} for m in state["messages"][-7:-1]]


def render(draft, selected):
    """Build citation numbers and URLs exclusively from selected source snapshots."""
    cited, lines = [], []
    omitted = draft.incomplete
    for claim in draft.claims:
        ids = list(dict.fromkeys(claim.evidence_ids))
        text = claim.text.strip()
        if (not text or not ids or any(pid not in selected for pid in ids)
                or re.search(r"https?://|\[\d+\]", text)):
            omitted = True
            continue
        for pid in ids:
            if pid not in cited:
                cited.append(pid)
        markers = "".join(f"[{cited.index(pid) + 1}]" for pid in ids)
        lines.append(f"{text} {markers}")
    if not lines:
        return GAP, []
    if len(lines) > 1:
        lines = ["- " + line for line in lines]
    if omitted:
        lines.append("The available passages leave part of the question unanswered.")
    lines.extend(["", "Sources"])
    for number, pid in enumerate(cited, 1):
        item = selected[pid]
        lines.append(f"[{number}] {item['title']} · {item['section']} — {item['url']}")
    return "\n".join(lines), cited


def build_graph(model, catalog, saver, trace=lambda event: None):
    def planner(state):
        evidence = state.get("evidence", {})
        context = {
            "question": state["question"], "recent_conversation": recent_history(state),
            "last_answer_sources": state.get("last_cited", []),
            "passages_already_read": {k: v["passage"] for k, v in evidence.items()},
            "search_candidates": list(state["candidates"].values()),
            "actions_this_turn": state["attempts"], "last_result": state["observation"],
        }
        try:
            action = model.plan(context)
        except ModelFailure:
            trace("Planner → Responder • model unavailable")
            return {"action": {}, "failure": MODEL_ERROR}

        if action.kind in ("search", "read"):
            action.argument = " ".join(action.argument.split())
            key = f"{action.kind} {action.argument.casefold()}"
            if (not action.argument or key in state["attempts"]
                    or len(state["attempts"]) >= TOOL_BUDGET):
                # Salvage only passages opened this turn when a tool loop stalls.
                ids = state["read_ids"]
                action = Action(kind="answer" if ids else "report_gap", argument="", evidence_ids=ids)
                trace("Research stopped • repeated action, empty argument or call limit")
        trace(f"Planner → {action.kind}")
        return {"action": action.model_dump()}

    def researcher(state):
        action = Action(**state["action"])
        arg = action.argument
        attempts = [*state["attempts"], f"{action.kind} {arg.casefold()}"]
        if action.kind == "search":
            results = catalog.search_sources(arg)
            message = f"{len(results)} matches: " + ", ".join(r["id"] for r in results)
            updates = {"candidates": {**state["candidates"], **{r["id"]: r for r in results}}}
            tool = "search_sources"
        else:
            result = catalog.read_passage(arg)
            if "record" in result:
                updates = {"evidence": {**state.get("evidence", {}), arg: result["record"]},
                           "read_ids": [*state["read_ids"], arg]}
                message = "1 passage"
            else:
                updates, message = {}, result["error"]
            tool = "read_passage"
        trace(f"Researcher • {tool}({json.dumps(arg, ensure_ascii=False)}) → {message}")
        return {**updates, "attempts": attempts, "observation": message}

    def responder(state):
        action = state["action"]
        ids = []
        if state["failure"]:
            answer = state["failure"]
        elif action["kind"] == "ask":
            answer = action["argument"] or "Which topic or alternatives should I research?"
        elif action["kind"] == "report_gap":
            answer = GAP
        else:
            evidence = state.get("evidence", {})
            selected = {pid: evidence[pid] for pid in action["evidence_ids"] if pid in evidence}
            answer = GAP
            if selected:
                try:
                    draft = model.compose({
                        "question": state["question"], "recent_conversation": recent_history(state),
                        "passages": {k: v["passage"] for k, v in selected.items()},
                    })
                    answer, ids = render(draft, selected)
                except ModelFailure:
                    answer = MODEL_ERROR
        trace(f"Responder • {len(ids)} cited passage(s), {len(state['attempts'])} tool call(s)")
        return {"messages": [("assistant", answer)], "last_cited": ids}

    builder = StateGraph(State)
    builder.add_node("planner", planner)
    builder.add_node("researcher", researcher)
    builder.add_node("responder", responder)
    builder.add_edge(START, "planner")
    # Both paths are reachable: a grounded follow-up can skip retrieval entirely.
    builder.add_conditional_edges("planner", lambda s: s["action"].get("kind") in ("search", "read"),
                                  {True: "researcher", False: "responder"})
    builder.add_edge("researcher", "planner")
    builder.add_edge("responder", END)
    return builder.compile(checkpointer=saver)
