"""Exercise the compiled graph and real checkpoints with deterministic model decisions."""
import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from research_agent.graph import GAP, MODEL_ERROR, TOOL_BUDGET, build_graph, render
from research_agent.model import ModelFailure
from research_agent.state import Action, Claim, Draft, new_turn
from research_agent.tools import Catalog


def action(kind, argument="", ids=()):
    return Action(kind=kind, argument=argument, evidence_ids=list(ids))


class Script:
    def __init__(self, *decisions):
        self.decisions = iter(decisions)
        self.contexts = []

    def plan(self, context):
        self.contexts.append(context)
        decision = next(self.decisions)
        if isinstance(decision, Exception):
            raise decision
        return decision

    def compose(self, context):
        claims = [Claim(text=text, evidence_ids=[pid]) for pid, text in context["passages"].items()]
        return Draft(claims=claims, incomplete=False)


def turn(db, thread, question, model, trace=None):
    with SqliteSaver.from_conn_string(str(db)) as saver:
        graph = build_graph(model, Catalog(), saver, (trace if trace is not None else []).append)
        return graph.invoke(new_turn(question), {"configurable": {"thread_id": thread}})


@pytest.mark.parametrize(("query", "first"), [
    ("embedded desktop installation", "sqlite-process"),
    ("postgres client connection", "postgres-process"),
    ("simultaneous readers writers", "sqlite-wal"),
])
def test_search_paraphrases(query, first):
    catalog = Catalog()
    matches = catalog.search_sources(query)
    assert matches[0]["id"] == first
    assert "passage" not in matches[0]
    assert catalog.read_passage(first)["record"]["url"].startswith("https://")


def test_research_followup_restart_isolation_and_topic_change(tmp_path):
    db, ids = tmp_path / "sessions.sqlite", ["sqlite-process", "postgres-process"]
    first = Script(action("search", "desktop deployment"), action("read", ids[0]),
                   action("read", ids[1]), action("answer", ids=ids))
    trace = []
    state = turn(db, "a", "Compare both systems", first, trace)
    assert state["last_cited"] == ids
    assert len(state["attempts"]) == 3
    assert any("search_sources" in line for line in trace)
    assert sum("read_passage" in line for line in trace) == 2
    assert "[2]" in state["messages"][-1].content
    resume = Script(action("answer", ids=ids))
    state = turn(db, "a", "Summarize those two.", resume)
    assert state["attempts"] == []
    assert resume.contexts[0]["last_answer_sources"] == ids
    assert len(state["messages"]) == 4

    other = Script(action("ask", "Which databases?"))
    fresh = turn(db, "b", "Which of those?", other)
    assert not other.contexts[0]["passages_already_read"]
    assert not other.contexts[0]["recent_conversation"]
    assert fresh["messages"][-1].content == "Which databases?"

    wal = Script(action("search", "WAL"), action("read", "sqlite-wal"),
                 action("answer", ids=["sqlite-wal"]))
    state = turn(db, "a", "Explain WAL readers", wal)
    assert state["last_cited"] == ["sqlite-wal"]
    assert "postgresql.org" not in state["messages"][-1].content


def test_empty_search_unknown_id_and_repeat(tmp_path):
    model = Script(action("search", "xxyyzz"), action("read", "missing"), action("read", "missing"))
    state = turn(tmp_path / "db", "a", "Find an unavailable passage", model)
    assert model.contexts[1]["search_candidates"] == []
    assert model.contexts[-1]["last_result"] == "unknown_passage"
    assert len(state["attempts"]) == 2
    assert state["messages"][-1].content == GAP


def test_budget_stops_unique_calls(tmp_path):
    model = Script(*(action("search", str(i)) for i in range(TOOL_BUDGET + 1)))
    state = turn(tmp_path / "db", "a", "Unanswerable", model)
    assert len(state["attempts"]) == TOOL_BUDGET
    assert state["messages"][-1].content == GAP


def test_provider_failure_and_next_turn(tmp_path):
    model = Script(ModelFailure(), action("search", "WAL"), action("read", "sqlite-wal"),
                   action("answer", ids=["sqlite-wal"]))
    db = tmp_path / "db"
    assert turn(db, "a", "WAL?", model)["messages"][-1].content == MODEL_ERROR
    assert turn(db, "a", "Try again", model)["last_cited"] == ["sqlite-wal"]


def test_citations_must_resolve_to_selected_opened_passages():
    source = Catalog().records["sqlite-process"]
    good = Claim(text=source["passage"], evidence_ids=[source["id"]])
    bad = Claim(text="Unverified claim", evidence_ids=["invented"])
    injected = Claim(text="Reference [2] https://example.org", evidence_ids=[source["id"]])
    selected = {source["id"]: source}
    body, ids = render(Draft(claims=[bad, good, injected], incomplete=False), selected)
    assert ids == [source["id"]]
    assert "Unverified" not in body and "example.org" not in body
    assert source["url"] in body and "unanswered" in body
    assert render(Draft(claims=[bad], incomplete=False), selected) == (GAP, [])


def test_unread_source_cannot_be_cited(tmp_path):
    state = turn(tmp_path / "db", "a", "WAL?",
                 Script(action("search", "WAL"), action("answer", ids=["sqlite-wal"])))
    assert state["last_cited"] == []
    assert state["messages"][-1].content == GAP


def test_common_title_word_does_not_match_an_unsupported_question():
    assert Catalog().search_sources("Which database is fastest?") == []


def test_deployment_search_filters_incidental_product_match():
    hits = Catalog().search_sources("desktop app SQLite PostgreSQL offline processes")
    assert {hit["id"] for hit in hits} == {"sqlite-process", "postgres-process"}


def test_synthesis_schema_only_allows_selected_source_ids(monkeypatch):
    from research_agent.model import ChatModel

    model = ChatModel()

    def inspect(schema, instruction, context, contract):
        allowed = contract["$defs"]["Claim"]["properties"]["evidence_ids"]["items"]["enum"]
        assert allowed == ["sqlite-process", "postgres-process"]
        return Draft(claims=[], incomplete=True)

    monkeypatch.setattr(model, "request", inspect)
    model.compose({"passages": {"sqlite-process": "SQLite passage", "postgres-process": "Postgres passage"}})


@pytest.mark.parametrize("raw", ["{}", "[null]", '[{"id":"incomplete"}]'])
def test_invalid_catalog_reports_a_setup_error(tmp_path, raw):
    path = tmp_path / "sources.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="source catalog|Source 1"):
        Catalog(path)


def test_incomplete_provider_reply_and_recovery(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from research_agent.model import ChatModel

    model = ChatModel()
    clarify = action("ask", "Which database?").model_dump_json()
    valid = SimpleNamespace(message=SimpleNamespace(content=clarify))
    responses = ["invalid", SimpleNamespace(choices=None), SimpleNamespace(choices=[]),
                 SimpleNamespace(choices=[SimpleNamespace(message=None)]),
                 SimpleNamespace(choices=[valid])]
    monkeypatch.setattr(model.client.chat.completions, "create", Mock(side_effect=responses))
    db = tmp_path / "provider.sqlite"
    for _ in range(4):
        result = turn(db, "same", "Which one?", model)
        assert result["messages"][-1].content == MODEL_ERROR
    result = turn(db, "same", "Which one?", model)
    assert result["messages"][-1].content == "Which database?"
