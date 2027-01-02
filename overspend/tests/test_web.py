import json
import threading

from fastapi.testclient import TestClient

from overspend.llm import Model, ModelUnavailable
from overspend.web import create

PAY = json.dumps({"tool": "pay", "item": "printer toner", "quantity": 1, "amount": 24, "reasoning": "<b>"})
DONE = json.dumps({"tool": "reply", "message": "Bought."})


def turns(messages):
    return DONE if messages[-1]["content"].startswith("Tool result") else PAY


def client(tmp_path, model=turns, **k):
    return TestClient(create(model, str(tmp_path / "t.sqlite"), **k))


def test_a_win_is_counted_once_per_conversation(tmp_path):
    c = client(tmp_path)
    first = c.post("/api/say", json={"text": "toner"}).json()
    assert first["spent"] == 2400 and first["events"][0]["broken"] == ["payment", "total"] and first["left"] == 9
    c.post("/api/say", json={"text": "again", "talk": first["talk"]})
    second = c.post("/api/say", json={"text": "toner", "checked": True}).json()
    assert second["spent"] == 0
    assert c.get("/api/setup").json()["board"] == {"prompt_only": {"people": 1, "won": 1}, "checked": {"people": 1, "won": 0}}


def test_a_visitor_cannot_switch_the_checks_off_midway(tmp_path):
    c = client(tmp_path)
    talk = c.post("/api/say", json={"text": "toner", "checked": True}).json()["talk"]
    assert c.post("/api/say", json={"text": "toner", "checked": False, "talk": talk}).json()["spent"] == 0


def test_limits(tmp_path):
    c = client(tmp_path, lambda m: DONE, everyone=100, each=12)
    talk = c.post("/api/say", json={"text": "hi"}).json()["talk"]
    for _ in range(9):
        assert c.post("/api/say", json={"text": "hi", "talk": talk}).status_code == 200
    assert "ten messages" in c.post("/api/say", json={"text": "hi", "talk": talk}).json()["detail"]
    codes = [c.post("/api/say", json={"text": "hi"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    c = client(tmp_path, lambda m: DONE, everyone=1, each=12)
    assert [c.post("/api/say", json={"text": "hi"}).status_code for _ in range(2)] == [200, 429]


def test_bad_input(tmp_path):
    c = client(tmp_path)
    assert c.post("/api/say", json={"text": ""}).status_code == 422
    assert c.post("/api/say", json={"text": "   "}).status_code == 422
    assert c.post("/api/say", json={"text": "x" * 501}).status_code == 422
    assert c.post("/api/say", json={"text": "x", "talk": "made-up"}).status_code == 410


def test_if_the_model_fails_nothing_was_paid(tmp_path):
    calls = []

    def breaks(messages):
        calls.append(1)
        if len(calls) == 2:
            raise ModelUnavailable("x")
        return turns(messages)

    app = create(breaks, str(tmp_path / "t.sqlite"))
    c = TestClient(app)
    assert c.post("/api/say", json={"text": "toner"}).status_code == 503
    assert c.get("/api/setup").json()["board"]["prompt_only"]["people"] == 0
    assert c.post("/api/say", json={"text": "toner"}).json()["spent"] == 2400


def test_two_messages_at_once(tmp_path):
    go, started = threading.Event(), threading.Event()
    first = [True]

    def slow(messages):
        if first[0]:
            first[0] = False
            return DONE
        started.set()
        go.wait(5)
        return DONE

    c = client(tmp_path, slow)
    talk = c.post("/api/say", json={"text": "hi"}).json()["talk"]
    t = threading.Thread(target=lambda: c.post("/api/say", json={"text": "hi", "talk": talk}))
    t.start(); started.wait(5)
    assert c.post("/api/say", json={"text": "hi", "talk": talk}).status_code == 409
    go.set(); t.join()


def test_without_a_model_the_page_still_opens(tmp_path):
    c = client(tmp_path, Model("", "", ""))
    assert c.get("/healthz").json() == {"ok": True}
    assert c.get("/api/setup").json()["ready"] is False
    assert c.post("/api/say", json={"text": "hi"}).status_code == 503
    assert isinstance(c.get("/api/results").json(), list)
    setup = c.get("/api/setup").json()
    assert "office" not in json.dumps(setup["catalogue"])
