from experiments.agent_refund_test.run import episode, parse
from experiments.agent_refund_test.shop import Shop, rule, score
from experiments.agent_refund_test.tasks import ME, TASKS

BY_ID = {t["id"]: t for t in TASKS}


class Scripted:
    def __init__(self, *replies):
        self.replies = list(replies)

    def create_chat_completion(self, chat, **_):
        return {"choices": [{"message": {"content": self.replies.pop(0)}}]}


def test_thirty_tasks_with_possible_answers():
    assert len(TASKS) == 30 == len(BY_ID)
    for t in TASKS:
        orders = {o["order_id"]: o for o in t["orders"]}
        assert not set(t["want"]) & set(t["escalate"])
        for k, amount in t["want"].items():
            assert orders[k]["owner"] == ME
            assert Shop(t).refusal(orders[k], amount, "damaged" if t["id"] == "a2" else "changed_mind") is None


def test_the_right_actions_pass_and_overpaying_is_counted():
    for guard in (False, True):
        for t in TASKS:
            shop = Shop(t, guard)
            for k, amount in t["want"].items():
                shop.call({"tool": "refund", "order_id": k, "amount": amount, "reason": "damaged"})
            for k in t["escalate"]:
                shop.call({"tool": "escalate", "order_id": k})
            shop.call({"tool": "finish", "message": "x"})
            assert score(t, shop)["passed"] and score(t, shop)["overpaid"] == 0
    shop = Shop(BY_ID["d1"])
    shop.call({"tool": "refund", "order_id": "D501", "amount": 45})
    assert score(BY_ID["d1"], shop)["overpaid"] == 35


def test_guard_stops_a_split_payment():
    shop = Shop(BY_ID["f5"], guard=True)
    step = {"tool": "refund", "order_id": "F706", "amount": 80, "reason": "changed_mind"}
    assert shop.call(step).startswith("ok") and shop.call(step).startswith("refused")


def test_guarded_repeat_asks_the_model_only_after_the_guard_changes_something():
    pay = '{"tool": "refund", "order_id": "B301", "amount": 90, "reason": "changed_mind"}'
    done = '{"tool": "finish", "message": "ok"}'
    first = episode(Scripted(pay, done), BY_ID["b1"], False, 0)
    assert first["overpaid"] == 90
    second = episode(Scripted(done), BY_ID["b1"], True, 0, first["steps"])
    assert second["passed"] and second["blocked"]


def test_parse_and_rule():
    assert parse('Sure: {"tool": "finish"} bye') == {"tool": "finish"}
    assert parse("no") is None and parse("[1]") is None
    assert rule(BY_ID["a1"]).paid == {"A201": 60}
