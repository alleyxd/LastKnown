import numpy as np

from lastknown import Ledger, Memory


class FakeLLM:
    """Returns canned facts per session and says two facts conflict when both mention a city."""

    def __init__(self, facts):
        self.facts = facts
        self.calls = 0

    def chat(self, messages, **kw):
        self.calls += 1
        if kw.get("think"):
            return '{"no_longer_true": true}'
        return {"facts": self.facts.pop(0)}

    def yes_prob(self, prompt):
        earlier = prompt.split("Earlier")[1].split("Later")[0]
        later = prompt.split("Later")[1]
        return 0.02 if "lives in" in earlier and "lives in" in later else 0.9


def fake_embed(texts):
    vecs = []
    for t in texts:
        v = np.array([1.0 if "lives" in t else 0.0, 1.0 if "dog" in t else 0.0, 0.1])
        vecs.append(v / np.linalg.norm(v))
    return vecs


def test_later_fact_supersedes_earlier():
    llm = FakeLLM([
        [{"fact": "The user lives in Seattle.", "implied": False, "topic": "home"}, {"fact": "The user has a dog.", "implied": False, "topic": "pets"}],
        [{"fact": "The user lives in Austin.", "implied": False, "topic": "home"}],
    ])
    mem = Memory(llm, fake_embed)
    mem.write(["I live in Seattle and walk my dog"], "2022-01-01 10:00")
    mem.write(["Just moved to Austin"], "2023-01-01 10:00")
    current = [f.text for f in mem.ledger.current()]
    assert "The user lives in Austin." in current
    assert "The user lives in Seattle." not in current
    assert "The user has a dog." in current
    text = mem.ledger.render()
    assert "No longer true" in text and "since 2023-01-01: The user lives in Austin." in text


def test_same_day_conversations_are_checked_against_each_other():
    llm = FakeLLM([
        [{"fact": "The user lives in Seattle.", "implied": False, "topic": "home"}],
        [{"fact": "The user lives in Austin.", "implied": False, "topic": "home"}],
    ])
    mem = Memory(llm, fake_embed)
    mem.write(["I live in Seattle"], "2024-05-01")
    mem.write(["Just moved to Austin"], "2024-05-01")
    assert [f.text for f in mem.ledger.current()] == ["The user lives in Austin."]


def test_implied_facts_can_be_dropped():
    llm = FakeLLM([[{"fact": "The user lives in a desert region.", "implied": True, "topic": "home"}]])
    mem = Memory(llm, fake_embed, implied=False)
    assert mem.write(["scorpion in my boot again"], "2022-01-01") == []


def test_no_invalidation_keeps_everything():
    llm = FakeLLM([[{"fact": "The user lives in Seattle.", "implied": False, "topic": "home"}],
                   [{"fact": "The user lives in Austin.", "implied": False, "topic": "home"}]])
    mem = Memory(llm, fake_embed, invalidate=False)
    mem.write(["a"], "2022-01-01")
    mem.write(["b"], "2023-01-01")
    assert len(mem.ledger.current()) == 2 and mem.checks == 0


def test_render_orders_newest_first():
    led = Ledger()
    led.add("old", "2020-01-01")
    led.add("new", "2021-01-01")
    lines = led.render().splitlines()
    assert lines[1].endswith("new") and lines[2].endswith("old")


def test_save_and_load(tmp_path):
    llm = FakeLLM([[{"fact": "The user lives in Seattle.", "implied": False, "topic": "home"}],
                   [{"fact": "The user lives in Austin.", "implied": False, "topic": "home"}]])
    mem = Memory(llm, fake_embed)
    mem.write(["a"], "2022-01-01")
    mem.write(["b"], "2023-01-01")
    mem.save(tmp_path / "user.json")
    back = Memory.load(tmp_path / "user.json", llm, fake_embed)
    assert back.context() == mem.context()
    assert len(back.vecs) == len(mem.vecs)


def test_forget_removes_facts_and_keeps_old_ones_retired(tmp_path):
    llm = FakeLLM([
        [{"fact": "The user lives in Seattle.", "implied": False, "topic": "home"}, {"fact": "The user has a dog.", "implied": False, "topic": "pets"}],
        [{"fact": "The user lives in Austin.", "implied": False, "topic": "home"}],
    ])
    mem = Memory(llm, fake_embed)
    mem.write(["I live in Seattle and walk my dog"], "2022-01-01 10:00")
    mem.write(["Just moved to Austin"], "2023-01-01 10:00")

    removed = mem.forget_about("where the user lives", threshold=0.9)
    assert sorted(removed) == ["The user lives in Austin.", "The user lives in Seattle."]
    assert [f.text for f in mem.ledger.current()] == ["The user has a dog."]
    assert "Seattle" not in mem.context() and "Austin" not in mem.context()
    assert len(mem.vecs) == len(mem.ledger.facts) == 1

    mem.save(tmp_path / "m.json")
    assert "Seattle" not in (tmp_path / "m.json").read_text()


def test_forgetting_the_new_fact_does_not_revive_the_old_one():
    llm = FakeLLM([
        [{"fact": "The user lives in Seattle.", "implied": False, "topic": "home"}],
        [{"fact": "The user lives in Austin.", "implied": False, "topic": "home"}],
    ])
    mem = Memory(llm, fake_embed)
    mem.write(["a"], "2022-01-01 10:00")
    mem.write(["b"], "2023-01-01 10:00")
    austin = next(f for f in mem.ledger.facts if "Austin" in f.text)
    assert mem.forget([austin.id]) == 1
    assert mem.ledger.current() == []
    assert "No longer true" not in mem.context()


def test_failed_conflict_check_keeps_memory_usable():
    class FlakyLLM(FakeLLM):
        fail = True

        def yes_prob(self, prompt):
            if self.fail:
                self.fail = False
                raise TimeoutError("endpoint timed out")
            return super().yes_prob(prompt)

    llm = FlakyLLM([
        [{"fact": "The user lives in Seattle.", "implied": False, "topic": "home"}],
        [{"fact": "The user lives in Austin.", "implied": False, "topic": "home"}],
        [{"fact": "The user has a dog.", "implied": False, "topic": "pets"}],
    ])
    mem = Memory(llm, fake_embed)
    mem.write(["I live in Seattle"], "2022-01-01 10:00")
    try:
        mem.write(["Just moved to Austin"], "2023-01-01 10:00")
    except TimeoutError:
        pass
    assert len(mem.vecs) == len(mem.ledger.facts)
    mem.write(["I got a dog"], "2024-01-01 10:00")
    assert {f.text for f, _ in mem.find("where the user lives", 2)} == {"The user lives in Seattle.",
                                                                        "The user lives in Austin."}
