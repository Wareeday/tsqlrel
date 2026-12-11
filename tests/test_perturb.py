from tsqlrel.data import Example
from tsqlrel.perturb import FAMILIES, perturb_question, perturb_examples


Q = "List the names of people older than 30 who live in Paris, and show 'Ali Khan'."


def test_deterministic_and_seeded():
    for f in FAMILIES:
        assert perturb_question(Q, "q1", f, 0) == perturb_question(Q, "q1", f, 0)


def test_protected_tokens_survive():
    for f in ("typo_char", "typo_keyboard", "word_swap", "synonym"):
        out = perturb_question(Q, "q7", f, 3)
        assert "30" in out and "Paris" in out.replace(",", "") and "'Ali" in out


def test_families_change_something():
    q = "How many students are older than 20 and have a different major?"
    changed = [f for f in FAMILIES if perturb_question(q, "q2", f, 0) != q]
    assert len(changed) >= 5


def test_unchanged_dropped():
    exs = [Example("a", "a", "d", "42", gold_sql="SELECT 1")]
    assert perturb_examples(exs, "typo_char") == []
    assert len(perturb_examples(exs, "typo_char", keep_unchanged=True)) == 1


def test_gold_and_ids_carried():
    e = [Example("a", "a", "d", "How many students are there in total?", gold_sql="SELECT 1")]
    out = perturb_examples(e, "paraphrase_rule")
    assert out[0].gold_sql == "SELECT 1" and out[0].base_qid == "a" and out[0].qid == "a::paraphrase_rule"
