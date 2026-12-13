"""Basic tests:  python -m pytest -q   or   python test_campusbot.py"""
from nlp import build_bot, preprocess, add_noise
import random
bot = build_bot(retrain=True)
def test_preprocess(): assert preprocess("How do I PAY the fees?!") == "pay fee"
def test_known_intents():
    for q, i in [("how can I pay my tuition fee", "fee_payment"), ("when is the hall ticket released", "exam_schedule"),
                 ("minimum attendance percentage required", "attendance_policy"), ("which companies come for placements", "placement"),
                 ("bus pass for college", "transport"), ("wifi not working", "it_support")]:
        assert bot.ask(q)["intent"] == i, q
def test_empty(): assert bot.ask("   ")["status"] == "empty"
def test_low_confidence_clarifies(): assert bot.ask("asdkj qwe zxc")["status"] in ("clarify", "out_of_scope")
def test_typo_robust(): assert bot.ask("hostl rom aplication")["intent"] in ("hostel", None)
if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("PASS", n)
