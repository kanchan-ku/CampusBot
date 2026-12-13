"""Command-line demo:  python chatbot.py   (type 'quit' to exit)"""
from nlp import build_bot
if __name__ == "__main__":
    bot = build_bot(retrain=True)
    print("CampusBot - ask about fees, exams, attendance, hostel, library, scholarships, placements, certificates, timetable, IT support, transport.")
    while True:
        try: q = input("\nYou: ")
        except (EOFError, KeyboardInterrupt): break
        if q.strip().lower() in {"quit", "exit"}: break
        r = bot.ask(q)
        print(f"Bot [{r['status']}, intent={r['intent']}, conf={r['confidence']:.2f}]: {r['answer']}")
