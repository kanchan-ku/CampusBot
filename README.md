# CampusBot - NLP campus helpdesk (NLP micro project, S7CCSI03)
Intent-aware FAQ question answering: preprocessing -> word+char TF-IDF -> logistic regression -> FAQ answer / "please rephrase".

    pip install -r requirements.txt
    python run_experiments.py   # all models, metrics, figures -> results/
    python chatbot.py           # command-line bot
    python app.py               # web demo, http://127.0.0.1:5000
    python test_campusbot.py    # tests

Files: data.py (corpus + answers) | nlp.py (pipeline, models, bot) | run_experiments.py | app.py | chatbot.py
Edit data.py to change answers or add training utterances, then re-run.
