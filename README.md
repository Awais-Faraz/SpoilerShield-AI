# SpoilerShield AI
NLP web app that finds spoilers sentence by sentence and blurs them.

**Problem:** keyword blockers miss meaning and ignore how far you have watched.
**Objectives:** classify text as SAFE / POTENTIAL / CONFIRMED, and compare known events with your progress.

## Run on Windows (Python 3.11)
Double-click `setup.bat`, or in PowerShell:

    py -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm
    python -m nltk.downloader wordnet
    python ml.py        # train
    python app.py       # open http://127.0.0.1:5000
    python -m pytest    # tests

## Method
NLTK normalisation and lemmatisation, then TF-IDF (1-2 grams), then Logistic Regression, Linear SVM or Random Forest.
The best model is chosen by 5-fold cross-validation on the training split. spaCy and TextBlob output is shown as explanation; it is not a classifier feature.
`dataset/events.csv` holds episode events. A character name plus an event keyword is compared with your progress.

## Dataset and expansion
`dataset/sample_dataset.csv`: 54 synthetic, AI-written sentences (18 per class). Not collected from real users.
To add data, append rows with the same columns (label: SAFE, POTENTIAL_SPOILER, CONFIRMED_SPOILER), record the source and its licence in `source`, respect site terms, then run `python ml.py`.
Event entries come from general knowledge: verify them before relying on them.

## Limitations
Scores are preliminary and low because the data is tiny. Context matching is simple word matching and misses indirect spoilers.
Spoiler categories exist only for events in events.csv. Blur is visual only.

## Future work
GloVe experiment, more labelled data, richer knowledge base, settings page, licensed-data importer.

## Screenshots
Add your own here.
