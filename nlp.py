"""NLP pipeline (NLTK, spaCy, TextBlob) and viewing-progress context engine."""
import re, csv, nltk, spacy
from nltk.stem import WordNetLemmatizer, PorterStemmer
from textblob import TextBlob

CONTRACTIONS = {"can't": "cannot", "won't": "will not", "n't": " not", "'re": " are",
                "'ll": " will", "'ve": " have", "'m": " am"}
try:
    nlp = spacy.load("en_core_web_sm"); HAS_MODEL = True
except OSError:
    nlp = spacy.blank("en"); nlp.add_pipe("sentencizer"); HAS_MODEL = False

def preprocess(text, stem=False):
    t = text.lower().replace("’", "'")
    for a, b in CONTRACTIONS.items():
        t = t.replace(a, b)
    words = re.findall(r"[a-z0-9]+", t)   # tokenise and drop punctuation
    try:
        lem = WordNetLemmatizer(); words = [lem.lemmatize(lem.lemmatize(w), "v") for w in words]
    except LookupError:
        pass  # run: python -m nltk.downloader wordnet
    if stem:
        words = [PorterStemmer().stem(w) for w in words]
    # stopwords are kept on purpose: "not", "he", "at the end" matter for spoilers
    return " ".join(words)

def sentences(text):
    return [s.text.strip() for s in nlp(text).sents if s.text.strip()]

def linguistics(s):
    d = nlp(s); blob = TextBlob(s).sentiment
    return {"entities": [(e.text, e.label_) for e in d.ents],
            "verbs": [t.lemma_ for t in d if t.pos_ == "VERB"],
            "pos": [(t.text, t.pos_) for t in d],
            "dependencies": [(t.text, t.dep_, t.head.text) for t in d],
            "noun_phrases": [c.text for c in d.noun_chunks] if HAS_MODEL else [],
            "polarity": round(blob.polarity, 2), "subjectivity": round(blob.subjectivity, 2)}

def load_events():
    with open("dataset/events.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def context_check(sentence, show, season, episode):
    """Returns (status, message). status: ahead, watched, unknown or None."""
    if not show:
        return None, ""
    events = [e for e in load_events() if e["show"].lower() == show.lower()]
    if not events:
        return "unknown", f"No reference data for {show}; progress could not be checked."
    low = sentence.lower()
    for e in events:
        has = lambda col: any(re.search(rf"\b{w}\b", low) for w in e[col].split(";"))
        if has("characters") and has("keywords"):
            ep = (int(e["season"]), int(e["episode"]))
            where = f"S{ep[0]}E{ep[1]}: {e['category']}"
            if ep > (season, episode):
                return "ahead", f"Matches an event beyond your progress ({where})."
            return "watched", f"Matches an event you have already watched ({where})."
    return "unknown", "No known event matched; this is not proof the sentence is safe."
