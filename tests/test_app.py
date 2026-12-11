import os, sys, tempfile
sys.path.insert(0, "."); os.environ["DATABASE_URL"] = "sqlite:///" + tempfile.mktemp()
import pytest, nlp, ml
from app import app

@pytest.fixture(scope="session", autouse=True)
def trained():
    ml.train(); app.config.update(TESTING=True, WTF_CSRF_ENABLED=False)

def test_nlp():
    assert "cannot" in nlp.preprocess("I can't!")
    assert len(nlp.sentences("Hi there. Bye now.")) == 2
    assert nlp.linguistics("Walter White lives in Albuquerque.")["entities"]
    assert nlp.linguistics("I love it")["polarity"] > 0

def test_data_and_model():
    assert set(ml.load_data().label) == set(ml.LABELS)
    label, conf = ml.predict(["The hero dies"])[0]
    assert label in ml.LABELS and 0 <= conf <= 1

def test_context():
    assert nlp.context_check("Hank dies.", "Breaking Bad", 2, 5)[0] == "ahead"
    assert nlp.context_check("Hank dies.", "Breaking Bad", 5, 16)[0] == "watched"
    assert nlp.context_check("Hank dies.", "Other", 1, 1)[0] == "unknown"

def test_flow():
    c = app.test_client()
    assert c.get("/").status_code == 302
    c.post("/auth", data={"name": "u", "password": "secret1", "action": "register"})
    c.post("/watchlist", data={"title": "Breaking Bad", "season": 2, "episode": 5})
    assert b"Breaking Bad" in c.get("/watchlist").data
    assert b"Paste some text" in c.post("/analyze", data={"text": " "}).data
    page = c.post("/analyze", data={"text": "Walter dies at the end.", "watch": 1}, follow_redirects=True).data
    assert b'class="hide"' in page
    for url in ("/", "/history", "/performance", "/analyze"):
        assert c.get(url).status_code == 200
    c.post("/watchlist", data={"id": 1, "delete": 1}); c.post("/history", data={"id": 1})
    assert c.get("/result/1").status_code == 404
