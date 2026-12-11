import os, json
from flask import Flask, render_template, request, redirect, url_for, flash, abort
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_wtf import CSRFProtect
from werkzeug.security import generate_password_hash, check_password_hash
import nlp, ml

app = Flask(__name__)
app.config.update(SECRET_KEY=os.getenv("SECRET_KEY") or os.urandom(32),
                  SQLALCHEMY_DATABASE_URI=os.getenv("DATABASE_URL", "sqlite:///shield.db"),
                  MAX_CONTENT_LENGTH=100_000)
db = SQLAlchemy(app); CSRFProtect(app); login = LoginManager(app); login.login_view = "auth"

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(40), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
class Watch(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=False)
    title = db.Column(db.String(100)); season = db.Column(db.Integer); episode = db.Column(db.Integer)
class History(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=False)
    text = db.Column(db.Text); verdict = db.Column(db.String(30)); results = db.Column(db.JSON)

@login.user_loader
def load_user(i):
    return db.session.get(User, int(i))

def analyze(text, watch=None, sensitivity="normal"):
    sents = nlp.sentences(text); out = []
    for s, (label, conf) in zip(sents, ml.predict(sents)):
        status, note = nlp.context_check(s, watch.title, watch.season, watch.episode) if watch else (None, "")
        why = f"Classifier: {label} ({conf:.0%})."
        if status == "ahead":
            label = "CONFIRMED_SPOILER"
        elif status == "watched":
            label = "SAFE"
        elif label == "SAFE" and sensitivity == "high" and conf < 0.6:
            label = "POTENTIAL_SPOILER"
        elif label == "POTENTIAL_SPOILER" and sensitivity == "low" and conf < 0.6:
            label = "SAFE"
        out.append({"text": s, "label": label, "confidence": round(conf, 2),
                    "why": f"{why} {note}", **nlp.linguistics(s)})
    return out

def own(model, i):
    row = db.session.get(model, i)
    if not row or row.user_id != current_user.id:
        abort(404)
    return row

def mine(model):
    return model.query.filter_by(user_id=current_user.id).order_by(model.id.desc())

@app.route("/auth", methods=["GET", "POST"])
def auth():
    if request.method == "POST":
        name, pw = request.form["name"].strip()[:40], request.form["password"]
        user = User.query.filter_by(name=name).first()
        if request.form["action"] == "register":
            if user or not name or len(pw) < 6:
                flash("Choose an unused name and a password of 6+ characters.")
                return redirect(url_for("auth"))
            user = User(name=name, password=generate_password_hash(pw)); db.session.add(user); db.session.commit()
        if user and check_password_hash(user.password, pw):
            login_user(user); return redirect(url_for("home"))
        flash("Wrong name or password.")
    return render_template("auth.html")

@app.post("/logout")
def logout():
    logout_user(); return redirect(url_for("auth"))

@app.route("/")
@login_required
def home():
    rows = mine(History).all()
    labels = [r["label"] for h in rows for r in h.results]
    return render_template("home.html", total=len(rows), counts={l: labels.count(l) for l in ml.LABELS}, rows=rows[:5])

@app.route("/analyze", methods=["GET", "POST"])
@login_required
def analyzer():
    if request.method == "POST":
        text = request.form.get("text", "").strip()[:5000]
        if not text:
            flash("Paste some text first.")
        else:
            wid = request.form.get("watch", type=int)
            res = analyze(text, own(Watch, wid) if wid else None, request.form.get("sensitivity", "normal"))
            verdict = max((r["label"] for r in res), key=ml.LABELS.index)
            h = History(user_id=current_user.id, text=text, verdict=verdict, results=res)
            db.session.add(h); db.session.commit()
            return redirect(url_for("result", i=h.id))
    return render_template("analyze.html", watches=mine(Watch).all())

@app.route("/result/<int:i>")
@login_required
def result(i):
    return render_template("result.html", h=own(History, i))

@app.route("/watchlist", methods=["GET", "POST"])
@login_required
def watchlist():
    if request.method == "POST":
        f = request.form; wid = f.get("id", type=int)
        w = own(Watch, wid) if wid else Watch(user_id=current_user.id, title=f["title"].strip()[:100])
        if f.get("delete"):
            db.session.delete(w)
        else:
            w.season = max(f.get("season", 0, type=int), 0); w.episode = max(f.get("episode", 0, type=int), 0)
            db.session.add(w)
        db.session.commit(); return redirect(url_for("watchlist"))
    return render_template("watchlist.html", rows=mine(Watch).all())

@app.route("/history", methods=["GET", "POST"])
@login_required
def history():
    if request.method == "POST":
        db.session.delete(own(History, request.form.get("id", type=int))); db.session.commit()
        return redirect(url_for("history"))
    q = mine(History); f = request.args.get("filter")
    return render_template("history.html", rows=(q.filter_by(verdict=f) if f else q).all(), labels=ml.LABELS)

@app.route("/performance")
@login_required
def performance():
    return render_template("performance.html", m=json.load(open("models/metrics.json")))

with app.app_context():
    db.create_all()
if __name__ == "__main__":
    if not os.path.exists("models/best.joblib"):
        ml.train()
    app.run(debug=False)
