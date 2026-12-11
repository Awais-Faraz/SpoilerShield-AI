# 🛡️ SpoilerShield AI
### Intelligent Spoiler Detection & Blocking Using Natural Language Processing and Machine Learning

<p align="center">
  <strong>Protect Your Entertainment Experience. Enjoy Every Story Without Unwanted Spoilers.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python" />
  <img src="https://img.shields.io/badge/Flask-Web%20Application-black?logo=flask" />
  <img src="https://img.shields.io/badge/NLP-spaCy%20%7C%20NLTK-green" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange" />
  <img src="https://img.shields.io/badge/Database-SQLite-blue" />
  <img src="https://img.shields.io/badge/Status-Active-success" />
</p>

---

## 📌 Overview

**SpoilerShield AI** is an intelligent, NLP-powered web application designed to identify unwanted movie and television series spoilers using Natural Language Processing (NLP) and Machine Learning.

Whether someone is discussing a major plot twist, revealing a character's death, or sharing an unexpected ending, SpoilerShield AI analyzes textual content sentence by sentence and classifies it according to its potential spoiler level.

Unlike traditional keyword-based filtering systems, this project combines linguistic analysis, TF-IDF feature extraction, and supervised machine learning to understand patterns in entertainment-related discussions.

The application also includes a watchlist and episode-progress feature that can compare text against a small database of known story events.

**Our mission is simple: Let people enjoy stories without having their experience ruined by unwanted spoilers.**

## 🎯 Problem Statement

People regularly encounter unwanted spoilers while browsing online discussions, movie reviews, social media posts, and entertainment forums.

Traditional spoiler blockers often rely on predefined keywords and cannot effectively distinguish between ordinary discussions and actual plot revelations.

For example:

- "This movie has incredible cinematography." — Safe
- "Wait until you see the final episode." — Potential Spoiler
- "The detective turns out to be the killer." — Confirmed Spoiler

SpoilerShield AI aims to address this problem through NLP-based text analysis and machine learning classification.

## ✨ Key Features

- **Intelligent Spoiler Detection:** Classifies text into three spoiler categories.
- **Sentence-Level Analysis:** Analyzes individual sentences instead of treating an entire paragraph as one classification.
- **NLP Processing:** Uses NLTK and spaCy for linguistic processing and entity extraction.
- **Sentiment Analysis:** Uses TextBlob to calculate polarity and subjectivity as supplementary information.
- **Machine Learning Models:** Implements Logistic Regression, Linear SVM, and Random Forest.
- **Watchlist Management:** Allows users to track movies and television series.
- **Episode Progress Tracking:** Records season and episode progress.
- **Context-Aware Checking:** Compares selected text against known story events.
- **Automatic Spoiler Blurring:** Hides flagged content in the results interface until the user reveals it.
- **Analysis History:** Stores previous analyses for authenticated users.
- **Model Performance Dashboard:** Displays classification metrics and model evaluation.
- **User Authentication:** Provides registration and login functionality.

## 🧠 NLP Architecture

SpoilerShield AI uses a modular Natural Language Processing pipeline.

```text
                USER TEXT INPUT
                       |
                       v
              TEXT PREPROCESSING
                    NLTK
                       |
                       v
              LINGUISTIC ANALYSIS
                   spaCy
                       |
                       v
             SENTIMENT ANALYSIS
                  TextBlob
                       |
                       v
              TF-IDF FEATURE EXTRACTION
                       |
                       v
              MACHINE LEARNING
                       |
          +------------+------------+
          |            |            |
          v            v            v
      Logistic       Linear      Random
     Regression        SVM        Forest
          |            |            |
          +------------+------------+
                       |
                       v
                SPOILER RESULTS
                       |
          +------------+------------+
          |            |            |
          v            v            v
         SAFE       POTENTIAL    CONFIRMED
                    SPOILER       SPOILER
```

### NLP Technologies

| Technology | Purpose |
|---|---|
| NLTK | Text normalization, tokenization and lemmatization |
| spaCy | Named Entity Recognition and linguistic analysis |
| TextBlob | Sentiment polarity and subjectivity |
| Scikit-learn | Machine learning classification |
| TF-IDF | Text feature extraction |
| GloVe | Planned word-embedding experiment |

**Technical note:** In the current implementation, spaCy and TextBlob provide supplementary linguistic information. The trained classifier uses TF-IDF features rather than treating sentiment scores or named entities as classifier inputs.

## 🤖 Machine Learning Models

Three supervised classification models are implemented and evaluated:

1. Logistic Regression
2. Linear Support Vector Machine (SVM)
3. Random Forest

### Classification Categories

| Label | Description |
|---|---|
| SAFE | Ordinary discussion without an identified spoiler |
| POTENTIAL_SPOILER | Hints or suspicious plot-related statements |
| CONFIRMED_SPOILER | Direct plot revelations |

### Model Evaluation

The initial training dataset contains 54 synthetic examples, with 18 examples per class.

The following results were obtained during the initial experiment:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 42.86% | 42.77% |
| Linear SVM | 42.86% | 42.77% |
| Random Forest | 35.71% | 30.20% |

**Best selected model:** Logistic Regression

The model selection uses five-fold cross-validation on the training split.

These are preliminary results from a very small synthetic dataset, not evidence of production-level accuracy. Expanding and independently validating the dataset is an important part of future development.

## 📂 Dataset

The project currently includes:

- `sample_dataset.csv` — 54 synthetic, AI-written text examples.
- `events.csv` — A small collection of manually specified story-event references for context checking.

Dataset classes:

- SAFE
- POTENTIAL_SPOILER
- CONFIRMED_SPOILER

Each dataset entry includes text and classification information, with additional metadata such as content type, spoiler category, source, and confidence.

The current dataset is intended for experimentation and initial model development.

Contributions of additional reviewed and properly licensed examples are welcome.

## 🛠️ Technology Stack

**Backend**
- Python
- Flask
- Flask-SQLAlchemy
- Flask-Login
- Flask-WTF

**Artificial Intelligence & NLP**
- NLTK
- spaCy
- TextBlob
- Scikit-learn

**Data Science**
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Joblib

**Frontend**
- HTML5
- CSS3
- JavaScript
- Bootstrap-based styling

**Database**
- SQLite

## 📁 Project Structure

```text
SpoilerShield-AI/
│
├── app.py
├── ml.py
├── nlp.py
├── requirements.txt
├── README.md
├── setup.bat
│
├── dataset/
│   ├── sample_dataset.csv
│   └── events.csv
│
├── models/
│   ├── best.joblib
│   └── metrics.json
│
├── static/
│   ├── style.css
│   └── confusion.png
│
├── templates/
│   ├── base.html
│   ├── home.html
│   ├── auth.html
│   ├── analyze.html
│   ├── result.html
│   ├── watchlist.html
│   ├── history.html
│   └── performance.html
│
└── tests/
    └── test_app.py
```

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.11 or compatible Python installation.
- Git.
- Windows, Linux, or macOS.

### 1. Clone the repository

```bash
git clone https://github.com/Awais-Faraz/SpoilerShield-AI.git
```

### 2. Navigate to the project

```bash
cd SpoilerShield-AI
```

### 3. Create a virtual environment

Windows PowerShell:

```powershell
py -3.13 -m venv venv
```

### 4. Activate the environment

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Download NLP resources

Install the spaCy English language model:

```bash
python -m spacy download en_core_web_sm
```

Download the required NLTK resources:

```bash
python -m nltk.downloader wordnet
```

### 7. Train the Machine Learning models

```bash
python ml.py
```

This trains and evaluates the available classifiers, selects the best model using cross-validation, and saves the trained model and evaluation results.

### 8. Launch the application

```bash
python app.py
```

Open your browser:

```text
http://127.0.0.1:5000
```

## 🧪 Testing

Run the automated test suite:

```bash
python -m pytest -v
```

The tests cover:

- NLP preprocessing.
- Sentence segmentation.
- Entity extraction.
- Sentiment analysis.
- Dataset validation.
- Model prediction.
- Viewing-progress context checks.
- Authentication and application workflows.

## 🔮 Future Roadmap

SpoilerShield AI is an evolving project. Planned improvements include:

- Larger, manually reviewed and properly licensed spoiler datasets.
- GloVe-based word-embedding experiments.
- Advanced contextual spoiler detection.
- More comprehensive character and plot-event knowledge bases.
- Improved episode-aware spoiler identification.
- Browser extension for Chrome and Edge.
- Reddit and YouTube discussion protection where platform access permits.
- More advanced sensitivity controls.
- Improved multilingual spoiler detection.
- Model optimization and independent benchmarking.

## ⚠️ Current Limitations

- The initial dataset is small and synthetic.
- Classification performance is preliminary.
- Event-based context checking relies on a limited manually specified dataset and simple matching rules.
- Indirect and context-dependent spoilers may not be detected reliably.
- Automatic blurring currently applies to the web application's analysis results, not all external websites.
- GloVe integration and browser extension support are planned rather than implemented features.

## 🤝 Contributions

Contributions, suggestions, and improvements are welcome.

If you would like to contribute:

1. Fork this repository.
2. Create a feature branch.
3. Implement your improvement.
4. Test your changes.
5. Submit a pull request.

Please ensure that contributed datasets have appropriate licensing and documented sources.

## 👨‍💻 Developer

**Awais Faraz**

AI Student | Python Developer | NLP & Machine Learning Enthusiast

GitHub: https://github.com/Awais-Faraz

Project Repository:

https://github.com/Awais-Faraz/SpoilerShield-AI

---

<p align="center">
  <strong>🛡️ SpoilerShield AI</strong>
  <br/>
  <em>Because Every Story Deserves a Surprise.</em>
</p>
