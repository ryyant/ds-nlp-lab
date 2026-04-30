# ds-nlp-lab

A self-contained NLP toolkit for text preprocessing, analysis, and vectorization. Built on NLTK, spaCy, scikit-learn, and HuggingFace Transformers.

## Features

| Module | Class | What it does |
|---|---|---|
| `cleaner` | `TextCleaner` | Strip HTML, URLs, punctuation, and extra whitespace |
| `tokenizer` | `Tokenizer` | Word and sentence tokenization (NLTK or spaCy) |
| `normalizer` | `TextNormalizer` | Stemming (Snowball) and lemmatization |
| `stopwords` | `StopwordRemover` | Remove common stopwords |
| `pos_tagger` | `PosTagger` | Part-of-speech tagging |
| `ner` | `NERExtractor` | Named entity recognition (spaCy or BERT) |
| `sentiment` | `SentimentAnalyzer` | Sentiment classification via DistilBERT |
| `vectorizer` | `TextVectorizer` | BoW, TF-IDF, or sentence-transformer embeddings |
| `pipeline` | `NLPPipeline` | Chain any of the above steps into one callable |

## Quickstart

```bash
# Set up environment and launch Jupyter
./run.sh
```

`run.sh` creates a virtual environment, installs all dependencies, downloads required NLTK data and the spaCy `en_core_web_sm` model, then opens Jupyter at `notebooks/`.

See `notebooks/demo.ipynb` for worked examples.

## Usage

### Preprocessing pipeline

```python
from basic_nlp.pipeline import NLPPipeline

pipe = NLPPipeline(["clean", "tokenize", "remove_stopwords", "lemmatize"])
pipe.run("Some <b>HTML</b> text to process!")
# ['html', 'text', 'process']
```

Available steps: `clean`, `tokenize`, `remove_stopwords`, `stem`, `lemmatize`.

### Sentiment analysis

```python
from basic_nlp.sentiment import SentimentAnalyzer

sa = SentimentAnalyzer()
sa.analyze("This library is fantastic!")
# {'label': 'POSITIVE', 'score': 0.9998}
```

### Named entity recognition

```python
from basic_nlp.ner import NERExtractor

# spaCy backend (default)
ner = NERExtractor(backend="spacy")
ner.extract("Apple was founded by Steve Jobs in Cupertino.")

# Transformer backend
ner = NERExtractor(backend="transformers")
```

### Vectorization

```python
from basic_nlp.vectorizer import TextVectorizer

# TF-IDF (default)
vec = TextVectorizer(method="tfidf")
X = vec.fit_transform(corpus)

# Dense sentence embeddings
vec = TextVectorizer(method="transformer")
embeddings = vec.embed(corpus)  # numpy array, shape (n, 384)
```

## Requirements

- Python 3.9+
- See `requirements.txt` for pinned package versions

## Running a custom script

```bash
./run.sh python my_script.py
```

Any arguments passed to `run.sh` are forwarded directly after environment setup.
