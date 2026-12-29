# AI Engineering Learning

Slides and demo code from a six-session introduction to AI engineering, from classic machine learning to large language models (LLMs) and how to ship them responsibly.

Each session is a one-hour talk with a live demo, followed by a take-home assignment. Every session folder holds that session's slides as a PDF and its demo code.

## Sessions

| # | Folder | Topic | What the demo shows |
|---|--------|-------|---------------------|
| 1 | [`Session_1`](Session_1) | What machine learning is | Training a first model with scikit-learn, train/test split, overfitting |
| 2 | [`Session_2`](Session_2) | Data, features and model evaluation | Pipelines, cross-validation, data leakage, choosing metrics |
| 3 | [`Session_3`](Session_3) | Neural networks and deep learning | Training a small PyTorch network on handwritten digits, loss curves, its mistakes |
| 4 | [`Session_4`](Session_4) | Embeddings, transformers and LLMs | Part A: semantic search with sentence embeddings. Part B: prompting an LLM for structured JSON |
| 5 | | RAG and agents | *Coming soon* |
| 6 | | Testing, deployment and responsible AI | *Coming soon* |

## Setup

You need Python 3.12 or later.

```bash
git clone https://github.com/YOUR-USERNAME/ai_engineering_learning.git
cd ai_engineering_learning
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install scikit-learn matplotlib numpy torch sentence-transformers anthropic
```

### Claude API access (Session 4 Part B)

The LLM demo calls the Claude API. The simplest way to sign in on your own machine is Anthropic's `ant` command-line tool. With it you don't need an API key:

```bash
brew install anthropics/tap/ant    # Mac; see Anthropic's CLI docs for Linux and Windows
ant auth login
```

Alternatively, set an API key as the `ANTHROPIC_API_KEY` environment variable. Never commit a key to this repository.

## Running a demo

Run each demo from the top of the repository:

```bash
python Session_1/Demo.py
python Session_2/Demo.py
python Session_3/Demo.py
python Session_4/Demo_Part_A.py
python Session_4/Demo_Part_B.py
```

The first run of Sessions 3 and 4 downloads a dataset or model, so it takes longer.

## Learn more

These sources are free:

- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)
- [3Blue1Brown: Neural networks and LLMs](https://www.3blue1brown.com/topics/neural-networks)
- [Anthropic prompt engineering guide](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices)