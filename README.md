# Promptify

**Predict how long an LLM's answer will be, and improve your prompt before you send it.**

> 🚧 **Status: v0.1, under active development.** The token counter works today.
> The ML predictor, web app and prompt improver are being built in the open.
> See the [roadmap](#roadmap).

## Why this exists

LLM APIs bill by tokens, and the *response* (output tokens) is usually the
expensive, unpredictable part. Plain token counters only measure the size of
your **prompt**. Promptify aims to answer the harder questions:

- **How long will the answer be, and what will it cost?**
- **Can I word my prompt better, and what does that change?**

## Features

| Feature | Status |
|---|---|
| Count input tokens for a prompt | ✅ Done |
| Context-window usage (%) | ✅ Done |
| ML prediction of output tokens (as a range, not a single number) | 🔜 In progress |
| Estimated cost per model | 🔜 Planned |
| Web app (Streamlit) | 🔜 Planned |
| Prompt "beautifier": messy prompt → clear, structured prompt | 🔜 Planned (v2) |
| Chat with an LLM and compare predicted vs. actual tokens | 🔜 Planned (v2) |

## How it works

```
Your prompt ─► Tokenizer ─► Feature extraction ─► ML model ─► predicted output tokens (range)
                                                              + cost + context usage
```

## Quick start

```bash
git clone https://github.com/YOUR-USERNAME/promptify.git
cd promptify

python -m venv .venv
# Windows:    .venv\Scripts\activate
# Mac/Linux:  source .venv/bin/activate

pip install -r requirements.txt
pip install -e .

python -m promptify.tokens
```

Or use it in Python:

```python
from promptify.tokens import count_tokens

print(count_tokens("Explain database normalization in simple words."))
```

## Project structure

```
promptify/
├── src/promptify/     # main code (tokenizer, features, model)
├── app/               # web app (planned)
├── tests/             # automated tests (planned)
├── data/              # datasets (not stored in the repo)
├── models/            # trained models
├── requirements.txt
└── pyproject.toml
```

## Roadmap

- [x] Project setup, token counter
- [ ] Load and clean a chat dataset (prompt + response pairs)
- [ ] Feature extraction
- [ ] Baseline and ML models, with honest evaluation
- [ ] Prediction function with ranges
- [ ] Streamlit web app
- [ ] Tests, Docker, CI, live demo
- [ ] v2: prompt beautifier and LLM chat with predicted-vs-actual tracking

## Data

Training data will come from public chat datasets (planned: LMSYS-Chat-1M,
which requires accepting its terms on Hugging Face). Datasets are **not**
included in this repository; scripts will download them.

## Limitations

- Response length varies even for the same prompt, so predictions are
  **estimates with a range**, not exact values.
- Token counts use one tokenizer (OpenAI's `o200k_base`). Other providers'
  tokenizers count slightly differently.

## Tech stack

Python, tiktoken, pandas, scikit-learn, XGBoost, Streamlit, pytest

## Author

**YOUR NAME** · [GitHub](https://github.com/YOUR-USERNAME) · [LinkedIn](https://linkedin.com/in/YOUR-PROFILE)