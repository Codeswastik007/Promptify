# Promptify

**Predict how long an LLM's answer will be, and what it will cost, before you send the prompt.**

> **Status: v0.2.** The predictor and the web app work. The LLM chat and the
> prompt improver are next. See the [roadmap](#roadmap).

<!-- After running the app, save a screenshot as docs/app_screenshot.png and uncomment the next line.
![Promptify app](docs/app_screenshot.png)
-->

## Why this exists

LLM APIs bill by tokens, and the *answer* (output tokens) is usually the
expensive, unpredictable part. Ordinary token counters only measure your
**prompt**. Promptify learns from real conversations to estimate how long the
**answer** will be, with a range, so you can plan cost and context space first.

## What it does

| Feature | Status |
|---|---|
| Count input tokens and context-window usage | Done |
| ML prediction of the answer length, with an 80% range | Done |
| Cost estimate (you enter your provider's prices) | Done |
| Streamlit web app | Done |
| Prompt improver: messy prompt to a clearer, structured prompt | Planned |
| Chat with a local LLM (Ollama) and compare predicted vs actual tokens | Planned |

## Results

Evaluated on 3,000 prompts that were never used for training or tuning
(full output in [`reports/evaluation.txt`](reports/evaluation.txt)).

| Model | Average error (tokens) | Better than the fair baseline |
|---|---|---|
| Baseline: always guess the overall median | 129.4 | n/a |
| **Fair baseline: guess each chatbot's median** | **116.9** | 0% |
| Ridge, chatbot name hidden | 84.9 | 27% |
| **Ridge (the saved model)** | **79.3** | **32%** |
| XGBoost | 80.0 | 32% |

- The prompt's wording carries most of the signal: hiding the chatbot's name
  still leaves a 27% improvement.
- The 80% prediction ranges contained the real length 80.8% of the time.
- Ridge and XGBoost scored almost the same, so the simpler ridge model is used.

![Response lengths](reports/figures/response_length_histogram.png)

## Try it

```bash
git clone https://github.com/Codeswastik007/promptify.git
cd promptify

python -m venv .venv
# Windows:    .venv\Scripts\activate
# Mac/Linux:  source .venv/bin/activate

pip install -r requirements.txt
pip install -e .

streamlit run app/streamlit_app.py
```

The repository includes the trained model, so the app works right away.
From the terminal:

```bash
python -m promptify.predict "Write a short story about a dragon" --chatbot vicuna-13b
```

### Reproduce the training

The training data (LMSYS-Chat-1M) is gated: create a free Hugging Face account,
accept the dataset's terms, and log in with `hf auth login`.

```bash
python -m promptify.data              # download prompt/answer pairs
python -m promptify.prepare           # count tokens
python -m promptify.explore           # charts and baseline
python -m promptify.train             # compare models on the validation set
python -m promptify.final_evaluation  # honest scores on the test set
python -m promptify.export_model      # save the final model
pytest                                # run the tests
```

## How it works

```
Prompt -> token count + 20 hand-made features + TF-IDF words + chatbot name
       -> ridge model (learns on log-lengths) -> predicted answer length
       -> range calibrated on held-out data -> cost, context usage, warnings
```

## Project structure

```
promptify/
├── app/streamlit_app.py     # the web app
├── src/promptify/           # tokens, data, features, models, evaluation, prediction
├── tests/                   # automated tests
├── models/                  # the trained model
├── reports/                 # evaluation results and charts
├── requirements.txt
└── pyproject.toml
```

## Limitations

- **Answer length is noisy.** The same prompt can get a short or a long answer,
  so predictions come with a wide range, not a precise number.
- **Trained on older chatbots** (Vicuna, Koala, Claude 1 and others). Numbers for
  newer models are rough guides.
- **Answers in the training data were mostly cut off near 450 tokens**, so long
  answers are predicted too short.
- **The ranges are uneven between chatbots:** about 87% coverage for vicuna-13b
  but only 54% for llama-13b.
- Tokens are counted with OpenAI's `o200k_base` tokenizer. Other providers'
  tokenizers count slightly differently.

## Roadmap

- [x] Data pipeline, features and honest evaluation
- [x] Prediction function with ranges
- [x] Streamlit web app
- [ ] Tests in CI (GitHub Actions) and Docker
- [ ] Prompt improver (rewrite a messy prompt, then score the rewrite)
- [ ] Local LLM chat via Ollama, logging predicted vs actual tokens
- [ ] Per-chatbot range calibration
- [ ] A dataset generated from one known local model, with no length cut-off
- [ ] Live demo

## Data

Training data comes from [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m)
(English conversations, first question and first answer only, repeated prompts
removed). The dataset is **not** included in this repository.

## Tech stack

Python, tiktoken, pandas, scikit-learn, XGBoost, Streamlit, matplotlib, pytest

## Author

**YOUR NAME** · [GitHub](https://github.com/Codeswastik007) · [LinkedIn](https://linkedin.com/in/YOUR-PROFILE)