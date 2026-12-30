# IT Support Recommender with local RAG

**Xamk Applied AI course project · Ashfaq Khan · December 2026**

A local Streamlit app for finding relevant IT troubleshooting guides and comparing traditional keyword retrieval with semantic retrieval and source-validated RAG. Built as an educational prototype with AI coding assistance; I chose the IT-support scenario, set it up on my Windows laptop, and verified the displayed VPN instructions against their cited guide. No API key, real employee data, or model training required.

[Portfolio case study](https://ashfaqkhan.vercel.app/projects/it-support-recommender) · [Architecture diagram](Architecture_Overview.pdf) · [Recorded test evidence](TEST_EVIDENCE.txt)

## Demo

![Streamlit app comparing keyword recommendations with a source-validated VPN answer](Verified_Live_RAG.png)

## Retrieval results

| Hand-written test set | Keyword retrieval: first / top 3 | Semantic retrieval: first / top 3 |
|---|---:|---:|
| 34 starter questions | 32/34 · 33/34 | 34/34 · 34/34 |
| 12 new paraphrases | 8/12 · 9/12 | 11/12 · 12/12 |

These are small, hand-written sample sets, not real helpdesk tickets or an independent benchmark. Correct retrieval is not the same as answer correctness. Twenty automated tests passed in the recorded development run; the VPN demo was also verified on Windows. The application rejects invalid guide or step references, but can still select the wrong guide.

## Repository structure

- `app.py`: Streamlit UI.
- `core.py`: keyword baseline; `rag.py`: local Ollama retrieval and generation.
- `evaluate.py`: matched retrieval evaluation.
- `data/`: 18 sample guides and the test queries.
- `tests/`: automated retrieval and response-validation tests.
- `tools/`: offline demo builder.
- `OPEN_OFFLINE_BACKUP.html`: keyword-only fallback; not a live RAG demo.

## Start here (Windows)

1. Clone this repository or download its ZIP from GitHub and extract it. Open the project folder.
2. Double-click **START_DEMO.cmd**. Keep the black window open. The first run installs Python packages (internet needed). If the browser does not open automatically, go to **http://localhost:8501**. Python 3.12 or 3.13 is recommended.
3. Install and open [Ollama for Windows](https://ollama.com/download/windows), then double-click **SET_UP_RAG.cmd**. Keep Ollama open. This downloads all-minilm and Qwen2.5 1.5B once, roughly 1 GB of model files in addition to the Ollama installation. The app and models run locally after setup.
4. In Live demo, click **VPN** then **Generate RAG answer**. Wait for the first answer, open its cited guide, and check one of the model's steps against the guide. Take a screenshot of your working app.
5. Open **Testing & limitations**, click **Compare semantic retrieval on the same questions**, then capture your actual results. See **Architecture_Overview.pdf** for the system design.

If Python is not installed, get it from https://www.python.org/downloads/windows/. If you already have Python but prefer PowerShell, open it in the extracted project folder and paste:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If only the Python Launcher is available, change the first command to `py -3.12 -m venv .venv` (or `py -3.13`). To set up the models manually in a second terminal:

```powershell
ollama pull all-minilm
ollama pull qwen2.5:1.5b
ollama list
```

## From scratch on macOS/Linux

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

For RAG, run Ollama locally on port 11434 and pull the same two models.

## Reproduce the test results

Double-click **TEST_PROJECT.cmd** once the app is installed, or, from PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe evaluate.py --semantic
```

The last command needs all-minilm but not Qwen. Hit@1 checks whether the expected guide is first. Hit@3 checks whether it appears anywhere in the top three. Neither measures whether the generated answer is correct. Both methods are tested on the same 34 starter questions and on a separate set of 12 fresh paraphrases, not used to edit the guide library or tune retrieval. Both sets are hand-written for this demo, not an independent or real-world benchmark.

## What happens to a question?

- **Course method** (`core.py`): count words in guide titles, symptoms and keywords with scikit-learn CountVectorizer, compare question and guide vectors with cosine similarity, show up to three positive matches.
- **RAG** (`rag.py`): all-minilm embeds those same guide descriptions and the question, cosine similarity ranks them, and Qwen receives the top three guides' full troubleshooting steps. The app displays the generated answer and retrieved guides. It skips generation when the highest semantic cosine score is below 0.30; this is a demo heuristic, not a calibrated confidence measure. The cutoff does not change retrieval evaluation. Generation is extractive: Qwen selects one retrieved guide and orders its numbered steps. The app validates both IDs and step numbers and renders only the original wording, not arbitrary model text. Even valid quoted steps may be a poor answer if the wrong guide is selected.
- **Testing** (`evaluate.py`): both retrievers use the same expected guide IDs. The generated answer is evaluated separately by reading it against its sources.
- **Data** (`data/`): 18 educational IT troubleshooting guides plus 34 starter questions and 12 new hand-written paraphrases. Not official company advice. Do not enter real passwords, MFA codes or confidential tickets.

## If something fails just before the showcase

- **Ollama unreachable:** open the Windows Ollama app. Run `ollama list` and check for both models.
- **Generation slow:** warm it up before class with one VPN query. If it still stalls but all-minilm works, demonstrate **Search by meaning** and clearly say that is retrieval only, not a live generated answer.
- **Python setup fails:** open the included offline browser backup. It performs the course method only. Do not present it as RAG.
- **Offline after a first successful setup:** the main app and installed models do not require internet. Do not leave package or model downloads until class.
