# Yojana Sahayak (योजना सहायक) — Voice Edition

> **"Ask in your language. Hear only what's verified."**  
> *अपनी भाषा में पूछें · केवल सत्यापित जानकारी सुनें*

Yojana Sahayak is a voice-first assistant for Indian government welfare schemes. Users ask by voice or text in **Hindi** or **English**. The system retrieves curated scheme information, generates a short answer from it, checks every sentence of that answer with a Natural Language Inference (NLI) model, and speaks only answers whose sentences are all verified. If an answer cannot be verified, it says so instead of guessing.

Built by **Akriti Sengar** and **Bhawna Rani** for the Gnani AI challenge.

## Why this exists

A language model can sound confident and still be wrong. For welfare schemes, a wrong answer about eligibility or payment can cost someone a benefit. This project adds a verification step between the model and the user, so only answers supported by the retrieved scheme text are read out.

## Key features

- **Voice-first, bilingual:** speak in Hindi, Hinglish or English using **Gnani Prisma v3.0** speech-to-text.
- **Grounded retrieval (RAG):** multilingual semantic search over 20 schemes with `intfloat/multilingual-e5-base` embeddings and a FAISS index.
- **Sentence-level NLI verification:** `mDeBERTa-v3` labels each answer sentence *Supported*, *Unsupported* or *Contradicted*.
- **Verified-only audio:** an answer is spoken with **Gnani Timbre v2.5** (Nalini for Hindi, Kaveri for English) only if every sentence is Supported. Otherwise a safe fallback message is shown and spoken.
- **Evidence panel:** retrieved excerpts, source URLs, groundedness score and a per-sentence audit.
- **Streamlit UI:** light/dark mode, quick prompts, bilingual interface.

## System architecture

<img width="1434" height="3936" alt="image" src="https://github.com/user-attachments/assets/7ad7bfec-f43c-4f6b-895c-f8a888e4c4d4" />

## Tech stack

| Component | Technology | Role |
|-----------|------------|------|
| Speech-to-text | Gnani Prisma v3.0 (`hi-IN`, `en-IN`, `indic-auto`); Prisma v2.5 documented as fallback | Transcribes voice input with domain keyterms boost |
| Embeddings and search | `intfloat/multilingual-e5-base` + FAISS `IndexFlatIP` | Semantic retrieval with scheme-aware ranking boost |
| Answer generation | `openai/gpt-oss-120b` via Groq API (Ollama `llama3.1:8b` as local fallback) | Answers using only the retrieved context |
| NLI verification | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` | Sentence-by-sentence entailment/contradiction check |
| Text-to-speech | Gnani Timbre v2.5 (`Nalini` Hindi / `Kaveri` English) | Speaks verified answers, with number normalization |
| Interface | Streamlit (Python) | Composer, audio player, audit panel, theming |

## Evaluation

All numbers below come from one run on the final code (`dry_run: false`, 0 errors), saved in `results/`:

- `eval_run.csv`: one row per question (answer, status, groundedness, timings)
- `eval_sentences.jsonl`: per-sentence NLI labels and scores, plus the retrieved chunks
- `eval_metrics.json`: aggregate metrics

**Question set** (`eval/eval_questions.jsonl`, 40 questions, 20 English and 20 Hindi):

- 30 **answerable** questions about the 20 schemes (15 English, 15 Hindi).
- 10 **unanswerable** questions (5 English, 5 Hindi): 4 off-topic (weather, capital city) and 6 about schemes but not answerable from the corpus (helpline number, next instalment date, LPG refill price).

**Results**

| Metric | Result |
|---|---|
| Retrieval Hit@3 (30 answerable) | 1.00 |
| Retrieval MRR@3 (30 answerable) | 0.961 (rank 1 for 28 questions, rank 2 for Q26, rank 3 for Q24) |
| Mean groundedness of answered questions | 1.00 |

**Latency** (median seconds per question): retrieval 0.065, generation 0.657, verification 17.316, **total 18.32**. The slowest question took 135.48 s (Q25). Verification dominates the total. The hardware used was not recorded.

## Prerequisites

- **OS:** macOS, Linux or Windows
- **Python:** 3.11 or 3.12 recommended
- **API keys:**
  - Gnani.ai: STT (`GNANI_STT_API_KEY`) and TTS (`GNANI_TTS_API_KEY`)
  - Groq: `GROQ_API_KEY`
  - Optional: Google AI Studio key (`GEMINI_API_KEY`, not open-weight) or local Ollama (`llama3.1:8b`)

## Quickstart

### Step 1: Clone the Repository

```bash
git clone https://github.com/Tashuuuu/yojana-sahayak.git
cd yojana-sahayak-voice
```

### Step 2: Set Up Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
# On Windows: .venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Copy the example environment template:

```bash
cp .env.example .env
```

Open `.env` in an editor and enter your credentials:

```ini
# Gnani Voice Credentials
GNANI_STT_API_KEY=your_gnani_stt_key
GNANI_TTS_API_KEY=your_gnani_tts_key
GNANI_STT_URL=https://api.vachana.ai/stt/v3
GNANI_TTS_URL=https://api.vachana.ai/api/v1/tts/inference
PRISMA_STT_MODEL=prisma-v3.0
PRISMA_LANGUAGE_CODE=hi-IN,en-IN

# LLM Generation (Groq default)
GROQ_API_KEY=your_groq_api_key
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-120b

# Pipeline & Verification Parameters
DRY_RUN=0
TTS_CACHE=1
MIN_SIMILARITY=0.30
T_ENT=0.60
T_CON=0.50
```

> **Note on Offline/Dry-Run Mode**: Setting `DRY_RUN=1` lets you test the pipeline and UI without making external API calls to Gnani or Groq.

### Step 5: Ingest Scheme Data & Build Retrieval Index

The repository includes curated bilingual data for 20 major schemes in `data/schemes.csv` and `data/schemes.jsonl`. Generate chunks and the FAISS vector index:

```bash
# 1. Parse and chunk official scheme sources
python -m src.ingest

# 2. Compute embeddings and build the FAISS index
python -m src.retrieve
```

This generates `data/chunks.jsonl` (48 chunks across 20 schemes) and creates `index/faiss.index`.

### Step 6: Verify Setup & Run Tests

Check your environment and dependencies:

```bash
python scripts/check_setup.py
```

Validate scheme data and evaluation scope (verifies 20 bilingual schemes and 40-question test split):

```bash
python -m eval.validate_scope
```

Run automated unit and regression tests:

```bash
pytest
```

*(All 44 test cases across verification contracts, voice cache, pipeline, and normalizations should pass).*

### Step 7: Launch the Application

Start the Streamlit application:

```bash
streamlit run src/app.py
```

Open `http://localhost:8501`.

### Reproduce the evaluation

Run the evaluation script in `run_eval.py`. It writes `eval_run.csv`, `eval_sentences.jsonl` and `eval_metrics.json` to `results/`. A live run calls the Groq and Gnani APIs and the verification model, so it takes a while.

## Repository structure

```
yojana-sahayak/
├── README.md
├── SOLUTION_PITCH.md       # One-page solution pitch for submission
├── requirements.txt
├── .env.example
├── assets/                 # SVGs and UI branding
├── data/
│   ├── schemes.csv         # Structured table of 20 schemes
│   ├── schemes.jsonl       # Bilingual scheme documents (English & Hindi)
│   ├── chunks.jsonl        # Segmented passages for retrieval
│   └── keyterms.json       # Scheme aliases and keyterms for STT boosting
├── index/
│   ├── faiss.index         # FAISS vector index
│   ├── chunks.jsonl        # Indexed chunk records
│   └── manifest.json       # Index signature and corpus hash
├── src/
│   ├── app.py              # Streamlit app
│   ├── pipeline.py         # End-to-end question answering pipeline
│   ├── retrieve.py         # FAISS retrieval and multilingual E5 embeddings
│   ├── generate.py         # LLM prompting and answer formatting
│   ├── verify.py           # mDeBERTa-v3 sentence-level NLI verification
│   └── voice.py            # Gnani Prisma STT and Timbre TTS integration
├── eval/
│   ├── eval_questions.jsonl    # 40 evaluation questions (30 answerable / 10 unanswerable)
│   ├── evaluate_retrieval.py   # Retrieval benchmarking
│   └── validate_scope.py       # Corpus and evaluation split check
├── results/
│   ├── eval_run.csv
│   ├── eval_sentences.jsonl
│   └── eval_metrics.json
├── scripts/
│   ├── check_setup.py
│   ├── demo_warmup.py
│   └── real_smoke.py       # Live STT/TTS API test
└── tests/                  # pytest suite
```

---

## Troubleshooting

### 1. macOS Segmentation Fault during Model Loading
On Apple Silicon or macOS systems, native numerical libraries (`OpenMP`, `MKL`, `Accelerate`) can conflict when Streamlit spawns threads. `src/app.py` already includes stability guards at the top of the file:
```python
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
```
If executing standalone Python scripts directly on macOS, ensure these environment variables are set.

### 2. Microphones / Voice Input in Streamlit
`st.chat_input(accept_audio=True)` requires browser microphone permission. When prompted by your browser on `localhost:8501`, grant microphone access. Ensure the recording is under 30 seconds.

### 3. Missing or Decommissioned Groq Models
Set `LLM_MODEL` in `.env` to any active Groq chat model, or switch to `LLM_PROVIDER=ollama` for local inference.

### 4. Re-indexing after Changing Scheme Text
If you edit `data/schemes.csv` or `data/schemes.jsonl`, rebuild the vector store by running:
```bash
python -m src.ingest && python -m src.retrieve
```
The retrieval engine automatically detects corpus signature mismatches and rebuilds the index safely.

---
## Team

- Akriti Sengar
- Bhawna Rani

##  License & Disclaimer

MIT. See [LICENSE](LICENSE).

Yojana Sahayak is an educational and informational research prototype. It is not an official government service. Confirm all rules and eligibility on the official portals linked in the app's evidence panel.
