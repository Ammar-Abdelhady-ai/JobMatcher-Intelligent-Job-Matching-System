# JobMatcher: Intelligent Job Matching System
# [You can try it in HuggingFace](https://huggingface.co/spaces/MoRa2001/Job-Matcher-Intelligent)

JobMatcher collects job posts from LinkedIn, Indeed, Bayt and Wuzzuf. Upload your CV as a PDF and it ranks the jobs that fit you best.

## How it works

```
Scrapers (LinkedIn / Wuzzuf / Bayt / Indeed) ──► data/raw/*.csv ──► merge ──► data/all.csv
                                                                                  │
CV (PDF) ──► text ──► keyword score (TF-IDF) + meaning score (MiniLM) ──► top-N jobs
                         │
Streamlit UI  ◄──── FastAPI /prediction ──┘
```

- **Keyword score:** TF-IDF with cosine similarity, using single words and two-word phrases.
- **Meaning score:** the small embedding model [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (about 90 MB). It knows that "ML engineer" and "machine learning developer" mean nearly the same thing.
  - Long CVs are split into chunks and averaged, so nothing gets cut off.
  - Job vectors are cached in `data/.cache/`.
- **Final score:** `0.6 × meaning + 0.4 × keywords`. The response includes the score for each job.
- If torch or the model isn't available, the app falls back to keyword matching only.
- **Optional:** the original 2023 summariser, `facebook/bart-large-cnn`, still works. Set `JOBMATCHER_SUMMARIZER=bart`.

## Setup (Python 3.10+)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU build (optional)
pip install -r requirements-dev.txt
```

## Run the app

```bash
uvicorn jobmatcher.api:app                  # API on http://127.0.0.1:8000  (docs: /docs)
streamlit run streamlit_app.py              # UI, in a second terminal
```

API: `POST /prediction?number_of_jobs=10`, sent as multipart form data with the field `cv=<pdf>`. It returns `{"summary": ..., "prediction": [{job_title, company_name, ..., score}]}`.

## Collect data

```bash
python -m jobmatcher -v scrape --site linkedin --query "data science" --max-jobs 100
python -m jobmatcher -v scrape --site all --query "data science" --query "web development" --query "mobile app"
python -m jobmatcher merge          # data/raw/*.csv + the 2023 "Save Data" CSVs -> data/all.csv
```

| Site     | How it is scraped | Notes |
|----------|-------------------|-------|
| LinkedIn | Public guest API, plain HTTP | Fast and reliable |
| Wuzzuf   | Chrome via Selenium | Cloudflare: a browser window opens and the challenge passes by itself |
| Bayt     | Chrome via Selenium | Cloudflare, same as above |
| Indeed   | Chrome via Selenium | Strongest bot protection. It may ask for a captcha; solve it in the window, or skip Indeed |

`--headless` hides the browser, but Cloudflare blocks headless Chrome more often. If a site blocks the scraper, the error says so and the other sites still run.

## Tests

```bash
pytest                        # fast offline suite (parsers run on saved real pages)
pytest -m model               # + real MiniLM model end-to-end
pytest -m live                # + scrape a few real jobs from each site (needs internet / Chrome)
```

## Configuration (environment variables)

| Variable | Default | |
|---|---|---|
| `JOBMATCHER_JOBS_CSV` | `data/all.csv` | job dataset |
| `JOBMATCHER_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | `none` turns off semantic matching |
| `JOBMATCHER_SEMANTIC_WEIGHT` | `0.6` | 0 = keywords only, 1 = semantic only |
| `JOBMATCHER_SUMMARIZER` | `none` | `bart` = summarise the CV with BART first |
| `JOBMATCHER_MAX_UPLOAD_MB` | `10` | |
| `JOBMATCHER_API_URL` | `http://127.0.0.1:8000` | used by the Streamlit app |

## Project layout

```
jobmatcher/          app package: api, matching, embeddings, summarizer, pdf, merge, cli
jobmatcher/scrapers/ linkedin, wuzzuf, bayt, indeed (+ shared base)
streamlit_app.py     UI
data/all.csv         merged dataset used by the app
data/raw/            new scrapes
Save Data/           the 2023 scrapes (still merged in)
Data Collection code/  original 2023 notebooks (kept for reference; replaced by jobmatcher/scrapers)
tests/               pytest suite + saved HTML fixtures
```
