"""The matching service: CV (PDF) in, ranked jobs out.

  app.py         FastAPI app, auto-reload from the database, /metrics
  matching.py    TF-IDF + semantic ranking
  embeddings.py  MiniLM sentence embeddings with a per-job cache
  pdf.py         PDF -> text
  summarizer.py  optional BART CV summary

Run with:  uvicorn jobmatcher.api.app:app
"""
