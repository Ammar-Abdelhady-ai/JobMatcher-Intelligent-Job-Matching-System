import numpy as np
import pandas as pd
import pytest

from jobmatcher import JOB_COLUMNS
from jobmatcher.api.matching import JobMatcher, job_text


def test_job_text_separates_fields_and_handles_missing(jobs_df):
    texts = job_text(jobs_df)
    assert texts[0].startswith("Machine Learning Engineer Build machine")  # space between fields
    assert "nan" not in texts[3].lower().split()
    assert "SQL" in texts[3]


@pytest.mark.parametrize(
    "cv, expected_link",
    [
        ("Experienced in Python, PyTorch, deep learning and NLP transformers", "https://x/1"),
        ("React TypeScript JavaScript CSS frontend web developer", "https://x/2"),
        ("Flutter and Dart mobile developer with Firebase", "https://x/3"),
        ("SQL Excel Power BI reporting", "https://x/4"),
    ],
)
def test_tfidf_ranks_the_obvious_job_first(jobs_df, cv, expected_link):
    top = JobMatcher(jobs_df).rank(cv, 1)[0]
    assert top["job_link"] == expected_link
    assert 0 < top["score"] <= 1


def test_rank_returns_n_sorted_records_with_full_schema(jobs_df):
    res = JobMatcher(jobs_df).rank("python react flutter", 3)
    assert len(res) == 3
    assert [r["score"] for r in res] == sorted((r["score"] for r in res), reverse=True)
    for r in res:
        assert set(JOB_COLUMNS) <= set(r)
        assert all(isinstance(r[c], str) for c in JOB_COLUMNS)  # JSON-safe, no NaN


def test_rank_clamps_to_dataset_size_and_rejects_zero(jobs_df):
    m = JobMatcher(jobs_df)
    assert len(m.rank("python", 100)) == len(jobs_df)
    with pytest.raises(ValueError):
        m.rank("python", 0)


def test_unrelated_text_scores_zero_and_order_is_deterministic(jobs_df):
    m = JobMatcher(jobs_df)
    res = m.rank("zzzz qqqq", 4)
    assert all(r["score"] == 0 for r in res)
    assert [r["job_link"] for r in res] == list(jobs_df["job_link"])  # stable ties


def test_empty_dataset_rejected():
    with pytest.raises(ValueError):
        JobMatcher(pd.DataFrame(columns=JOB_COLUMNS))


def test_missing_optional_columns_are_added(jobs_df):
    m = JobMatcher(jobs_df.drop(columns=["source", "company_name"]))
    assert m.rank("python", 1)[0]["source"] == ""


def test_semantic_blend_uses_embedder(jobs_df, fake_embedder):
    kw = JobMatcher(jobs_df)
    sem = JobMatcher(jobs_df, embedder=fake_embedder, semantic_weight=1.0)
    # "mobile" + "flutter" appear only in job 3; pure-semantic must rank it first
    assert sem.rank("mobile flutter", 1)[0]["job_link"] == "https://x/3"
    assert sem.job_embeddings.shape == (4, len(fake_embedder.VOCAB))
    blended = JobMatcher(jobs_df, embedder=fake_embedder, semantic_weight=0.5).scores("python learning")
    np.testing.assert_allclose(
        blended,
        0.5 * np.clip(sem.scores("python learning"), 0, 1) + 0.5 * kw.scores("python learning"),
        rtol=1e-5,
    )


def test_semantic_weight_validated(jobs_df, fake_embedder):
    with pytest.raises(ValueError):
        JobMatcher(jobs_df, embedder=fake_embedder, semantic_weight=1.5)


def test_embedding_cache_is_reused(jobs_df, fake_embedder, tmp_path):
    calls = {"n": 0}
    orig = fake_embedder.encode_jobs

    def counting(texts):
        calls["n"] += 1
        return orig(texts)

    fake_embedder.encode_jobs = counting
    JobMatcher(jobs_df, embedder=fake_embedder, cache_dir=tmp_path)
    JobMatcher(jobs_df, embedder=fake_embedder, cache_dir=tmp_path)
    assert calls["n"] == 1
    assert len(list(tmp_path.glob("*.npz"))) == 1
    changed = jobs_df.copy()
    changed.loc[0, "job_title"] = "Something else"
    JobMatcher(changed, embedder=fake_embedder, cache_dir=tmp_path)  # data changed -> re-encode
    assert calls["n"] == 2


def test_unwritable_embedding_cache_does_not_stop_the_matcher(jobs_df, fake_embedder, tmp_path):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x")  # the cache "folder" is a file, so saving the cache fails
    m = JobMatcher(jobs_df, embedder=fake_embedder, cache_dir=blocker / "cache")
    assert len(m) == len(jobs_df)

def test_real_dataset_sanity(legacy_jobs_df):
    m = JobMatcher(legacy_jobs_df)
    assert len(m) > 1000
    ds = m.rank("data scientist python machine learning pandas statistics", 10)
    assert sum(r["label"] == "data science" for r in ds) >= 7
    web = m.rank("frontend web developer react javascript html css", 10)
    assert sum(r["label"] == "web development" for r in web) >= 7
    mob = m.rank("android ios flutter kotlin swift mobile app developer", 10)
    assert sum(r["label"] == "mobile app" for r in mob) >= 5


def test_duplicate_postings_are_collapsed(jobs_df):
    dup = jobs_df.iloc[[0]].assign(job_link="https://other-site/1", source="indeed",
                                   job_title="  machine learning ENGINEER ")  # same job, other site
    m = JobMatcher(pd.concat([jobs_df, dup], ignore_index=True))
    res = m.rank("python pytorch deep learning nlp", 4)
    titles = [(r["job_title"].lower().strip(), r["company_name"]) for r in res]
    assert len(res) == 4 and len(set(titles)) == 4  # 4 different jobs, not the same one twice
    assert len(m.rank("python", 100)) == 4  # 5 rows, 4 distinct jobs


def test_jobs_without_company_are_not_merged(jobs_df):
    rows = jobs_df.assign(company_name="", job_title="Engineer")
    assert len(JobMatcher(rows).rank("engineer", 10)) == 4


# ---------------- whole-posting job vectors ----------------

import numpy as np

from jobmatcher.api.embeddings import Embedder
from jobmatcher.api.matching import semantic_text


class RecordingModel:
    """Stands in for SentenceTransformer: one dimension per keyword, and records the chunks."""
    WORDS = ["laravel", "marketing", "developer"]

    def __init__(self):
        self.seen = []

    def encode(self, chunks, **kw):
        self.seen += list(chunks)
        v = np.array([[c.lower().count(w) for w in self.WORDS] for c in chunks], dtype=np.float32) + 1e-3
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_job_vector_reads_the_whole_posting_not_only_the_intro():
    e = Embedder()
    e._model = RecordingModel()
    intro = " ".join(["marketing"] * 400)            # long company introduction first...
    text = "PHP Developer\n" + intro + " laravel" * 40  # ...the skills come at the end
    vec = e.encode_jobs([text])[0]
    assert vec[0] > 0.1                                # the Laravel part counts (truncation gave ~0)
    assert "laravel" in e._model.seen[-1]              # the end of the posting was read
    assert all(c.startswith("PHP Developer. ") for c in e._model.seen)  # title on every chunk
    assert len(e._model.seen) == 3                     # 440 words -> 3 chunks of <= 150
    assert np.isclose(np.linalg.norm(vec), 1.0)


def test_job_text_without_title_and_empty_text():
    e = Embedder()
    e._model = RecordingModel()
    vecs = e.encode_jobs(["laravel developer", ""])
    assert vecs.shape == (2, 3) and e._model.seen[0] == "laravel developer"


def test_semantic_text_puts_title_then_requirements_first(jobs_df):
    t = semantic_text(jobs_df.iloc[[0]]).iat[0]
    title, body = t.split("\n", 1)
    assert title == jobs_df.job_title.iat[0]
    assert body.startswith(jobs_df.job_requirements.iat[0].split()[0])
