import pandas as pd
import pytest

from jobmatcher import JOB_COLUMNS
from jobmatcher.cli import main
from jobmatcher.merge import clean_title, find_csvs, merge, normalize, source_of


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Data Scientist (Remote)", "Data Scientist"),
        ("Senior Data Engineer - Cairo", "Senior Data Engineer"),
        ("Backend Developer | Node.js", "Backend Developer"),
        ("Front-End Developer", "Front-End Developer"),  # old notebook produced "Front"
        ("UI/UX Designer", "UI/UX Designer"),  # old notebook produced "UI"
        ("  Flutter   Developer ", "Flutter Developer"),
        (float("nan"), ""),
    ],
)
def test_clean_title(raw, expected):
    assert clean_title(raw) == expected


def test_source_of():
    assert source_of("https://eg.linkedin.com/jobs/view/1") == "linkedin"
    assert source_of("https://wuzzuf.net/jobs/p/abc") == "wuzzuf"
    assert source_of("https://www.bayt.com/en/egypt/jobs/x") == "bayt"
    assert source_of("https://eg.indeed.com/viewjob?jk=1") == "indeed"
    assert source_of(None) == ""


def test_normalize_legacy_columns():
    legacy = pd.DataFrame([{"job_name": "ML Engineer (Hybrid)", "job_responsibilities": "Build models",
                            "job_requirements": "Python", "city": "Cairo", "Employment type": "Full-time",
                            "job_link": "https://eg.linkedin.com/jobs/view/9", "label": " Data Science ",
                            "num_applicant": "12"}])
    out = normalize(legacy)
    assert list(out.columns) == JOB_COLUMNS
    row = out.iloc[0]
    assert row.job_title == "ML Engineer"
    assert row.job_description == "Build models"
    assert row.city_name == "Cairo" and row.job_type == "Full-time"
    assert row.label == "data science" and row.source == "linkedin"


def test_merge_dedupes_and_drops_empty(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    pd.DataFrame([
        {"job_title": "Old title", "job_link": "https://wuzzuf.net/1", "label": "x"},
        {"job_title": "No link", "job_link": None, "label": "x"},
        {"job_title": None, "job_link": "https://wuzzuf.net/2", "label": "x"},
    ]).to_csv(a, index=False)
    pd.DataFrame([{"job_title": "New title", "job_link": "https://wuzzuf.net/1", "label": "x",
                   "source": "wuzzuf"}]).to_csv(b, index=False)
    df = merge([a, b])
    assert len(df) == 1 and df.iloc[0].job_title == "New title"


def test_find_csvs_skips_output(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "x.csv").write_text("a\n1\n")
    (tmp_path / "raw" / "all.csv").write_text("a\n1\n")
    assert [p.name for p in find_csvs(tmp_path / "raw")] == ["x.csv"]


def test_merge_with_no_files_raises():
    with pytest.raises(ValueError):
        merge([])


def test_cli_merge_rebuilds_legacy_dataset(tmp_path):
    """The 2023 scraped CSVs still merge into a usable dataset."""
    out = tmp_path / "all.csv"
    empty_raw = tmp_path / "raw"
    assert main(["merge", "--raw", str(empty_raw), "--out", str(out)]) == 0
    df = pd.read_csv(out)
    assert len(df) > 3000
    assert set(df.label) == {"data science", "web development", "mobile app"}
    assert set(df.source) == {"linkedin", "wuzzuf", "bayt", "indeed"}
    assert df.job_link.is_unique
