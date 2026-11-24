"""JobMatcher: match a CV (PDF) against scraped job postings."""

__version__ = "2.0.0"

# The unified schema every scraper emits and the matcher consumes.
JOB_COLUMNS = [
    "label",
    "job_title",
    "company_name",
    "job_description",
    "job_requirements",
    "city_name",
    "job_type",
    "job_link",
    "source",
]
