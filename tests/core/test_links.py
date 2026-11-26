import pytest

from jobmatcher.core.links import canonical_link


@pytest.mark.parametrize("raw, clean", [
    # LinkedIn: tracking query removed
    ("https://eg.linkedin.com/jobs/view/senior-android-developer-at-on-hire-3702585381?refId=pK%2Bj&trackingId=98v"
     "&position=14&pageNum=0&trk=public_jobs_jserp-result_search-card",
     "https://eg.linkedin.com/jobs/view/senior-android-developer-at-on-hire-3702585381"),
    # Indeed: company page link -> the job itself
    ("https://eg.indeed.com/cmp/Peg-Africa?campaignid=mobvjcmp&from=mobviewjob&tk=1hip3&fromjk=d6453eaa283bdc16",
     "https://eg.indeed.com/viewjob?jk=d6453eaa283bdc16"),
    ("https://eg.indeed.com/viewjob?jk=0123456789abcdef&from=serp&tk=abc",
     "https://eg.indeed.com/viewjob?jk=0123456789abcdef"),
    ("https://eg.indeed.com/jobs?q=x&vjk=fedcba9876543210", "https://eg.indeed.com/viewjob?jk=fedcba9876543210"),
    # already clean links are unchanged
    ("https://wuzzuf.net/jobs/p/CkbAAv6YpEKQ-Marketing-Executive-Darna-Cairo-Egypt",
     "https://wuzzuf.net/jobs/p/CkbAAv6YpEKQ-Marketing-Executive-Darna-Cairo-Egypt"),
    ("https://www.bayt.com/en/egypt/jobs/senior-node-js-developer-70091919/?utm_source=x",
     "https://www.bayt.com/en/egypt/jobs/senior-node-js-developer-70091919/"),
    ("https://x/1", "https://x/1"),
    ("", ""),
])
def test_canonical_link(raw, clean):
    assert canonical_link(raw) == clean
    assert canonical_link(clean) == clean  # idempotent
