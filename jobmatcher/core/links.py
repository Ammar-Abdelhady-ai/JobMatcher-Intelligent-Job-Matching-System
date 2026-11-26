"""One canonical, direct link per job posting.

Old CSVs and search pages carry tracking parameters (LinkedIn refId/trackingId) or point at the
company page instead of the job (Indeed /cmp/...?fromjk=<id>). Every link is cleaned here before it
is stored, so a job has exactly one link and that link opens the posting itself.
"""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlsplit, urlunsplit

_INDEED_KEY = re.compile(r"^[0-9a-f]{16}$")


def canonical_link(url: str) -> str:
    url = (url or "").strip()
    p = urlsplit(url)
    host = p.netloc.lower()
    if not p.scheme or not host:
        return url
    if host.endswith("indeed.com"):
        q = parse_qs(p.query)
        jk = (q.get("jk") or q.get("vjk") or q.get("fromjk") or [""])[0]
        if _INDEED_KEY.match(jk):
            return f"https://{host}/viewjob?jk={jk}"
        return urlunsplit(("https", host, p.path, p.query, ""))
    if host.endswith(("linkedin.com", "wuzzuf.net", "bayt.com")):
        # the path alone identifies the posting; the query is only tracking
        return urlunsplit(("https", host, p.path, "", ""))
    return urlunsplit((p.scheme, p.netloc, p.path, p.query, ""))
