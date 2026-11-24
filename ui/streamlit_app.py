"""Streamlit frontend. Start the API first (uvicorn jobmatcher.api.app:app), then:

    streamlit run ui/streamlit_app.py
"""

import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("JOBMATCHER_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="JobMatcher", layout="wide")
st.title("JobMatcher: find jobs that match your CV")


@st.cache_data(ttl=60)
def api_info():
    try:
        return requests.get(f"{API_URL}/", timeout=5).json()
    except requests.RequestException:
        return None


info = api_info()
if info is None:
    st.error(f"The API is not reachable at {API_URL}. Start it with: `uvicorn jobmatcher.api.app:app`")
    st.stop()

max_jobs = int(info.get("jobs") or 1)
st.caption(f"{max_jobs} jobs in the database · semantic matching: {'on' if info.get('semantic') else 'off'}")

uploaded = st.file_uploader("Upload your CV (PDF)", type=["pdf"])
number_of_jobs = st.number_input("Number of jobs", min_value=1, max_value=max_jobs, value=min(10, max_jobs), step=1)

if st.button("Find jobs", type="primary"):
    if uploaded is None:
        st.warning("Please upload a PDF file.")
        st.stop()
    with st.spinner("Reading your CV and matching jobs..."):
        try:
            r = requests.post(
                f"{API_URL}/prediction",
                files={"cv": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                params={"number_of_jobs": int(number_of_jobs)},
                timeout=300,
            )
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")
            st.stop()
    if r.status_code != 200:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text
        st.error(f"Error {r.status_code}: {detail}")
        st.stop()

    body = r.json()
    df = pd.DataFrame(body["prediction"])
    cols = ["score", "job_title", "company_name", "city_name", "job_type", "label", "source", "job_link"]
    st.dataframe(
        df[[c for c in cols if c in df]],
        column_config={
            "score": st.column_config.ProgressColumn("Match", min_value=0.0, max_value=1.0, format="%.2f"),
            "job_link": st.column_config.LinkColumn("Link", display_text="Open"),
        },
        hide_index=True,
        use_container_width=True,
    )
    with st.expander("Job details"):
        for job in body["prediction"]:
            st.markdown(f"**[{job['job_title']}]({job['job_link']})** · {job['company_name']} · {job['city_name']}")
            st.write(job["job_description"][:800])
            if job["job_requirements"]:
                st.caption(job["job_requirements"][:500])
            st.divider()
    if body.get("summary"):
        with st.expander("Text used for matching"):
            st.write(body["summary"])
