from __future__ import annotations

import pytest

from ats_score.schemas import JobDescription, Resume


@pytest.fixture
def resume_swe():
    return Resume(
        raw_text=(
            "Senior Software Engineer\n"
            "8 years experience in Python, Django, Flask, AWS, PostgreSQL\n"
            "Skills: Python, Django, React, TypeScript, Docker, Kubernetes\n"
        ),
        job_titles=["Senior Software Engineer"],
        source="test",
    )


@pytest.fixture
def jd_backend():
    return JobDescription(
        raw_text=(
            "Looking for a Backend Engineer with Python and cloud experience.\n"
            "Required: 5+ years Python, AWS or GCP, Docker, PostgreSQL."
        ),
        job_title="Backend Engineer",
    )


@pytest.fixture
def resume_unrelated():
    return Resume(
        raw_text=(
            "Restaurant Manager\n"
            "10 years experience in Italian cuisine, kitchen management, staff training\n"
            "Skills: Menu planning, food safety, vendor negotiation, team leadership\n"
        ),
        job_titles=["Restaurant Manager"],
        source="test",
    )


@pytest.fixture
def resume_junior():
    return Resume(
        raw_text=(
            "Junior Developer\n"
            "1 year experience with HTML, CSS, JavaScript\n"
            "Skills: HTML, CSS, JavaScript, Git\n"
        ),
        job_titles=["Junior Developer"],
        source="test",
    )
