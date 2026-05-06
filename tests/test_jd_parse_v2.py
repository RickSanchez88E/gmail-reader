from __future__ import annotations

import json
from unittest.mock import patch, MagicMock
from uuid import uuid4

import pytest

from ats_score.jd_parse import JDStructured, parse_jd
from ats_score.schemas import JobDescription


class TestNormalizeRequirementToSkills:
    """normalize_requirement_to_skills() converts raw requirement phrases
    into atomic, normalized skill tokens."""

    # ---- prefix stripping ----

    def test_strips_strong_experience_with(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        assert "python" in normalize_requirement_to_skills(["Strong experience with Python"])

    def test_strips_experience_with(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        assert "docker" in normalize_requirement_to_skills(["Experience with Docker"])

    def test_strips_knowledge_of(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        assert "kubernetes" in normalize_requirement_to_skills(["Knowledge of Kubernetes"])

    def test_strips_understanding_of(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        assert "algorithms" in normalize_requirement_to_skills(["Understanding of algorithms"])

    def test_strips_familiarity_with(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        assert "aws" in normalize_requirement_to_skills(["Familiarity with AWS"])

    def test_strips_exposure_to(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        assert "react" in normalize_requirement_to_skills(["Exposure to React"])

    def test_strips_solid_understanding_of(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        assert "data structures" in normalize_requirement_to_skills(["Solid understanding of data structures"])

    # ---- combined skill splitting ----

    def test_splits_sql_nosql(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["SQL/NoSQL"])
        assert "sql" in result
        assert "nosql" in result

    def test_splits_csharp_dotnet_sqlserver_aspnet(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["C# / .NET / SQL Server / ASP.NET"])
        assert "c#" in result
        assert ".net" in result
        assert "sql server" in result
        assert "asp.net" in result

    def test_splits_comma_and_list(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["data structures, algorithms, and design patterns"])
        assert "data structures" in result
        assert "algorithms" in result
        assert "design patterns" in result

    # ---- filtering ----

    def test_filters_communication_skills(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        assert "communication skills" not in normalize_requirement_to_skills(["Excellent communication skills"])

    def test_filters_willingness_to_learn(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        assert "willingness to learn" not in normalize_requirement_to_skills(["Willingness to learn"])

    def test_filters_attention_to_detail(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        assert "attention to detail" not in normalize_requirement_to_skills(["Attention to detail"])

    def test_filters_degree_phrases(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        assert "bsc in computer science" not in normalize_requirement_to_skills(["BSc in Computer Science"])
        assert "msc" not in normalize_requirement_to_skills(["MSc required"])
        assert "phd" not in normalize_requirement_to_skills(["PhD preferred"])
        assert "degree" not in normalize_requirement_to_skills(["Degree in Engineering"])

    # ---- acceptance: full sample JD ----

    def test_acceptance_sample_jd(self):
        from ats_score.jd_parse import normalize_requirement_to_skills

        raw = [
            "Strong Python development experience",
            "Solid understanding of data structures, algorithms, and design patterns",
            "Experience with SQL/NoSQL, APIs, and distributed systems",
            "Excellent communication skills",
            "BSc in Computer Science",
        ]
        result = normalize_requirement_to_skills(raw)
        result_set = set(result)

        # MUST include
        assert "python" in result_set
        assert "data structures" in result_set
        assert "algorithms" in result_set
        assert "design patterns" in result_set
        assert "sql" in result_set
        assert "nosql" in result_set
        assert "apis" in result_set
        assert "distributed systems" in result_set

        # MUST NOT include
        assert "strong python development experience" not in result_set
        assert "solid understanding of data structures, algorithms, and design patterns" not in result_set
        assert "experience with sql/nosql" not in result_set
        assert "communication skills" not in result_set
        assert "bsc in computer science" not in result_set

    def test_empty_list_returns_empty(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        assert normalize_requirement_to_skills([]) == []

    def test_deduplicates_atomic_skills(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["Python", "Python programming", "python"])
        # Should dedupe to a single 'python' entry
        assert result.count("python") == 1

    # ---- action verb dropping ----

    def test_drops_build_and_maintain(self):
        """Raw requirements starting with action verbs like 'build' are dropped."""
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["Build and maintain scalable APIs"])
        assert "build and maintain scalable apis" not in result
        assert len(result) == 0

    def test_drops_maintaining_backend(self):
        """Gerund forms of action verbs ('maintaining') are also dropped."""
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["Maintaining backend services"])
        assert "maintaining backend services" not in result
        assert len(result) == 0

    def test_drops_developing_full_stack(self):
        """'developing full stack' is a responsibility, not a skill."""
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["Developing full stack applications"])
        assert "developing full stack applications" not in result
        assert len(result) == 0

    def test_drops_help_phrase(self):
        """'helps millions of people' is a mission phrase, not a skill."""
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["Helps millions of people worldwide"])
        assert "helps millions of people worldwide" not in result

    def test_drops_lead_phrase(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["Lead a team of engineers"])
        assert "lead a team of engineers" not in result

    def test_drops_design_phrase(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["Design distributed systems"])
        assert "design distributed systems" not in result

    def test_keeps_skill_starting_with_non_action_verb(self):
        """'Python' is not an action verb — must survive."""
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["Python"])
        assert "python" in result

    def test_action_verb_mixed_with_real_skills(self):
        """Action-verb phrases are dropped but real skills survive."""
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills([
            "Build and maintain APIs",
            "Python",
            "SQL",
        ])
        result_set = set(result)
        assert "python" in result_set
        assert "sql" in result_set
        assert "build and maintain apis" not in result_set

    # ---- mission phrase dropping ----

    def test_drops_mission_phrase(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["xAI's mission is to build safe AI"])
        assert len(result) == 0

    def test_drops_millions_phrase(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["Helps millions of people"])
        assert len(result) == 0

    def test_drops_world_phrase(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["The world gets more efficient"])
        assert len(result) == 0

    def test_drops_customers_phrase(self):
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["Serve customers better"])
        # "serve" is an action verb, but even without that, "customers" is a mission keyword
        # Let's test with a non-action-verb phrase
        result2 = normalize_requirement_to_skills(["Understanding of customers"])
        assert "customers" not in " ".join(result2).lower() or len(result2) == 0

    def test_keeps_real_skill_near_mission_word(self):
        """'Python' should survive even though the word exists in the JD."""
        from ats_score.jd_parse import normalize_requirement_to_skills
        result = normalize_requirement_to_skills(["Python"])
        assert "python" in result

    # ---- length threshold ----

    def test_drops_overly_long_requirement(self):
        """Requirements longer than 80 chars are dropped."""
        from ats_score.jd_parse import normalize_requirement_to_skills
        long_req = "A" * 81
        result = normalize_requirement_to_skills([long_req])
        assert len(result) == 0

    def test_keeps_reasonably_long_requirement(self):
        """Requirements up to 80 chars are kept."""
        from ats_score.jd_parse import normalize_requirement_to_skills
        ok_req = "B" * 80
        result = normalize_requirement_to_skills([ok_req])
        assert len(result) == 1


class TestJDStructuredV2Schema:
    """JDStructured supports parser_version='2' and raw requirement fields."""

    def test_parser_version_default_is_1(self):
        jd = JDStructured(id=uuid4(), job_id=uuid4(), jd_raw="x", jd_hash="a")
        assert jd.parser_version == "1"

    def test_parser_version_can_be_2(self):
        jd = JDStructured(
            id=uuid4(),
            job_id=uuid4(),
            jd_raw="x",
            jd_hash="a",
            parser_version="2",
        )
        assert jd.parser_version == "2"

    def test_raw_requirement_fields_default_empty(self):
        jd = JDStructured(id=uuid4(), job_id=uuid4(), jd_raw="x", jd_hash="a")
        assert jd.raw_required_requirements == []
        assert jd.raw_preferred_requirements == []
        assert jd.raw_education_requirements == []
        assert jd.raw_soft_skill_requirements == []
        assert jd.raw_domain_requirements == []


class TestParseJDV2Flow:
    """When parser_version='2', parse_jd uses raw-requirement prompt
    and deterministic normalization."""

    def _llm_json(self, text: str) -> str:
        return f"```json\n{text}\n```"

    def _openai_resp(self, content: str) -> MagicMock:
        payload = {
            "choices": [
                {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
            "model": "qwen3-jd-parser.gguf",
            "object": "chat.completion",
        }
        m = MagicMock()
        m.read.return_value = json.dumps(payload).encode()
        m.__enter__.return_value = m
        m.status = 200
        return m

    def test_v2_prompt_requests_raw_requirements(self):
        """When parser_version='2', the LLM prompt asks for raw_* fields."""
        captured = {}

        def fake_urlopen(req, *args, **kwargs):
            captured["body"] = json.loads(req.data.decode())
            return self._openai_resp(
                self._llm_json(json.dumps({
                    "job_title": "Software Engineer",
                    "raw_required_requirements": ["Python experience"],
                    "raw_preferred_requirements": [],
                    "raw_education_requirements": [],
                    "raw_soft_skill_requirements": [],
                    "raw_domain_requirements": [],
                }))
            )

        with patch("urllib.request.urlopen", fake_urlopen):
            result = parse_jd(
                "Strong Python development experience",
                endpoint="http://test:8091",
                parser_version="2",
            )

        # Prompt should mention raw requirements
        system_msg = captured["body"]["messages"][0]["content"]
        assert "raw_required_requirements" in system_msg
        assert "raw_preferred_requirements" in system_msg

    def test_v2_result_has_atomic_skills(self):
        """v2 parse normalizes raw requirements into atomic skills."""
        llm_output = self._llm_json(json.dumps({
            "job_title": "Software Engineer",
            "raw_required_requirements": [
                "Strong Python development experience",
                "Experience with SQL/NoSQL",
            ],
            "raw_preferred_requirements": [],
            "raw_education_requirements": [],
            "raw_soft_skill_requirements": [],
            "raw_domain_requirements": [],
        }))

        with patch("urllib.request.urlopen", return_value=self._openai_resp(llm_output)):
            result = parse_jd(
                "Strong Python development experience. Experience with SQL/NoSQL.",
                endpoint="http://test:8091",
                parser_version="2",
            )

        assert result.parser_version == "2"
        assert result.status == "ok"
        # Atomic skills, not raw phrases
        assert "python" in [s.lower() for s in result.required_skills]
        assert "sql" in [s.lower() for s in result.required_skills]
        assert "nosql" in [s.lower() for s in result.required_skills]
        # Raw phrases must NOT appear in skills
        assert "strong python development experience" not in [s.lower() for s in result.required_skills]
        assert "experience with sql/nosql" not in [s.lower() for s in result.required_skills]

    def test_v2_raw_requirements_stored(self):
        """v2 parse stores raw LLM output in raw_* fields."""
        llm_output = self._llm_json(json.dumps({
            "job_title": "Engineer",
            "raw_required_requirements": ["Python"],
            "raw_preferred_requirements": ["Go"],
            "raw_education_requirements": ["BSc"],
            "raw_soft_skill_requirements": ["Communication"],
            "raw_domain_requirements": ["Finance"],
        }))

        with patch("urllib.request.urlopen", return_value=self._openai_resp(llm_output)):
            result = parse_jd("test", endpoint="http://test:8091", parser_version="2")

        assert result.raw_required_requirements == ["Python"]
        assert result.raw_preferred_requirements == ["Go"]
        assert result.raw_education_requirements == ["BSc"]
        assert result.raw_soft_skill_requirements == ["Communication"]
        assert result.raw_domain_requirements == ["Finance"]

    def test_v2_qa_error_includes_raw_trace(self):
        """When QA fails, error_detail includes raw requirement sources for debug."""
        llm_output = self._llm_json(json.dumps({
            "job_title": "Engineer",
            "raw_required_requirements": ["COBOL", "Python"],
            "raw_preferred_requirements": [],
            "raw_education_requirements": [],
            "raw_soft_skill_requirements": [],
            "raw_domain_requirements": ["Quantum Computing"],
        }))

        with patch("urllib.request.urlopen", return_value=self._openai_resp(llm_output)):
            result = parse_jd(
                "Python developer needed. No COBOL or quantum.",
                endpoint="http://test:8091",
                parser_version="2",
            )

        if result.status == "failed_qa":
            # error_detail should contain a raw trace snippet
            assert "[raw:" in result.error_detail
