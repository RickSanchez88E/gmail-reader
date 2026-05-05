# Suggested Commands for ats-score

## Development
- `uv sync --extra dev` — Install all dependencies
- `uv run pytest -v` — Run all 38 tests
- `uv run pytest -v --cov=ats_score` — Run tests with coverage

## Code Quality
- `uv run ruff check src/` — Lint
- `uv run ruff format src/` — Format

## Running
```python
from ats_score.scorer import AtsScorer
from ats_score.schemas import Resume, JobDescription
scorer = AtsScorer()
result = scorer.score(Resume(raw_text="..."), JobDescription(raw_text="..."))
```
