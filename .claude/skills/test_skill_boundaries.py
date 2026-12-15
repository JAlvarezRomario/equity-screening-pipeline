"""Boundary rules across the three agent skills and the fq pipeline (mirrors `tests/test_layers.py`).

Enforces the architectural invariants documented in README.md and ARCHITECTURE.md:
- `screen-outperform` never invokes `fq` research/pipeline or imports `portfolio-6y`.
- `portfolio-6y` reads locked `outperform-15y` artefacts and pure engine helpers, never runs `research.py`,
  `dossier.py`, `screen.py`, or `fq` pipeline commands.
- The `fq` scoring core never references `.claude/skills` or `output/analyses`.
- Only `src/fq/report/agent_picks.py` reads `outperform-15y`'s `history.json` inside `src/fq/`.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / ".claude" / "skills"
SRC = ROOT / "src" / "fq"


def _imported_names(path: Path) -> set[str]:
    """Every imported module/symbol name in `path`, including lazy imports inside functions."""
    found: set[str] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                found.add(node.module)
                found.add(node.module.split(".")[0])
            for alias in node.names:
                if node.module:
                    found.add(f"{node.module}.{alias.name}")
                else:
                    found.add(alias.name)
    return found


def _skill_scripts(skill: str) -> list[Path]:
    return sorted((SKILLS / skill / "scripts").glob("*.py"))


def _touching(paths: list[Path], forbidden: set[str]) -> list[str]:
    bad: list[str] = []
    for path in paths:
        imps = _imported_names(path)
        for f in sorted(forbidden):
            if any(i == f or i.startswith(f + ".") for i in imps):
                bad.append(f"{path.relative_to(ROOT)} imports {f}")
    return bad


def test_screen_outperform_never_calls_research_pipeline_or_portfolio():
    scripts = _skill_scripts("screen-outperform")
    assert scripts, "expected screen-outperform scripts"
    forbidden = {
        "research",
        "advise",
        "horizon",
        "compare",
        "subprocess",
        "fq.pipeline",
        "fq.cli",
        "fq.fetch",
        "fq.grading",
    }
    assert _touching(scripts, forbidden) == []


def test_portfolio_6y_is_read_only_on_appraisals_and_never_runs_pipeline_or_research():
    scripts = _skill_scripts("portfolio-6y")
    assert scripts, "expected portfolio-6y scripts"
    forbidden = {
        "research",
        "dossier",
        "screen",
        "subprocess",
        "fq.pipeline",
        "fq.cli",
        "fq.fetch",
        "fq.grading",
    }
    assert _touching(scripts, forbidden) == []


def test_scoring_core_never_references_skills_or_analyses():
    core = [
        *sorted((SRC / "metrics").rglob("*.py")),
        SRC / "ranking.py",
        SRC / "filters.py",
        SRC / "settings.py",
    ]
    bad: list[str] = []
    for path in core:
        text = path.read_text(encoding="utf-8")
        for token in (".claude/skills", "output/analyses", "outperform_candidates"):
            if token in text:
                bad.append(f"{path.relative_to(ROOT)} references {token!r}")
    assert bad == []


def test_only_agent_picks_reads_analyses_history_in_fq_package():
    bad: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        if path == SRC / "report" / "agent_picks.py":
            continue
        text = path.read_text(encoding="utf-8")
        if "history.json" in text:
            bad.append(f"{path.relative_to(ROOT)} references 'history.json'")
    assert bad == []
