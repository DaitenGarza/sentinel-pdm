"""Dashboard tests: design-token consistency, and a smoke test of every page with Streamlit's AppTest runner.

The pages read the project's real artifacts (they are what the dashboard shows), so the page
test runs only after ``python -m sentinel_pdm train``; on a fresh clone or in CI it is skipped.
It renders each page once with its default widget values and fails on any uncaught exception,
or if a page stopped at the "no trained models" notice instead of rendering.
"""

from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path

import pytest

from sentinel_pdm.config import ARTIFACTS_DIR

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
PAGES = [APP_DIR / "Home.py", *sorted((APP_DIR / "pages").glob("*.py"))]
REQUIRED = [ARTIFACTS_DIR / "predictions.parquet", ARTIFACTS_DIR / "metrics.json"]


def _tokens():
    """``app/ui/tokens.py`` on its own (``app`` is a script folder, not an installed package)."""
    spec = importlib.util.spec_from_file_location("sentinel_ui_tokens", APP_DIR / "ui" / "tokens.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_streamlit_theme_matches_the_design_tokens():
    # Streamlit reads config.toml before any Python runs, so these few values exist twice.
    T = _tokens()
    text = (APP_DIR.parent / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    base, sidebar = text.split("[theme.sidebar]")
    expected = {"primaryColor": T.ACCENT, "backgroundColor": T.CANVAS, "secondaryBackgroundColor": T.SURFACE_2,
                "textColor": T.INK, "linkColor": T.ACCENT_SOFT, "borderColor": T.RULE, "baseRadius": T.RADIUS["m"],
                "dataframeHeaderBackgroundColor": T.SURFACE_1}
    theme = dict(re.findall(r'^(\w+) = "([^"]+)"', base, re.M))
    assert {k: theme.get(k) for k in expected} == expected
    assert f'backgroundColor = "{T.SIDEBAR}"' in sidebar


def test_stylesheet_uses_only_defined_tokens():
    # A misspelt custom property fails silently in the browser.
    defined = set(re.findall(r"(--sp-[\w-]+):", _tokens().css_variables()))
    sources = [(APP_DIR / "ui" / f).read_text(encoding="utf-8") for f in ("styles.css", "motion.js")]
    used = set(re.findall(r"(?:var\(|token\(')(--sp-[\w-]+)", "".join(sources)))
    assert used and used <= defined, sorted(used - defined)


def test_every_page_is_found():
    assert len(PAGES) >= 2 and all(p.is_file() for p in PAGES)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_renders_without_exceptions(page):
    missing = [p.name for p in REQUIRED if not p.exists()]
    if missing:
        # CI sets SENTINEL_REQUIRE_ARTIFACTS after its smoke-run training, so a skip there is a failure.
        reason = f"the dashboard needs a trained pipeline ({', '.join(missing)} missing in {ARTIFACTS_DIR})"
        (pytest.fail if os.environ.get("SENTINEL_REQUIRE_ARTIFACTS") else pytest.skip)(reason)

    at = AppTest.from_file(str(page), default_timeout=300).run()

    errors = [f"{e.message}\n{''.join(e.stack_trace)}" for e in at.exception]
    assert not errors, f"{page.name} raised:\n" + "\n".join(errors)
    assert not any("No trained models" in e.value for e in at.error), f"{page.name} did not find the artifacts"
