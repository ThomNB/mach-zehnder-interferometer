"""Checks that the public documentation renders and stays true."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from quantum_counterfactuality import (
    NoiseModel,
    assess_interaction_free_measurement,
    assess_noisy_measurement,
    dark_port_reflectivity,
)

README = Path("README.md")
DOCUMENTS = (README, *sorted(Path("docs").glob("*.md")))


@pytest.mark.parametrize("path", DOCUMENTS, ids=str)
def test_math_uses_delimiters_github_renders(path: Path) -> None:
    text = path.read_text(encoding="utf-8")

    assert r"\[" not in text
    assert r"\(" not in text


@pytest.mark.parametrize("path", DOCUMENTS, ids=str)
def test_relative_links_and_images_exist(path: Path) -> None:
    targets = re.findall(r"\]\(([^)#]+)\)", path.read_text(encoding="utf-8"))

    for target in targets:
        if not target.startswith("http"):
            assert (path.parent / target).is_file(), target


def test_documented_scripts_exist() -> None:
    for script in re.findall(r"python3 (scripts/\S+)", README.read_text("utf-8")):
        assert Path(script).is_file()


def test_results_table_matches_the_engine() -> None:
    rows = re.findall(r"^\| (0\.\d\d) (.+)\|$", README.read_text("utf-8"), flags=re.M)
    assert len(rows) == 4

    for r1, rest in rows:
        cells = [float(cell.strip(" %")) for cell in rest.strip("| ").split("|")]
        found = assess_interaction_free_measurement(
            float(r1), dark_port_reflectivity(float(r1))
        )
        assert cells[1:] == pytest.approx(
            [
                100 * found.success_probability,
                100 * found.absorption_probability,
                100 * found.inconclusive_probability,
                100 * found.efficiency,
                found.expected_photons,
            ],
            abs=0.051,
        )


def test_documented_posterior_matches_the_engine() -> None:
    found = assess_interaction_free_measurement(phase=0.1)

    assert f"# {found.posterior_object_probability:.3f}:" in README.read_text("utf-8")


def test_documented_noise_figures_match_the_engine() -> None:
    text = " ".join(README.read_text("utf-8").split())
    bench = assess_noisy_measurement(
        noise=NoiseModel(0.01, 0.05, 0.05, 0.7, 1e-4),
        prior_object_probability=0.01,
    )
    example = assess_noisy_measurement(
        noise=NoiseModel(dephasing=0.01, detector_efficiency=0.7)
    )

    assert f"multiplies the odds by {bench.likelihood_ratio:.1f}." in text
    assert f"only {bench.posterior_object_probability:.0%} likely" in text
    assert f"# {example.likelihood_ratio:.1f}: how much" in text
