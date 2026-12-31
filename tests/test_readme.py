"""Checks that the public documentation renders and stays true."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest

from quantum_counterfactuality import (
    NoiseModel,
    assess_interaction_free_measurement,
    assess_noisy_measurement,
    assess_zeno,
    compare_schemes,
    dark_port_reflectivity,
    find_best_beam_splitters,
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


def test_documented_zeno_figures_match_the_engine() -> None:
    text = " ".join(README.read_text("utf-8").split())
    best = find_best_beam_splitters(
        noise=NoiseModel(upper_loss=0.01, lower_loss=0.01),
        minimum_likelihood_ratio=10,
    )
    bench = NoiseModel(0.01, 0.05, 0.05, 0.7, 1e-4)
    two, five, many = (assess_zeno(count, noise=bench) for count in (2, 5, 32))

    assert f"that is {best.beam_splitters} beam splitters" in text
    assert f"and {best.assessment.efficiency:.1%} efficiency" in text
    assert f"from {two.efficiency:.0%} to {five.efficiency:.0%} at" in text
    assert f"reaches {many.efficiency:.0%}, but" in text
    assert (
        f"by {many.likelihood_ratio:.1f} instead of {two.likelihood_ratio:.1f}" in text
    )


def test_phase_four_table_matches_the_engine() -> None:
    text = Path("docs/phase-4-quantum-zeno-design.md").read_text("utf-8")
    bench = NoiseModel(0.01, 0.05, 0.05, 0.7, 1e-4)
    rows = re.findall(r"^\| (\d+) \| ([\d.]+)% \| ([\d.]+) \|$", text, flags=re.M)
    assert len(rows) == 7

    for count, efficiency, odds in rows:
        found = assess_zeno(int(count), noise=bench)
        assert float(efficiency) == pytest.approx(100 * found.efficiency, abs=0.051)
        assert float(odds) == pytest.approx(found.likelihood_ratio, abs=0.051)


@pytest.mark.parametrize("path", [README, Path("docs/phase-5-comparison-design.md")])
def test_comparison_table_matches_the_published_data(path: Path) -> None:
    source = Path("results/data/compare_certainty.csv").read_text("utf-8")
    text = path.read_text("utf-8")
    names = {
        "direct": "Direct light",
        "single_pass": "Single-pass interferometer",
        "zeno": "Quantum Zeno",
    }
    rows = [row for row in csv.DictReader(source.splitlines()) if row["error"] == "0.01"]
    assert len(rows) == 3

    for row in rows:
        absorbed, sent, unharmed = (
            float(row[key])
            for key in (
                "absorbed_simulated",
                "photons_simulated",
                "found_unharmed_simulated",
            )
        )
        name = names[row["scheme"]]
        assert f"| {name} | {absorbed:.2f} | {sent:.1f} | {unharmed:.0%} |" in text


def test_equipment_table_matches_the_published_data() -> None:
    source = Path("results/data/compare_equipment.csv").read_text("utf-8")
    text = Path("docs/phase-5-comparison-design.md").read_text("utf-8")
    doses = [float(row["dose_per_decade"]) for row in csv.DictReader(source.splitlines())]
    assert len(doses) == 21

    for start in range(0, len(doses), 3):
        direct, single, zeno = doses[start : start + 3]
        assert f"| {direct:.3f} | {single:.3f} | {zeno:.3f} |" in text


def test_documented_doses_match_the_engine() -> None:
    optima = compare_schemes(noise=NoiseModel(0.01, 0.05, 0.05, 0.7, 1e-4))

    expected = ", ".join(
        f"{name} {optimum.dose_per_decade:.2f}" for name, optimum in optima.items()
    )
    assert f"# {expected}:" in README.read_text("utf-8")
