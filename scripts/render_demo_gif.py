"""Render the README animation: one photon reveals the object without absorption."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import numpy as np
import pygame
from PIL import Image

from quantum_counterfactuality.visualization.pygame_controller import (
    TOTAL_ANIMATION_DURATION,
    advance_animation,
    create_initial_state,
    run_batch_experiment,
    start_single_photon,
    toggle_dark_port_lock,
    toggle_object,
)
from quantum_counterfactuality.visualization.pygame_renderer import (
    WINDOW_SIZE,
    create_fonts,
    render_frame,
)

FRAME_SECONDS = 0.08
FINAL_HOLD_SECONDS = 2.5
OUTPUT_SIZE = (960, 600)


def render_demo(output_path: str | Path = "docs/images/pygame-lab.gif") -> Path:
    """Write a looping GIF of one sampled ``D0`` event at the balanced setting."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pygame.init()
    surface, fonts = pygame.Surface(WINDOW_SIZE), create_fonts()
    rng = np.random.default_rng(20261230)

    ready = toggle_dark_port_lock(toggle_object(create_initial_state()))
    ready = run_batch_experiment(ready, rng=rng)
    state = start_single_photon(ready, rng=rng)
    while state.animation.detected_at != "D0":
        state = start_single_photon(ready, rng=rng)

    frames = []
    for _ in range(int(TOTAL_ANIMATION_DURATION / FRAME_SECONDS) + 2):
        render_frame(surface, state, fonts)
        image = Image.frombytes("RGB", WINDOW_SIZE, pygame.image.tobytes(surface, "RGB"))
        frames.append(image.resize(OUTPUT_SIZE, Image.Resampling.LANCZOS))
        state = advance_animation(state, FRAME_SECONDS)
    pygame.quit()

    # One shared palette from the last frame, which shows every color. Maximum
    # coverage keeps small accents that median cut would merge into the background.
    palette = frames[-1].quantize(256, method=Image.Quantize.MAXCOVERAGE)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    durations = [int(FRAME_SECONDS * 1_000)] * (len(indexed) - 1)
    indexed[0].save(
        destination,
        save_all=True,
        append_images=indexed[1:],
        duration=[*durations, int(FINAL_HOLD_SECONDS * 1_000)],
        loop=0,
        optimize=True,
    )
    return destination


if __name__ == "__main__":
    print(render_demo())
