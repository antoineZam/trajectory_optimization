"""What the entry point does once training is over.

A window left open at the end of a run blocks the process until someone
closes it: under --multirun the next seed would not start before that.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from hydra.types import RunMode
from omegaconf import OmegaConf

import main
from conftest import TRACK_PATH
from utils.track import load_track_json


@pytest.mark.parametrize(
    ("mode", "flag", "expected"),
    [
        (RunMode.RUN, True, True),
        (RunMode.RUN, False, False),
        (RunMode.MULTIRUN, True, False),
        (RunMode.MULTIRUN, False, False),
    ],
)
def test_a_sweep_never_opens_a_window(monkeypatch, mode, flag, expected):
    monkeypatch.setattr(main.HydraConfig, "get", staticmethod(lambda: SimpleNamespace(mode=mode)))
    assert main.show_plots(OmegaConf.create({"show_plots": flag})) is expected


def test_the_exported_laps_are_saved_in_the_run_directory(tmp_path, monkeypatch):
    shown: list[bool] = []
    monkeypatch.setattr(main.plt, "show", lambda: shown.append(True))
    track = load_track_json(str(TRACK_PATH))
    lap = np.column_stack([track.centerline, np.zeros(len(track.centerline))])

    figure = tmp_path / "exported_laps.png"
    main.plot_exported_laps([str(TRACK_PATH)], {track.name: lap}, figure, show=False)

    assert figure.stat().st_size > 0
    assert not shown
