import logging
from math import prod

import numpy as np
import pytest

from autofit.non_linear.grid.sensitivity.job import JobResult, MaskedJobResult


def _fitted_numbers(sensitivity, monkeypatch):
    """
    Run the sensitivity mapping and return the grid numbers whose jobs were actually fitted.
    """
    fitted = []

    original = sensitivity._make_job

    def make_job(number):
        job = original(number)
        original_perform = job.perform

        def perform():
            fitted.append(job.number)
            return original_perform()

        job.perform = perform
        return job

    monkeypatch.setattr(sensitivity, "_make_job", make_job)
    sensitivity.number_of_cores = 1

    result = sensitivity.run()

    return sorted(fitted), result


def test_normal_mode_fits_full_grid(sensitivity, monkeypatch):
    monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)

    fitted, result = _fitted_numbers(sensitivity, monkeypatch)

    assert fitted == list(range(prod(sensitivity.shape)))
    assert len(result) == prod(sensitivity.shape)


@pytest.mark.parametrize("level", ["1", "2"])
def test_test_mode_fits_one_cell(sensitivity, monkeypatch, caplog, level):
    monkeypatch.setenv("PYAUTO_TEST_MODE", level)

    with caplog.at_level(logging.INFO):
        fitted, result = _fitted_numbers(sensitivity, monkeypatch)

    assert len(fitted) == 1
    assert "fitting 1 of 8 sensitivity grid cells" in caplog.text

    # The result keeps the full grid shape, with the unfitted cells filled as masked cells.
    assert result.shape == sensitivity.shape
    assert len(result) == prod(sensitivity.shape)
    assert result.log_likelihood_differences.native.shape == sensitivity.shape
    assert result.log_evidences_base.native.shape == sensitivity.shape

    for number, sample in enumerate(result.samples):
        if number in fitted:
            assert not isinstance(sample, MaskedJobResult)
        else:
            assert isinstance(sample, MaskedJobResult)
            assert sample.log_likelihood == 0.0

    assert (sensitivity.paths.output_path / "results.csv").exists()


def test_test_mode_picks_central_cell(sensitivity, monkeypatch):
    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")
    sensitivity.number_of_steps = 3
    sensitivity.perturb_model.centre = 1.0
    sensitivity.perturb_model.normalization = 1.0

    fitted, result = _fitted_numbers(sensitivity, monkeypatch)

    assert sensitivity.shape == (3,)
    assert fitted == [1]
    assert result.shape == (3,)


def test_test_mode_respects_mask(sensitivity, monkeypatch):
    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")
    sensitivity.mask = np.zeros(sensitivity.shape, dtype=bool)
    # Every cell of a 2x2x2 grid is equally close to the centre, so without the mask cell 0 is chosen.
    sensitivity.mask[0, 0, 0] = True

    fitted, _ = _fitted_numbers(sensitivity, monkeypatch)

    assert len(fitted) == 1
    assert fitted != [0]


def test_test_mode_fully_masked_fits_nothing(masked_sensitivity, monkeypatch):
    monkeypatch.setenv("PYAUTO_TEST_MODE", "1")

    fitted, result = _fitted_numbers(masked_sensitivity, monkeypatch)

    assert fitted == []
    assert len(result) == prod(masked_sensitivity.shape)
