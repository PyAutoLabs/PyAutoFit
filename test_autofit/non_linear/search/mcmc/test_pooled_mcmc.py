"""
Emcee and Zeus on two cores: the same chain as on one core, and a process that exits. Dynesty,
which shares Zeus's worker pool, is included where a worker dies.

Every fit runs in its own interpreter, started as a plain script with a hard timeout. The fit
forks, which is unsafe in this pytest process once JAX has started (PyAutoFit#1828), and a worker
pool left open only shows when the interpreter exits: it waits for the workers forever. The
`fresh_interpreter` fixture cannot see that, because it terminates leftover workers itself.
"""
import importlib.util
import json
import multiprocessing
import os
import random
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import autofit as af
from autonerves import conf

TIMEOUT = 90

SEARCHES = [
    "Emcee",
    pytest.param(
        "Zeus",
        marks=pytest.mark.skipif(
            importlib.util.find_spec("zeus") is None,
            reason="zeus-mcmc (an optional extra) is not installed",
        ),
    ),
]


class UnevenAnalysis(af.ex.Analysis):
    """
    A likelihood whose run time depends on the parameters, so parallel jobs finish out of order.
    """

    def log_likelihood_function(self, instance, xp=np):
        if instance.centre > 50.0:
            time.sleep(0.005)
        return super().log_likelihood_function(instance)


class FailingAnalysis(af.ex.Analysis):
    """
    A likelihood which raises in a pool worker once sampling is under way.
    """

    calls = 0

    def log_likelihood_function(self, instance, xp=np):
        FailingAnalysis.calls += 1
        if FailingAnalysis.calls > 20:
            raise RuntimeError("likelihood failed in a worker")
        return super().log_likelihood_function(instance)


class KilledAnalysis(af.ex.Analysis):
    """
    A likelihood whose pool worker is killed once sampling is under way, as the operating system
    kills one when memory runs out.
    """

    calls = 0

    def log_likelihood_function(self, instance, xp=np):
        KilledAnalysis.calls += 1
        if KilledAnalysis.calls > 20 and multiprocessing.parent_process() is not None:
            os.kill(os.getpid(), signal.SIGKILL)
        return super().log_likelihood_function(instance)


def _fit(search_name, number_of_cores, analysis_name, output_path):
    """
    The script run in each fresh interpreter: fit, and print the samples as JSON.
    """
    conf.instance.push(
        new_path=str(Path(__file__).parents[3] / "config"), output_path=output_path
    )

    # Zeus draws from the global generators rather than the search's seed.
    random.seed(1)
    np.random.seed(1)

    data = af.ex.Gaussian(centre=50.0, normalization=25.0, sigma=10.0).model_data_from(
        xvalues=np.arange(100)
    )
    analysis = globals()[analysis_name](data=data, noise_map=np.full(100, 0.05))
    model = af.Model(af.ex.Gaussian)

    settings = (
        dict(nlive=30, maxcall=1000)
        if search_name == "DynestyStatic"
        else dict(nwalkers=12, nsteps=20)
    )

    result = getattr(af, search_name)(
        name="pooled",
        **settings,
        number_of_cores=number_of_cores,
        seed=1,
    ).fit(model=model, analysis=analysis)

    samples = result.samples.sample_list
    print(
        "RESULT"
        + json.dumps(
            {
                "parameters": result.samples.parameter_lists,
                "log_likelihoods": [sample.log_likelihood for sample in samples],
                "direct": [
                    af.ex.Analysis.log_likelihood_function(
                        analysis, sample.instance_for_model(model)
                    )
                    for sample in samples
                ],
            }
        ),
        flush=True,
    )


def _run(search_name, number_of_cores, analysis_name, output_path):
    """
    Run `_fit` in a fresh interpreter, failing (and killing it with its workers) if it has not
    exited within the timeout.
    """
    # Files rather than pipes, which a leaked worker would hold open.
    log_path = Path(output_path) / f"log_{number_of_cores}.txt"
    with open(log_path, "w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                __file__,
                search_name,
                str(number_of_cores),
                analysis_name,
                str(Path(output_path) / f"output_{number_of_cores}"),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            cwd=output_path,
            start_new_session=True,
        )
        try:
            returncode = process.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            pytest.fail(
                f"{search_name} on {number_of_cores} cores did not exit within {TIMEOUT} s:\n"
                f"{log_path.read_text()[-2000:]}"
            )
        finally:
            if hasattr(os, "killpg"):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.kill()
            process.wait(timeout=10)

    return returncode, log_path.read_text()


def _samples(*args):
    returncode, log = _run(*args)
    assert returncode == 0, log[-2000:]
    line = [line for line in log.splitlines() if "RESULT{" in line][-1]
    return json.loads(line.split("RESULT", 1)[1])


@pytest.mark.parametrize("search_name", SEARCHES)
def test_two_cores_match_one_core_and_exit(search_name, tmp_path):
    # Each fit is mostly the start-up of its own interpreter, so the two run side by side.
    with ThreadPoolExecutor(max_workers=2) as executor:
        serial, pooled = executor.map(
            lambda number_of_cores: _samples(
                search_name, number_of_cores, "UnevenAnalysis", str(tmp_path)
            ),
            (1, 2),
        )

    # Each stored log likelihood is that of its own parameters.
    assert pooled["log_likelihoods"] == pytest.approx(pooled["direct"], rel=1e-8)

    assert pooled["log_likelihoods"] == serial["log_likelihoods"]
    assert pooled["parameters"] == serial["parameters"]


@pytest.mark.parametrize("search_name", SEARCHES)
def test_exception_in_worker_propagates_and_exits(search_name, tmp_path):
    returncode, log = _run(search_name, 2, "FailingAnalysis", str(tmp_path))

    assert returncode == 1, log[-2000:]
    assert "RuntimeError: likelihood failed in a worker" in log


@pytest.mark.parametrize("search_name", [*SEARCHES, "DynestyStatic"])
def test_killed_worker_raises_and_exits(search_name, tmp_path):
    returncode, log = _run(search_name, 2, "KilledAnalysis", str(tmp_path))

    assert returncode == 1, log[-2000:]
    assert "worker processes died before returning their results" in log
    assert "exit code -9" in log


if __name__ == "__main__":
    _fit(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4])
