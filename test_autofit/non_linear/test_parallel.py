import pstats

import autofit as af
from autonerves import conf
from autofit.non_linear.parallel import SneakyPool


def log_likelihood(parameters):
    return -sum(value**2 for value in parameters)


def _profiles_of_a_pool(monkeypatch, parallel_profile):
    """
    The profiles two workers leave in the output of a search, after each has done a job.
    """
    monkeypatch.setitem(
        conf.instance["general"]["profiling"], "parallel_profile", parallel_profile
    )

    paths = af.DirectoryPaths(name="worker_profiles", path_prefix="parallel")
    paths.model = af.Model(af.ex.Gaussian)

    with SneakyPool(processes=2, fitness=None, paths=paths) as pool:
        assert list(pool.map(log_likelihood, [(1.0,), (2.0,)])) == [-1.0, -4.0]

    assert [process.exitcode for process in pool.processes] == [0, 0]

    return sorted(paths.profile_path.glob("sneaky_*.prof"))


def test__parallel_profile_on__each_worker_writes_its_profile(monkeypatch):
    profiles = _profiles_of_a_pool(monkeypatch, parallel_profile=True)

    assert len(profiles) == 2

    for profile in profiles:
        functions = {name for _, _, name in pstats.Stats(str(profile)).stats}
        assert "log_likelihood" in functions


def test__parallel_profile_off__no_profile_is_written(monkeypatch):
    assert _profiles_of_a_pool(monkeypatch, parallel_profile=False) == []
