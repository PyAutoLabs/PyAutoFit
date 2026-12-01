import logging
import os
import warnings

import numpy as np
import pytest

import autofit as af
from autonerves import conf
from autofit.non_linear.paths.null import NullPaths

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


@pytest.fixture(name="mapper")
def make_mapper():
    return af.ModelMapper()


@pytest.fixture(name="mock_list")
def make_mock_list():
    return [af.Model(af.m.MockClassx4), af.Model(af.m.MockClassx4)]


@pytest.fixture(name="result")
def make_result():
    mapper = af.ModelMapper()
    mapper.component = af.m.MockClassx2Tuple
    # noinspection PyTypeChecker
    return af.mock.MockResult(
        samples_summary=af.m.MockSamplesSummary(
            model=mapper,
            prior_means=[0, 1],
        ),
    )


_THREAD_KEYS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
_HINT = "The non-linear search is using multiprocessing"


@pytest.fixture(name="unpinned_threads")
def make_unpinned_threads(monkeypatch):
    for key in _THREAD_KEYS:
        monkeypatch.setenv(key, "2")
    conf.instance["general"]["parallel"]["warn_environment_variables"] = True
    yield
    conf.instance["general"]["parallel"]["warn_environment_variables"] = False


def test__environment_variable_override(unpinned_threads, caplog):
    with caplog.at_level(logging.WARNING, logger="autofit.non_linear.search.runtime"):
        af.mock.MockSearch(number_of_cores=2)

    assert any(_HINT in r.getMessage() for r in caplog.records)


def test__unpinned_threads_raise_no_empty_warning(unpinned_threads):
    """The hint is logged once; no warning with no text rides beside it."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        af.mock.MockSearch(number_of_cores=2)

    assert not [w for w in caught if not str(w.message).strip()]
    assert not [w for w in caught if issubclass(w.category, af.exc.SearchWarning)]

class TestResult:
    def test_model(self, result):

        component = result.model.component
        assert component.one_tuple.one_tuple_0.mean == 0.5
        assert component.one_tuple.one_tuple_1.mean == 1

    def test_model_centred(self, result):

        component = result.model_centred.component
        assert component.one_tuple.one_tuple_0.mean == 0
        assert component.one_tuple.one_tuple_1.mean == 1
        assert component.one_tuple.one_tuple_0.sigma == 0.2
        assert component.one_tuple.one_tuple_1.sigma == 0.2

    def test_model_centred_absolute(self, result):
        component = result.model_centred_absolute(a=2.0).component
        assert component.one_tuple.one_tuple_0.mean == 0
        assert component.one_tuple.one_tuple_1.mean == 1
        assert component.one_tuple.one_tuple_0.sigma == 2.0
        assert component.one_tuple.one_tuple_1.sigma == 2.0

    def test_model_centred_relative(self, result):
        component = result.model_centred_relative(r=1.0).component
        assert component.one_tuple.one_tuple_0.mean == 0
        assert component.one_tuple.one_tuple_1.mean == 1
        assert component.one_tuple.one_tuple_0.sigma == 0.0
        assert component.one_tuple.one_tuple_1.sigma == 1.0

    def test_raises(self, result):
        with pytest.raises(af.exc.PriorException):
            result.model.mapper_from_prior_means(
                result.samples_summary.prior_means, a=2.0, r=1.0
            )


class TestSearchConfig:
    def test__explicit_params_accessible(self):
        search = af.DynestyStatic(nlive=100)
        assert search.nlive == 100

    def test__run_params_accessible(self):
        search = af.DynestyStatic(dlogz=0.5)
        assert search.dlogz == 0.5

    def test__unique_tag(self):
        search = af.DynestyStatic(unique_tag="my_tag")
        assert search.unique_tag == "my_tag"

    def test__path_prefix_and_name(self):
        from pathlib import Path

        search = af.DynestyStatic(
            path_prefix="prefix",
            name="my_search",
        )
        assert search.path_prefix == Path("prefix")
        assert search.name == "my_search"

    def test__identifier_fields_differ_across_searches(self):
        emcee = af.Emcee()
        dynesty = af.DynestyStatic()

        assert emcee.__identifier_fields__ != dynesty.__identifier_fields__
        assert "nwalkers" in emcee.__identifier_fields__
        assert "nlive" in dynesty.__identifier_fields__

    def test__bypass_fake_samples_support_multi_batch_checks(self):
        model = af.Model(af.m.MockClassx2)
        parameter_vector = [1.0, 2.0]

        sample_list = af.DynestyStatic._build_fake_samples(
            model=model,
            parameter_vector=parameter_vector,
            log_likelihood=-10.0,
        )

        assert len(sample_list) == 4
        assert sample_list[0].parameter_lists_for_model(model) == parameter_vector
        assert sample_list[0].log_likelihood == -10.0
        assert [sample.log_likelihood for sample in sample_list] == [
            -10.0,
            -11.0,
            -12.0,
            -13.0,
        ]
        assert all(sample.weight > 0.0 for sample in sample_list)


class TestBypassFakeSamplesSizeRealistic:
    """
    PYAUTO_TEST_MODE_SAMPLES=N makes the bypass write N samples so
    samples.csv row count / byte size match a production sampler stage
    (PyAutoFit#1379; design locked on #1378).
    """

    def _samples_pdf(self, model, sample_list):
        from autofit.non_linear.samples.pdf import SamplesPDF

        return SamplesPDF(
            model=model,
            sample_list=sample_list,
            samples_info={
                "total_iterations": 1,
                "time": 0.0,
                "log_evidence": -10.0,
            },
        )

    def test__env_unset__legacy_four_samples_byte_identical(self, monkeypatch):
        monkeypatch.delenv("PYAUTO_TEST_MODE_SAMPLES", raising=False)

        model = af.Model(af.m.MockClassx2)
        parameter_vector = [1.0, 2.0]

        sample_list = af.DynestyStatic._build_fake_samples(
            model=model,
            parameter_vector=parameter_vector,
            log_likelihood=-10.0,
        )

        assert len(sample_list) == 4
        assert sample_list[0].parameter_lists_for_model(model) == [1.0, 2.0]
        assert sample_list[1].parameter_lists_for_model(model) == [1.001, 2.002]
        assert sample_list[2].parameter_lists_for_model(model) == [0.999, 1.998]
        assert sample_list[3].parameter_lists_for_model(model) == [1.002, 2.004]
        assert [sample.weight for sample in sample_list] == [1.0, 0.5, 0.25, 0.125]

    def test__env_below_four__raises(self, monkeypatch):
        monkeypatch.setenv("PYAUTO_TEST_MODE_SAMPLES", "3")

        with pytest.raises(ValueError):
            af.DynestyStatic._build_fake_samples(
                model=af.Model(af.m.MockClassx2),
                parameter_vector=[1.0, 2.0],
                log_likelihood=-10.0,
            )

    def test__large_n__structure_and_determinism(self, monkeypatch):
        monkeypatch.setenv("PYAUTO_TEST_MODE_SAMPLES", "50")

        model = af.Model(af.m.MockClassx2)
        parameter_vector = [1.0, 2.0]

        sample_list = af.DynestyStatic._build_fake_samples(
            model=model,
            parameter_vector=parameter_vector,
            log_likelihood=-10.0,
        )

        assert len(sample_list) == 50

        # Best sample is the unperturbed prior median, first, as in the
        # 4-sample branch; likelihoods are monotone decreasing from it.
        assert sample_list[0].parameter_lists_for_model(model) == [1.0, 2.0]
        assert sample_list[0].log_likelihood == -10.0
        assert sample_list[-1].log_likelihood == -10.0 - 49.0

        weights = [sample.weight for sample in sample_list]
        assert all(w > 0.0 for w in weights)
        assert weights == sorted(weights, reverse=True)
        assert sum(weights) == pytest.approx(1.0)

        # Perturbed parameters stay within the 1e-3 scatter scale.
        for sample in sample_list[1:]:
            params = sample.parameter_lists_for_model(model)
            assert params[0] == pytest.approx(1.0, abs=1e-2)
            assert params[1] == pytest.approx(2.0, abs=2e-2)

        # Fixed seed: a second call reproduces the set exactly.
        sample_list_repeat = af.DynestyStatic._build_fake_samples(
            model=model,
            parameter_vector=parameter_vector,
            log_likelihood=-10.0,
        )
        assert [
            s.parameter_lists_for_model(model) for s in sample_list_repeat
        ] == [s.parameter_lists_for_model(model) for s in sample_list]

    def test__zero_valued_parameter__perturbed_like_legacy_branch(
        self, monkeypatch
    ):
        monkeypatch.setenv("PYAUTO_TEST_MODE_SAMPLES", "20")

        model = af.Model(af.m.MockClassx2)

        sample_list = af.DynestyStatic._build_fake_samples(
            model=model,
            parameter_vector=[0.0, 2.0],
            log_likelihood=-10.0,
        )

        for sample in sample_list[1:]:
            params = sample.parameter_lists_for_model(model)
            assert params[0] != 0.0
            assert abs(params[0]) < 1e-2

    def test__summary_and_median_pdf_on_synthetic_set(self, monkeypatch):
        monkeypatch.setenv("PYAUTO_TEST_MODE_SAMPLES", "50")

        model = af.Model(af.m.MockClassx2)

        sample_list = af.DynestyStatic._build_fake_samples(
            model=model,
            parameter_vector=[1.0, 2.0],
            log_likelihood=-10.0,
        )
        samples = self._samples_pdf(model=model, sample_list=sample_list)

        # Max weight ~10/N < 0.99, so the real weighted-quantile path runs
        # (the 4-sample branch's max weight 1.0 forces the unconverged
        # fallback) — this is the production-representative code path.
        assert samples.pdf_converged is True

        median_pdf = samples.median_pdf(as_instance=False)
        assert median_pdf[0] == pytest.approx(1.0, abs=1e-2)
        assert median_pdf[1] == pytest.approx(2.0, abs=2e-2)

        summary = samples.summary()
        assert summary.max_log_likelihood_sample.log_likelihood == -10.0

        lower, upper = samples.values_at_sigma(sigma=1.0, as_instance=False)
        assert all(np.isfinite(lower)) and all(np.isfinite(upper))
        lower, upper = samples.values_at_sigma(sigma=3.0, as_instance=False)
        assert all(np.isfinite(lower)) and all(np.isfinite(upper))

        instance = samples.max_log_likelihood()
        assert instance.one == 1.0
        assert instance.two == 2.0

    def test__write_table_round_trip(self, monkeypatch, tmp_path):
        import csv

        monkeypatch.setenv("PYAUTO_TEST_MODE_SAMPLES", "100")

        model = af.Model(af.m.MockClassx2)

        sample_list = af.DynestyStatic._build_fake_samples(
            model=model,
            parameter_vector=[1.0, 2.0],
            log_likelihood=-10.0,
        )
        samples = self._samples_pdf(model=model, sample_list=sample_list)

        filename = tmp_path / "samples.csv"
        samples.write_table(filename=filename)

        with open(filename) as f:
            rows = list(csv.reader(f))

        assert len(rows) == 101
        headers = [h.strip() for h in rows[0]]
        assert headers == model.joined_paths + [
            "log_likelihood",
            "log_prior",
            "log_posterior",
            "weight",
        ]

        # Every written weight stays above the output.yaml
        # samples_weight_threshold (1e-10), so threshold-applying loads
        # keep the full set (cf. PyAutoFit#1375).
        weight_index = headers.index("weight")
        weights = [float(row[weight_index]) for row in rows[1:]]
        assert min(weights) > 1.0e-10

    def test__functional_at_fifty_thousand(self, monkeypatch):
        monkeypatch.setenv("PYAUTO_TEST_MODE_SAMPLES", "50000")

        model = af.Model(af.m.MockClassx2)

        sample_list = af.DynestyStatic._build_fake_samples(
            model=model,
            parameter_vector=[1.0, 2.0],
            log_likelihood=-10.0,
        )

        assert len(sample_list) == 50000
        assert sample_list[0].parameter_lists_for_model(model) == [1.0, 2.0]

        weights = np.array([sample.weight for sample in sample_list])
        assert weights.sum() == pytest.approx(1.0)
        assert weights.min() > 1.0e-10


class TestUpdaterPathsRefresh:
    """
    The cached ``SearchUpdater`` must be invalidated when ``self.paths``
    is reassigned to a new object — otherwise output (samples, viz,
    profiling) keeps writing under the FIRST paths the search ever saw.
    The EP loop does this routinely:
    ``AbstractSearch.optimise(factor_approx)`` reassigns ``self.paths``
    to a fresh ``SubDirectoryPaths`` per factor and per EP iteration.
    """

    def test__updater_refreshes_when_paths_reassigned(self):
        search = af.DynestyStatic(name="updater_paths_test_a")
        first_updater = search._updater
        first_paths = search.paths
        # Sanity: cache hit on second access with no path change.
        assert search._updater is first_updater

        search.paths = af.DirectoryPaths(name="updater_paths_test_b")
        second_updater = search._updater

        assert second_updater is not first_updater, (
            "Expected a fresh SearchUpdater after self.paths was reassigned"
        )
        assert second_updater._paths is search.paths
        assert second_updater._paths is not first_paths


class TestLabels:
    def test_param_names(self):
        model = af.Model(af.m.MockClassx4)
        assert [
            "one",
            "two",
            "three",
            "four",
        ] == model.model_component_and_parameter_names

    def test_label_config(self):
        assert conf.instance["notation"]["label"]["label"]["one"] == "one_label"
        assert conf.instance["notation"]["label"]["label"]["two"] == "two_label"
        assert conf.instance["notation"]["label"]["label"]["three"] == "three_label"
        assert conf.instance["notation"]["label"]["label"]["four"] == "four_label"


class TestBypassWritesCompleted:
    """
    A bypassed fit (PYAUTO_TEST_MODE=2/3) must mark itself complete, exactly
    as start_resume_fit does — otherwise paths.is_complete stays False and a
    rerun re-bypasses the whole pipeline instead of resuming from the
    completed output (found by the SLaM resume profiler, autolens_profiling#70).
    """

    def test__bypass_marks_complete__second_fit_takes_completed_path(
        self, monkeypatch
    ):
        monkeypatch.setenv("PYAUTO_TEST_MODE", "3")

        unique_tag = "bypass_completed_test"

        model = af.Model(af.m.MockClassx2)
        analysis = af.m.MockAnalysis()

        search = af.DynestyStatic(name="bypass_completed", unique_tag=unique_tag)
        search.fit(model=model, analysis=analysis)

        # Under the test config's `remove_files: true` only the zip remains
        # after fit() — the marker must have been zipped up with the output.
        import zipfile
        from pathlib import Path

        with zipfile.ZipFile(search.paths._zip_path) as f:
            assert ".completed" in {Path(n).name for n in f.namelist()}

        search_resumed = af.DynestyStatic(
            name="bypass_completed", unique_tag=unique_tag
        )

        def _poison(*args, **kwargs):
            raise AssertionError(
                "start_resume_fit taken — the .completed marker is missing"
            )

        monkeypatch.setattr(search_resumed, "start_resume_fit", _poison)

        result = search_resumed.fit(
            model=af.Model(af.m.MockClassx2), analysis=af.m.MockAnalysis()
        )

        assert result is not None


class _SaveResultsRecordingAnalysis(af.m.MockAnalysis):
    """Records every call its output hooks receive, so a test can assert the
    bypass ran them rather than inspecting files (the test config runs with
    `remove_files: true`)."""

    def __init__(self):
        super().__init__()
        self.save_results_calls = []
        self.save_results_combined_calls = []

    def log_likelihood_function(self, instance):
        # A float, not `MockAnalysis`' `[1]`: mode 2 calls the likelihood once
        # and casts the return with `float()`.
        return 1.0

    def save_results(self, paths, result):
        self.save_results_calls.append((paths, result))

    def save_results_combined(self, paths, result):
        self.save_results_combined_calls.append((paths, result))


class TestBypassCallsSaveResults:
    """
    The bypass (PYAUTO_TEST_MODE=2/3) promises "all expected output files so
    that downstream code sees a complete result folder", but it wrote only
    samples, samples_summary and the .completed marker — it never ran the
    analysis' own output hooks, which start_resume_fit calls unconditionally.
    Any script that writes a file in `save_results` and reads it back after the
    fit therefore failed under smoke: autofit_workspace
    `overview_2_scientific_workflow` died on a missing `science_summary.json`
    in Heart's workspace-smoke run (PyAutoFit #1624).

    The hooks are NOT gated on `skip_fit_output()` — the normal path does not
    gate them either, and the smoke profile that exposed the bug sets
    `PYAUTO_SKIP_FIT_OUTPUT=1`, so gating would reproduce the bug under exactly
    the conditions this fix targets.
    """

    @pytest.mark.parametrize("mode", ["2", "3"])
    def test__bypassed_fit__calls_both_save_results_hooks_with_paths_and_result(
        self, monkeypatch, mode
    ):
        monkeypatch.setenv("PYAUTO_TEST_MODE", mode)

        analysis = _SaveResultsRecordingAnalysis()

        search = af.DynestyStatic(
            name=f"bypass_save_results_{mode}",
            unique_tag=f"bypass_save_results_{mode}_test",
        )

        result = search.fit(model=af.Model(af.m.MockClassx2), analysis=analysis)

        assert len(analysis.save_results_calls) == 1
        assert len(analysis.save_results_combined_calls) == 1

        for paths, recorded_result in (
            analysis.save_results_calls[0],
            analysis.save_results_combined_calls[0],
        ):
            assert paths is search.paths
            assert recorded_result is result


class _FitExceptionAnalysis(af.m.MockAnalysis):
    """Analysis whose likelihood always raises `FitException`, mimicking a
    pathological instance (non-PD inversion / NaN Delaunay mesh) that a real
    sampler would resample away."""

    def log_likelihood_function(self, instance):
        raise af.exc.FitException("pathological instance (test)")


class TestBypassToleratesFitException:
    """
    In test mode 2 the bypass calls the likelihood once to verify it works. A
    single unlucky instance raising `FitException` (a resample signal a real
    sampler absorbs) must NOT hard-fail the run — otherwise flaky pixelization
    scripts intermittently break CI smoke (autolens_workspace#307, PyAutoLens#640).
    Only `FitException` is tolerated; genuine errors still propagate.
    """

    def test__test_mode_2__fitexception_tolerated__fit_completes_with_sentinel(
        self, monkeypatch
    ):
        monkeypatch.setenv("PYAUTO_TEST_MODE", "2")

        search = af.DynestyStatic(
            name="bypass_fitexception", unique_tag="bypass_fitexception_test"
        )

        result = search.fit(
            model=af.Model(af.m.MockClassx2), analysis=_FitExceptionAnalysis()
        )

        assert result is not None
        # The failed verification eval falls back to the -1.0e99 sentinel, the
        # same effect as a resample-to-reject.
        assert float(result.samples.max_log_likelihood_sample.log_likelihood) == pytest.approx(
            -1.0e99
        )

    def test__test_mode_2__non_fitexception_still_propagates(self, monkeypatch):
        monkeypatch.setenv("PYAUTO_TEST_MODE", "2")

        class _BrokenAnalysis(af.m.MockAnalysis):
            def log_likelihood_function(self, instance):
                raise ValueError("a genuine bug, not a resample signal")

        search = af.DynestyStatic(
            name="bypass_broken", unique_tag="bypass_broken_test"
        )

        with pytest.raises(ValueError):
            search.fit(model=af.Model(af.m.MockClassx2), analysis=_BrokenAnalysis())


class _ConstantLikelihoodAnalysis(af.m.MockAnalysis):
    """`MockAnalysis` maps its likelihood over the model, which returns a list
    for the collections below; the bypass wants a single float."""

    def log_likelihood_function(self, instance):
        return 1.0


class _Ordered:
    """A one-parameter component; two of them plus an ordering assertion is the
    standard idiom for breaking an exchange degeneracy."""

    def __init__(self, value=1.0):
        self.value = value


def _tied_assertion_model():
    """Identical priors either side of an ordering assertion — so the two
    parameters tie *exactly* at the prior medians the bypass evaluates at."""
    model = af.Collection(
        first=af.Model(_Ordered, value=af.UniformPrior(0.1, 10.0)),
        second=af.Model(_Ordered, value=af.UniformPrior(0.1, 10.0)),
    )
    model.add_assertion(model.first.value < model.second.value)
    return model


def _impossible_assertion_model():
    """Disjoint priors ordered the wrong way round: no draw can satisfy it."""
    model = af.Collection(
        first=af.Model(_Ordered, value=af.UniformPrior(5.0, 10.0)),
        second=af.Model(_Ordered, value=af.UniformPrior(0.1, 1.0)),
    )
    model.add_assertion(model.first.value < model.second.value)
    return model


class TestBypassToleratesAssertionTies:
    """
    The bypass has no sampler, so it evaluates the model at a point it picks
    itself — the prior medians. A model whose components share priors and carry
    an ordering assertion (e.g. PyAutoCTI trap models with
    `trap_0.release_timescale < trap_1.release_timescale`) ties exactly there,
    so `check_assertions` rejects it and the run hard-fails on an artifact of
    the bypass's own choice of point. A real search resamples past this
    (PyAutoFit #1519).

    Mode 3 is affected as well as mode 2. It never calls the likelihood, but the
    vector the bypass *stores* is the one `result.max_log_likelihood_instance`
    reconstructs, and `SamplesSummary.max_log_likelihood` raises rather than
    falling back to another stored sample — every fake sample is the same point
    scaled uniformly, which preserves the tie anyway.
    """

    @pytest.mark.parametrize("mode", ["2", "3"])
    def test__tied_assertion__fit_completes_and_result_instance_reconstructs(
        self, monkeypatch, mode
    ):
        monkeypatch.setenv("PYAUTO_TEST_MODE", mode)

        result = af.DynestyStatic(
            name=f"bypass_assertion_tie_{mode}",
            unique_tag=f"bypass_assertion_tie_{mode}_test",
        ).fit(model=_tied_assertion_model(), analysis=_ConstantLikelihoodAnalysis())

        # The result must be constructible, not just the fit survivable: the
        # stored vector is re-instantiated here, assertions and all.
        instance = result.max_log_likelihood_instance

        assert instance.first.value < instance.second.value

    def test__tied_assertion__chosen_point_is_deterministic_across_modes(
        self, monkeypatch
    ):
        values = []

        for mode in ("2", "3"):
            monkeypatch.setenv("PYAUTO_TEST_MODE", mode)
            result = af.DynestyStatic(
                name=f"bypass_assertion_seed_{mode}",
                unique_tag=f"bypass_assertion_seed_{mode}_test",
            ).fit(model=_tied_assertion_model(), analysis=_ConstantLikelihoodAnalysis())
            instance = result.max_log_likelihood_instance
            values.append([instance.first.value, instance.second.value])

        # A fixed seed, so smoke runs stay reproducible and the two modes agree.
        assert values[0] == pytest.approx(values[1])

    @pytest.mark.parametrize("mode", ["2", "3"])
    def test__unsatisfiable_assertion__bounded_failure_is_clear(
        self, monkeypatch, mode
    ):
        from autofit.non_linear.search import test_mode_bypass

        monkeypatch.setenv("PYAUTO_TEST_MODE", mode)
        monkeypatch.setattr(
            test_mode_bypass,
            "TEST_MODE_REPRESENTATIVE_MAX_ATTEMPTS",
            2,
        )

        with pytest.raises(
            af.exc.FitException,
            match=(
                "could not find a parameter vector satisfying the model's "
                "assertions after 2 attempts"
            ),
        ) as error:
            af.DynestyStatic(
                name=f"bypass_assertion_impossible_{mode}",
                unique_tag=f"bypass_assertion_impossible_{mode}_test",
            ).fit(
                model=_impossible_assertion_model(),
                analysis=_ConstantLikelihoodAnalysis(),
            )

        assert isinstance(error.value.__cause__, af.exc.FitException)


class _RejectsLowValue:
    def __init__(self, value):
        if value < 0.75:
            raise af.exc.FitException("value must be at least 0.75")
        self.value = value


class _RejectsLowValueUnexpectedly:
    def __init__(self, value):
        if value < 0.75:
            raise ValueError("unexpected constructor failure")
        self.value = value


class _AlwaysRejects:
    def __init__(self, value):
        raise af.exc.FitException("no valid instance exists")


class _RejectedFinalSampleSearch(af.mock.MockSearch):
    """Search double whose reduced sampler returns one rejected region."""

    def __init__(self, samples):
        super().__init__(fit_fast=False, paths=NullPaths())
        self._rejected_samples = samples

    def _fit(self, model, analysis):
        return object(), object()

    def perform_update(
        self,
        model,
        analysis,
        during_analysis,
        fitness=None,
        search_internal=None,
    ):
        return self._rejected_samples


class _TaggedSamplesPDF(af.SamplesPDF):
    """Proves test-mode recovery retains the sampler's concrete sample type."""

    pass


def _model_and_rejected_samples(cls):
    model = af.Model(cls)
    model.value = af.UniformPrior(lower_limit=0.0, upper_limit=1.0)
    sample_list = af.DynestyStatic._build_fake_samples(
        model=model,
        parameter_vector=[0.1],
        log_likelihood=-1.0e99,
    )
    samples = af.SamplesPDF(
        model=model,
        sample_list=sample_list,
        samples_info={"log_evidence": -1.0e99},
    )
    return model, samples


class TestReducedModeRejectedFinalSample:
    def test__test_mode_1__fitexception_gets_valid_representative(self, monkeypatch):
        monkeypatch.setenv("PYAUTO_TEST_MODE", "1")
        model, rejected_samples = _model_and_rejected_samples(_RejectsLowValue)

        result = _RejectedFinalSampleSearch(samples=rejected_samples).fit(
            model=model,
            analysis=af.m.MockAnalysis(),
        )

        assert result.samples_summary.instance.value >= 0.75
        assert result.samples.max_log_likelihood_sample.log_likelihood == pytest.approx(
            -1.0e99
        )
        assert all(instance.value >= 0.75 for instance in result.samples.instances)

    def test__test_mode_1__factor_graph_children_and_sample_type_are_preserved(
        self, monkeypatch
    ):
        monkeypatch.setenv("PYAUTO_TEST_MODE", "1")

        shared_value = af.UniformPrior(lower_limit=0.0, upper_limit=1.0)
        factor_models = [
            af.Collection(galaxies=af.Model(_RejectsLowValue, value=shared_value))
            for _ in range(2)
        ]
        factor_graph = af.FactorGraphModel(
            *[
                af.AnalysisFactor(
                    prior_model=factor_model,
                    analysis=af.m.MockAnalysis(),
                )
                for factor_model in factor_models
            ]
        )
        model = factor_graph.global_prior_model
        rejected_samples = _TaggedSamplesPDF(
            model=model,
            sample_list=af.Sample.from_lists(
                model=model,
                parameter_lists=[[0.1]],
                log_likelihood_list=[-1.0e99],
                log_prior_list=[0.0],
                weight_list=[1.0],
            ),
            samples_info={"log_evidence": -1.0e99, "sampler_marker": "retained"},
        )

        result = _RejectedFinalSampleSearch(samples=rejected_samples).fit(
            model=model,
            analysis=factor_graph,
        )

        assert type(result.samples) is _TaggedSamplesPDF
        assert result.samples.samples_info["sampler_marker"] == "retained"
        assert len(result) == 2
        assert all(child.instance.galaxies.value >= 0.75 for child in result)

    def test__test_mode_1__valid_factor_graph_children_keep_per_analysis_model(
        self, monkeypatch
    ):
        """Validation must not leave child results bound to a cached global instance."""
        monkeypatch.setenv("PYAUTO_TEST_MODE", "1")

        shared_value = af.UniformPrior(lower_limit=0.0, upper_limit=1.0)
        factor_models = [
            af.Collection(galaxies=af.Model(_RejectsLowValue, value=shared_value))
            for _ in range(2)
        ]
        factor_graph = af.FactorGraphModel(
            *[
                af.AnalysisFactor(
                    prior_model=factor_model,
                    analysis=af.m.MockAnalysis(),
                )
                for factor_model in factor_models
            ]
        )
        model = factor_graph.global_prior_model
        valid_samples = _TaggedSamplesPDF(
            model=model,
            sample_list=af.Sample.from_lists(
                model=model,
                parameter_lists=[[0.9]],
                log_likelihood_list=[1.0],
                log_prior_list=[0.0],
                weight_list=[1.0],
            ),
            samples_info={"log_evidence": 1.0, "sampler_marker": "retained"},
        )

        result = _RejectedFinalSampleSearch(samples=valid_samples).fit(
            model=model,
            analysis=factor_graph,
        )

        assert type(result.samples) is _TaggedSamplesPDF
        assert len(result) == 2
        assert all(
            child.instance.galaxies.value == pytest.approx(0.9) for child in result
        )

    def test__normal_mode__reconstruction_failure_raises_samples_exception(
        self, monkeypatch
    ):
        monkeypatch.delenv("PYAUTO_TEST_MODE", raising=False)
        model, rejected_samples = _model_and_rejected_samples(_RejectsLowValue)

        result = _RejectedFinalSampleSearch(samples=rejected_samples).fit(
            model=model,
            analysis=af.m.MockAnalysis(),
        )

        with pytest.raises(af.exc.SamplesException) as error:
            result.samples_summary.instance

        assert isinstance(error.value.__cause__, af.exc.FitException)

    def test__test_mode_1__non_fitexception_still_propagates(self, monkeypatch):
        monkeypatch.setenv("PYAUTO_TEST_MODE", "1")
        model, rejected_samples = _model_and_rejected_samples(
            _RejectsLowValueUnexpectedly
        )

        with pytest.raises(ValueError, match="unexpected constructor failure"):
            _RejectedFinalSampleSearch(samples=rejected_samples).fit(
                model=model,
                analysis=af.m.MockAnalysis(),
            )

    def test__test_mode_1__bounded_failure_is_clear(self, monkeypatch):
        from autofit.non_linear.search import test_mode_bypass

        monkeypatch.setenv("PYAUTO_TEST_MODE", "1")
        monkeypatch.setattr(
            test_mode_bypass,
            "TEST_MODE_REPRESENTATIVE_MAX_ATTEMPTS",
            2,
        )
        model, rejected_samples = _model_and_rejected_samples(_AlwaysRejects)

        with pytest.raises(
            af.exc.FitException,
            match="could not construct a valid representative result after 2 attempts",
        ):
            _RejectedFinalSampleSearch(samples=rejected_samples).fit(
                model=model,
                analysis=af.m.MockAnalysis(),
            )


def _unknown_kwarg_messages(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if "unknown keyword argument" in record.getMessage()
    ]


def test_unknown_constructor_kwarg_logs_a_warning(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        search = af.DynestyStatic(nlive_typo=10)

    assert search.kwargs == {"nlive_typo": 10}
    messages = _unknown_kwarg_messages(caplog)
    assert len(messages) == 1
    assert "'nlive_typo'" in messages[0]
    assert "DynestyStatic" in messages[0]


def test_search_json_round_trip_logs_no_unknown_kwarg(caplog):
    import json
    import logging

    loaded_dict = json.loads(json.dumps(af.to_dict(af.DynestyStatic())))

    with caplog.at_level(logging.WARNING):
        af.from_dict(loaded_dict)

    assert _unknown_kwarg_messages(caplog) == []


def test_settings_search_dict_for_filters_use_jax_vmap(caplog):
    import logging

    settings_search = af.SettingsSearch(path_prefix="settings_search_test")

    assert "use_jax_vmap" in settings_search.search_dict
    # The deprecated knob keeps its key (search_dict keeps its shape); its default is
    # None, which a search reads as "batched when the analysis is JAX" and never warns.
    assert settings_search.search_dict_for(af.Nautilus)["use_jax_vmap"] is None
    assert "use_jax_vmap" not in settings_search.search_dict_for(af.DynestyStatic)

    with caplog.at_level(logging.WARNING):
        af.DynestyStatic(**settings_search.search_dict_for(af.DynestyStatic))

    assert _unknown_kwarg_messages(caplog) == []


def test_settings_search_dict_splatted_into_any_search_logs_no_unknown_kwarg(caplog):
    """
    ``SettingsSearch.search_dict`` hands every search the deprecated
    ``use_jax_vmap=None``; only the searches that accept it read it, and its default
    is never reported as unknown to the others (search-extensibility A5).
    """
    import logging

    settings_search = af.SettingsSearch(path_prefix="settings_search_test")

    with caplog.at_level(logging.WARNING):
        af.DynestyStatic(**settings_search.search_dict)
        af.Emcee(**settings_search.search_dict)
        af.Nautilus(**settings_search.search_dict)

    assert _unknown_kwarg_messages(caplog) == []


def test_a_set_use_jax_vmap_on_a_search_without_it_is_still_unknown(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        af.Emcee(use_jax_vmap=True)

    messages = _unknown_kwarg_messages(caplog)
    assert len(messages) == 1
    assert "'use_jax_vmap'" in messages[0]


def test_a_kwarg_an_mro_init_names_is_not_unknown(caplog):
    """
    The guard warns only about keys no ``__init__`` in the MRO consumes: a subclass
    that names an argument and passes it on through ``**kwargs`` is not warned about.
    """
    import logging

    class Forwarding(af.Drawer):
        def __init__(self, extra_setting=1, **kwargs):
            super().__init__(extra_setting=extra_setting, **kwargs)

    with caplog.at_level(logging.WARNING):
        Forwarding(extra_setting=2)
        Forwarding(extra_typo=3)

    messages = _unknown_kwarg_messages(caplog)
    assert len(messages) == 1
    assert "'extra_typo'" in messages[0]


def test_deprecated_jax_knobs_warn_only_when_passed():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        af.SettingsSearch(path_prefix="settings_search_test")
        af.Nautilus()
        af.DynestyStatic()

    with pytest.warns(FutureWarning, match="SettingsSearch\\(use_jax_vmap"):
        af.SettingsSearch(path_prefix="settings_search_test", use_jax_vmap=True)
    with pytest.warns(FutureWarning, match="Nautilus\\(use_jax_vmap"):
        af.Nautilus(use_jax_vmap=False)
    with pytest.warns(FutureWarning, match="DynestyStatic\\(use_jax_jit"):
        af.DynestyStatic(use_jax_jit=True)
