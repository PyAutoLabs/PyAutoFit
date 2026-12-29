"""
Diagnostics and monitoring for expectation-propagation fits.

An EP fit is a sequence of per-factor updates to a global mean-field
approximation. This module records that sequence so it can be inspected
while the fit runs and analysed after it finishes:

- ``EPDiagnostics`` — collects one snapshot per factor update (status,
  factor log-evidence, KL step size, and every variable's mean/std) and
  writes them as machine-readable CSVs and a matplotlib evolution plot.
- ``mean_field_summary`` — a human-readable table of a mean field,
  suitable for printing at the end of any example or script.
- ``check_sigma_collapse`` — guards against two collapse pathologies.
  First, the one from PyAutoFit issue #1332 (F10): repeated undamped EP
  updates over-count shared information and every sigma collapses
  towards zero around the starting point (rather than the data).
  Second, the *hierarchical parent-scale* collapse of PyAutoFit issue
  #1405: the scale hyperparameter of a ``HierarchicalFactor``'s parent
  distribution settles near zero with an error bar that is
  over-confident only *relative to that mean* — reporting "no scatter"
  as a confident answer. The two need different tests; see
  ``check_sigma_collapse``.

Outputs written to the EP output folder by ``EPOptimiser`` when paths
are enabled:

- ``ep_history.csv`` — one row per factor update:
  ``step, factor, success, updated, flag, log_evidence, kl_divergence,
  reverted_variables, seconds``
- ``mean_field_history.csv`` — one row per (factor update, variable):
  ``step, factor, variable, mean, std``
- ``mean_field_evolution.png`` — per-variable mean ± std vs update.
"""
from copy import copy
import csv
import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

import numpy as np

from autofit.graphical.expectation_propagation.ep_mean_field import (
    _NONFINITE_EVIDENCE_CAUSES,
    EPMeanField,
)
from autofit.graphical.expectation_propagation.factor_messages import (
    ChangedEvidenceTerms,
    MeanFieldKL,
)

logger = logging.getLogger(__name__)

#: Argument names by which a parent distribution's *scale* parameter is
#: recognised on a ``HierarchicalFactor``. ``GaussianPrior`` and
#: ``LogGaussianPrior`` call it ``sigma``; the others are accepted so a
#: distribution that names it differently is still covered.
#: Shared with ``_HierarchicalFactor.scale_variables`` (the variables the
#: moment projection integrates by quadrature); this module imports nothing
#: from ``autofit``, so both can import it without a cycle.
_SCALE_ARGUMENT_NAMES = frozenset({"sigma", "scale", "std", "stddev"})


def _scalar_mean_std(message) -> Tuple[float, float]:
    """
    Reduce a message's mean/std to scalars for logging.

    Scalar variables pass through; array (plated) variables are
    summarised as the mean of their means and the maximum of their
    stds — the max is chosen so a single collapsing element is not
    hidden by averaging.

    The std is derived from ``variance``, which every message family
    exposes (``TransformedMessage`` — e.g. any ``UniformPrior``-backed
    variable — has no ``std`` attribute).
    """
    mean = np.asarray(message.mean, dtype=float)
    std = np.sqrt(np.asarray(message.variance, dtype=float))
    return float(mean.mean()), float(std.max())


class EPDiagnostics:
    def __init__(self):
        """
        Collects a per-factor-update record of an EP fit.

        ``EPOptimiser`` calls ``snapshot`` after every factor update.
        Each snapshot stores the update's status, the current global
        log-evidence, the KL divergence of the global mean field from
        the previous snapshot (the "step size" EP convergence watches),
        and every variable's (mean, std).
        """
        self.factor_rows: List[dict] = []
        self.scale_variables: Set[str] = set()
        self._previous_approx: Optional[EPMeanField] = None
        self._mean_field_kl = MeanFieldKL()
        self._changed_evidence_terms = ChangedEvidenceTerms()
        # Per step, the (position, mean, std) of each variable whose message the
        # update replaced: every variable at step 0, those of one factor after it.
        # `variable_rows` spells out the rest, a row per variable at every step.
        self._variable_names: List[str] = []
        self._variable_changes: List[List[Tuple[int, float, float]]] = []
        # The rows themselves, once assigned or no longer expressible as changes.
        self._explicit_rows: Optional[List[dict]] = None
        self._step = 0
        # {term label: (first step, kind)} for every non-finite term of the
        # log evidence seen during the run (PyAutoFit#1713).
        self.evidence_nonfinite: Dict[str, Tuple[int, str]] = {}

    def register_hierarchical_scales(self, factor_graph) -> None:
        """
        Record which variables are hierarchical parent *scale*
        hyperparameters, so ``check_sigma_collapse`` can apply the
        scale-specific test to them (PyAutoFit #1405).

        A ``HierarchicalFactor`` parameterises a parent distribution
        with priors named after that distribution's arguments — e.g.
        ``af.HierarchicalFactor(af.GaussianPrior, mean=..., sigma=...)``.
        The scale argument is the one that collapses, so it is picked
        out by name (``_SCALE_ARGUMENT_NAMES``).

        Silently records nothing for a graph with no hierarchical
        factors, or one that does not expose them (a plain
        ``FactorGraph`` rather than a ``DeclarativeFactorGraph``) —
        diagnostics must never kill the fit.
        """
        try:
            distribution_models = factor_graph.hierarchical_factors
        except AttributeError:
            return

        for distribution_model in distribution_models:
            for name, prior in distribution_model.prior_tuples:
                if name in _SCALE_ARGUMENT_NAMES:
                    self.scale_variables.add(prior.name)

    def snapshot(
        self, factor, model_approx, status, seconds: Optional[float] = None
    ) -> None:
        """
        Record the state of the approximation after one factor update.

        Parameters
        ----------
        factor
            The factor that was just updated.
        model_approx
            The ``EPMeanField`` after the update.
        status
            The update's ``Status``.
        seconds
            The time the update took: the factor's fit and the change of the
            approximation, without the diagnostics or any output.
        """
        self._record_variables(factor, model_approx)

        try:
            log_evidence = float(model_approx.tracked_log_evidence)
        except Exception as e:  # diagnostics must never kill the fit
            logger.warning(f"EPDiagnostics: log_evidence failed: {e}")
            log_evidence = float("nan")

        # A non-finite evidence is returned as NaN by `EPMeanField.log_evidence`;
        # record which terms caused it, and from which step, for
        # `check_evidence_nonfinite` (PyAutoFit#1713).
        if not np.isfinite(log_evidence):
            try:
                terms = model_approx.changed_nonfinite_evidence_terms(
                    self._changed_evidence_terms
                )
            except Exception as e:
                logger.warning(f"EPDiagnostics: evidence term scan failed: {e}")
                terms = {}
                self._changed_evidence_terms = ChangedEvidenceTerms()
            for label, kind in terms.items():
                self.evidence_nonfinite.setdefault(label, (self._step, kind))

        if self._previous_approx is not None:
            try:
                kl = float(
                    np.sum(self._mean_field_kl(model_approx, self._previous_approx))
                )
            except Exception as e:
                logger.warning(f"EPDiagnostics: kl computation failed: {e}")
                kl = float("nan")
        else:
            kl = float("nan")

        # The variables whose projection this update *rejected* (reverted).
        # `updated` is the factor-level summary — True as soon as anything
        # moved — so a variable reverted on every projection is invisible in
        # it; this column is what lets a referee script tally that per
        # variable.
        if status.changed is not None:
            reverted_variables = ";".join(
                sorted(
                    variable.name
                    for variable, changed in status.changed.items()
                    if not changed
                )
            )
        else:
            reverted_variables = ""

        self.factor_rows.append(
            {
                "step": self._step,
                "factor": factor.name,
                "success": status.success,
                "updated": status.updated,
                "flag": status.flag.name,
                "log_evidence": log_evidence,
                "kl_divergence": kl,
                "reverted_variables": reverted_variables,
                "seconds": seconds,
            }
        )

        # A copy, which shares the messages: a callback may change the approximation
        # in place, and this has to stay the version of this step.
        self._previous_approx = copy(model_approx)
        self._step += 1

    def _record_variables(self, factor, model_approx) -> None:
        """
        Record every variable's mean and std after an update of ``factor``.
        """
        messages = model_approx._factor_mean_field
        previous = self._previous_approx
        variables = messages.layout.variables

        if (
            self._explicit_rows is None
            and len(self._variable_changes) == self._step
            and messages.layout.is_complete
            and (
                previous is None
                or messages.layout.has_variables_of(previous._factor_mean_field.layout)
            )
        ):
            marginals = messages.marginals
            if previous is None:
                self._variable_names = [variable.name for variable in variables]
                changed = range(len(variables))
            else:
                changed = marginals.diff(previous._factor_mean_field.marginals)
            self._variable_changes.append(
                [(i, *_scalar_mean_std(marginals[i])) for i in changed]
            )
            return

        rows = self._explicit_rows = self.variable_rows
        for variable, message in model_approx.mean_field.items():
            mean, std = _scalar_mean_std(message)
            rows.append(
                {
                    "step": self._step,
                    "factor": factor.name,
                    "variable": variable.name,
                    "mean": mean,
                    "std": std,
                }
            )

    def _iter_variable_rows(self) -> Iterator[dict]:
        """
        One row per variable per update, in order.
        """
        if self._explicit_rows is not None:
            yield from self._explicit_rows
            return
        state: List[Optional[Tuple[float, float]]] = [None] * len(self._variable_names)
        for step, changes in enumerate(self._variable_changes):
            for i, mean, std in changes:
                state[i] = mean, std
            factor_name = self.factor_rows[step]["factor"]
            for name, (mean, std) in zip(self._variable_names, state):
                yield {
                    "step": step,
                    "factor": factor_name,
                    "variable": name,
                    "mean": mean,
                    "std": std,
                }

    @property
    def variable_rows(self) -> List[dict]:
        """
        One row per variable per update: ``step, factor, variable, mean, std``.
        """
        if self._explicit_rows is not None:
            return self._explicit_rows
        return list(self._iter_variable_rows())

    @variable_rows.setter
    def variable_rows(self, rows: List[dict]):
        self._explicit_rows = rows

    @property
    def variable_updates(self) -> Dict[str, List[Tuple[int, float, float]]]:
        """
        ``variable_history`` without the steps at which a variable's message was not
        replaced, which repeat the row before. Falls back to ``variable_history`` for
        variables that share a name, whose rows alternate.
        """
        names = self._variable_names
        if self._explicit_rows is not None or len(set(names)) != len(names):
            return self.variable_history
        history: Dict[str, List[Tuple[int, float, float]]] = {
            name: [] for name in names
        }
        for step, changes in enumerate(self._variable_changes):
            for i, mean, std in changes:
                history[names[i]].append((step, mean, std))
        return history

    @property
    def variable_history(self) -> Dict[str, List[Tuple[int, float, float]]]:
        """
        The recorded history keyed by variable name: a list of
        (step, mean, std) tuples in update order.
        """
        history: Dict[str, List[Tuple[int, float, float]]] = {}
        for row in self._iter_variable_rows():
            history.setdefault(row["variable"], []).append(
                (row["step"], row["mean"], row["std"])
            )
        return history

    def write(self, output_path: Path) -> None:
        """
        Write ``ep_history.csv`` and ``mean_field_history.csv`` to the
        output folder (overwriting — the CSVs always reflect the full
        history so far, so they can be watched during a run).
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        for filename, rows in (
            ("ep_history.csv", iter(self.factor_rows)),
            ("mean_field_history.csv", self._iter_variable_rows()),
        ):
            first = next(rows, None)
            if first is None:
                continue
            with open(output_path / filename, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(first.keys()))
                writer.writeheader()
                writer.writerow(first)
                writer.writerows(rows)

    def plot(self, output_path: Path) -> None:
        """
        Write ``mean_field_evolution.png``: each variable's mean with a
        ± std band against factor-update number.
        """
        history = self.variable_history
        if not history:
            return

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        for name, rows in history.items():
            steps, means, stds = map(np.array, zip(*rows))
            (line,) = ax.plot(steps, means, label=name)
            ax.fill_between(
                steps, means - stds, means + stds, alpha=0.2, color=line.get_color()
            )
        ax.set_xlabel("factor update")
        ax.set_ylabel("posterior mean ± std")
        ax.set_title("Mean-field evolution")
        ax.legend(fontsize="small")
        fig.savefig(str(Path(output_path) / "mean_field_evolution.png"))
        plt.close(fig)


def check_evidence_nonfinite(diagnostics: EPDiagnostics) -> List[str]:
    """
    Report the non-finite terms of the EP log evidence seen during a run.

    ``EPMeanField.log_evidence`` returns NaN, and logs once, when a variable's
    log evidence or a factor's ``log_norm`` is NaN or ±inf (PyAutoFit#1713).
    This turns the terms ``EPDiagnostics.snapshot`` recorded into a single
    ``evidence_nonfinite: <names>`` line for ``ep_diagnostics.results``, so a
    batch run keeps a named trace of it. The posteriors are unaffected; the
    line says that the ``log_evidence`` column of ``ep_history.csv`` is NaN
    from the step named.

    Returns
    -------
    A list holding that one line, or an empty list when every evidence was
    finite.
    """
    terms = getattr(diagnostics, "evidence_nonfinite", {})
    if not terms:
        return []
    names = ", ".join(
        f"{label} ({kind}, first at step {step})"
        for label, (step, kind) in sorted(terms.items())
    )
    return [
        f"evidence_nonfinite: {names} — the EP log evidence is NaN from that "
        f"step on (ep_history.csv log_evidence column). "
        f"{_NONFINITE_EVIDENCE_CAUSES} The mean field and its posteriors are "
        f"unaffected, only the evidence readout is (PyAutoFit#1713, "
        f"PyAutoFit#1874)."
    ]


def mean_field_summary(mean_field) -> str:
    """
    A human-readable summary table of a mean field.

    One row per variable: name, posterior mean and std (arrays
    summarised as mean-of-means / max-std). Call this at the end of an
    EP example to display the approximate posterior:

        print(mean_field_summary(result.updated_ep_mean_field.mean_field))
    """
    rows = []
    for variable, message in mean_field.items():
        mean, std = _scalar_mean_std(message)
        rows.append((variable.name, mean, std))

    name_width = max([len(name) for name, _, _ in rows] + [len("variable")])
    lines = [
        f"{'variable':<{name_width}}  {'mean':>14}  {'std':>14}",
        "-" * (name_width + 32),
    ]
    for name, mean, std in rows:
        lines.append(f"{name:<{name_width}}  {mean:>14.6g}  {std:>14.6g}")
    return "\n".join(lines)


def _drop_consecutive_repeats(values: np.ndarray) -> np.ndarray:
    """
    Collapse runs of identical consecutive values to a single entry.

    ``EPDiagnostics.snapshot`` records *every* variable on *every*
    factor update, but a factor update only moves the marginals of the
    variables adjacent to that factor. A variable's history is
    therefore dominated by steps at which it did not move at all, and a
    strict ``diff < 0`` monotonicity test can essentially never be
    satisfied in a multi-factor graph. Dropping the repeats restores
    the test to what it was written to mean: consecutive *updates of
    this variable* that shrank it.

    The first and last values are always preserved, so magnitude
    comparisons against them are unaffected.
    """
    if len(values) < 2:
        return values
    return values[np.insert(np.diff(values) != 0, 0, True)]


def _flag_scale_collapse(
    means: np.ndarray,
    stds: np.ndarray,
    mean_fraction: float,
    relative_error: float,
) -> bool:
    """
    Whether a hierarchical parent scale has collapsed (PyAutoFit #1405).

    True when the scale's mean has fallen below ``mean_fraction`` of
    its initial value *and* its error is small relative to that mean —
    i.e. the fit is confidently reporting near-zero parent scatter.

    A non-positive initial mean gives no baseline to collapse from, so
    no judgement is made. A latest mean at or below zero is outside the
    scale's support and is always flagged.
    """
    initial, latest = means[0], means[-1]

    if not initial > 0:
        return False
    if latest <= 0:
        return True
    if latest >= mean_fraction * initial:
        return False

    return stds[-1] / latest < relative_error


def check_sigma_collapse(
    diagnostics: EPDiagnostics,
    std_floor: float = 1e-8,
    monotone_steps: int = 5,
    shrink_factor: float = 1e-3,
    scale_mean_fraction: float = 0.2,
    scale_relative_error: float = 0.5,
) -> List[str]:
    """
    Detect the two EP collapse pathologies.

    **Sigma collapse (PyAutoFit #1332, F10).** Repeated undamped EP
    updates can over-count shared-variable information: every std
    shrinks monotonically towards zero around the *starting* means,
    while the KL convergence criterion never triggers. This check flags
    a variable when either:

    - its latest std is below ``std_floor``, or
    - its std has shrunk monotonically over its last ``monotone_steps``
      *updates* (steps at which it did not move are not counted — see
      ``_drop_consecutive_repeats``) *and* by more than a factor
      ``1 / shrink_factor`` overall.

    **Hierarchical parent-scale collapse (PyAutoFit #1405).** Both
    tests above are *absolute* and variable-agnostic, because #1332 is
    a pathology in which every std goes to zero. The parent scale of a
    ``HierarchicalFactor`` collapses in a different shape: its *mean*
    goes to ~0 while its std stays moderate in absolute terms and is
    over-confident only *relative to that mean* — a confident claim of
    "no scatter". Measured on the #1405 toy, the collapsed runs sit at
    mean 0.80 (std 0.11) and mean 0.0030 against a parent scale
    hyper-prior of mean 10, where healthy runs recover 9.1-12.8; an
    absolute std test cannot separate those, and does not fire on
    either. So for variables registered by
    ``EPDiagnostics.register_hierarchical_scales`` a variable is
    additionally flagged when its mean has fallen below
    ``scale_mean_fraction`` of its initial value *and* its relative
    error ``std / |mean|`` is below ``scale_relative_error``.

    Returns
    -------
    A list of warning strings, one per flagged variable (empty when
    healthy). ``EPOptimiser`` logs these and appends them to the
    results text at the end of a run.
    """
    warnings_list = []
    scale_variables = getattr(diagnostics, "scale_variables", set())

    # Steps that repeat a variable's row change none of the tests below.
    for name, rows in diagnostics.variable_updates.items():
        stds = np.array([std for _, _, std in rows], dtype=float)
        means = np.array([mean for _, mean, _ in rows], dtype=float)
        if len(stds) == 0:
            continue

        if name in scale_variables and _flag_scale_collapse(
            means, stds, scale_mean_fraction, scale_relative_error
        ):
            relative_error = (
                stds[-1] / abs(means[-1]) if means[-1] != 0 else float("inf")
            )
            warnings_list.append(
                f"scale-collapse: hierarchical parent scale '{name}' has "
                f"collapsed to {means[-1]:.3g} "
                f"({means[-1] / means[0]:.1%} of its initial {means[0]:.3g}) "
                f"with a relative error of {relative_error:.2g} — the fit is "
                f"reporting near-zero parent scatter as a confident answer "
                f"(see PyAutoFit #1405). This is a known EP instability for "
                f"scale hyperparameters and the value should NOT be trusted; "
                f"cross-check the parent scatter against a joint sampler fit "
                f"of the same graph."
            )
            continue

        stds = _drop_consecutive_repeats(stds)

        if stds[-1] < std_floor:
            warnings_list.append(
                f"sigma-collapse: variable '{name}' has std {stds[-1]:.3g} "
                f"below the floor {std_floor:.1g} — the fit has likely "
                f"collapsed to a point (see PyAutoFit #1332 F10). Mitigations "
                f"are problem-dependent: optional damping is available via "
                f"updater=af.SimplerUpdater(delta=0.5), but has worsened "
                f"hierarchical scale collapse in repeated-run diagnostics; "
                f"validate it across repeated fits."
            )
            continue

        if len(stds) > monotone_steps:
            tail = stds[-(monotone_steps + 1):]
            if np.all(np.diff(tail) < 0) and stds[-1] < shrink_factor * stds[0]:
                warnings_list.append(
                    f"sigma-collapse: variable '{name}' std has shrunk "
                    f"monotonically over its last {monotone_steps} updates to "
                    f"{stds[-1]:.3g} ({stds[-1] / stds[0]:.1e} of its initial "
                    f"value) — possible information over-counting (PyAutoFit "
                    f"#1332 F10)."
                )

    return warnings_list
