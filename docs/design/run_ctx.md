# Design note: the `run(ctx)` search hook and `FitContext`

Status: **frozen** (search-extensibility phase A1, decision D7). Phase A2 ships the
bridge and migrates `Drawer` and `Nautilus` onto it; phase A5 migrates the remaining
searches one PR each. This note fixes the signature and the members of `FitContext`
so that samplers written during the epic can target it before it exists. A change to
anything below is a design change: it needs a new revision of this note, not an
in-passing edit in an implementation PR.

## Why

Today every search implements `_fit(model, analysis) -> (search_internal, fitness)`
and re-implements, inside it, the same chores: building a `Fitness` (11 sites, 4
builders), choosing a pool (4 idioms), drawing start points (8 initializer calls),
resuming (7 idioms), chunking the run between updates, and calling
`perform_update(during_analysis=True)`. A new search therefore costs 400-700 lines,
most of them copied. `run(ctx)` moves the chores into one per-fit context object that
`NonLinearSearch.fit` builds, so a search implements only its backend loop.

## The contract a new search implements

```python
class MySearch(NonLinearSearch):
    # 1. static capabilities (autofit.non_linear.search.capabilities), declared as
    #    class attributes and mirrored in autofit/non_linear/search/registry.py
    jax_use = JaxUse.OPTIONAL
    gradient = Gradient.NONE
    posterior_kind = PosteriorKind.WEIGHTED
    ...

    # 2. the backend loop
    def run(self, ctx: FitContext) -> Any:
        """Run the backend and return its internal state (`search_internal`)."""

    # 3. the samples adapter
    def raw_samples_from(self, model, internal) -> RawSamples:
        """Map the internal state onto parameters, log likelihoods and weights."""

    # 4. optional: extra samples_info entries
    def info_from(self, internal) -> dict:
        ...
```

The frozen signature is:

```python
def run(self, ctx: "FitContext") -> Any
```

- `run` receives exactly one argument and returns the backend's internal state, the
  object `paths.save_search_internal` archives and `samples_via_internal_from` reads.
- `run` never builds a `Fitness`, a pool or an initializer itself, never reads
  `PYAUTO_TEST_MODE`, never calls `perform_update` directly and never writes
  `.completed`: it asks `ctx`.
- `run` may raise; `fit` cleans the context up (pools closed, quick-update threads
  shut down) on every exit path.
- `RawSamples(parameters, log_likelihood | log_posterior, weights, info)` and
  `samples_from_raw` are phase A3's samples adapter; `raw_samples_from` is named here
  so a search written now has the right shape.

## `FitContext` members

`FitContext` is a plain object created by `NonLinearSearch.fit` once per call, after the
test-mode bypass and the fail-fast gates have run.

| Member | Type / shape | What it gives `run` | Replaces |
|---|---|---|---|
| `ctx.model` | `AbstractPriorModel` | The (frozen) model being fitted. | the `model` argument of `_fit` |
| `ctx.paths` | `AbstractPaths` | Output paths; capability flags (`has_timer`, `supports_checkpointing`) rather than `isinstance(NullPaths)` checks. | `self.paths` reads inside `_fit` |
| `ctx.objective(kind)` | `kind in {"scalar", "batched", "value_and_grad", "batched_value_and_grad"}` -> callable | The objective factory handle (phase A2's `Fitness.objective`). `kind` is execution only; what the objective returns, its coordinates and its invalid value are the search's declared `objective_target` and `invalid_value`. On numpy the grad kinds raise; on JAX the callables are lazily jitted. | 11 `Fitness(...)` sites, 4 builders |
| `ctx.fitness` | `Fitness` | The underlying `Fitness`, for searches that need its history or quick-update hooks. | direct `Fitness` construction |
| `ctx.test_mode_level` | `int` | The resolved test-mode level (always `< 2` inside `run`: levels 2 and 3 bypass the backend). Level 1 budgets are already applied from `test_mode_budget`. | `is_test_mode()` / `test_mode_level()` calls |
| `ctx.pool` | `PoolFactory` | `ctx.pool(n_cores)` returns a pool or `None`, applying the one fork rule (JAX analyses and EP factor searches never fork) and recording the effective worker count in `search.summary`. | 4 pool idioms |
| `ctx.start_points(n)` | `(n, n_dim)` arrays of parameters and figures of merit | Initial points from the search's initializer, seeded from `ctx.rng`, including the start-point plot. | 8 initializer calls + manual `plot_start_point` |
| `ctx.rng` | `numpy.random.SeedSequence` fan-out | Stream 0 feeds the initializer, streams 1+ the backend (`ctx.rng.spawn(k)`). One search-level `seed` (phase A4, D4). | per-search seed handling |
| `ctx.resume` | `Optional[resume_state]` | The interrupted run's resume state when one exists, else `None` (phase A3's `resume_state`, separate from the final archive). | 7 resume idioms |
| `ctx.checkpointer` | `Checkpointer` slot | The archive strategy chosen by the search's class attribute (`DillCheckpointer`, `PickleCheckpointer`, `NativeFileCheckpointer`), with `save/load/exists/finalize`. A1 freezes the slot; A3 fills it. | `conf.instance[...]` mutations, ad-hoc pickling |
| `ctx.schedule` | `chunks()` / `next_budget(done)` | How many iterations to run before the next update. | `_steps_until_full_update`, Dynesty/Nautilus `iterations_from` |
| `ctx.update(internal)` | callback | Converts the internal state once, writes samples and visuals, saves the checkpoint (`perform_update(during_analysis=True)` + checkpoint save). Hands the updater a snapshot, never the live object. | `perform_update` calls inside `_fit` |

## Lifecycle rules (D6)

- One `FitContext` per `fit()` call. It is **never** stored on `self`, never pickled or
  dill-dumped with the search, and never copied by `copy_with_paths` (a shallow copy,
  used by grid-search children): each child fit builds its own.
- It is created after the test-mode bypass return and after the fail-fast gates
  (`jax_use='required'` with a numpy analysis, whole-graph backend agreement), so
  `run` only ever sees a runnable configuration.
- It is cleaned up on every exit, including exceptions: pools closed, quick-update
  threads shut down, compiled objectives released.
- Updates receive snapshots, so a background visualizer never races the backend.

## What is not in the context

- **The analysis.** `run` sees the likelihood only through `ctx.objective(kind)` /
  `ctx.fitness`; it never calls `analysis.log_likelihood_function` directly.
  Visualization and result construction stay in `NonLinearSearch`.
- **Configuration.** No `conf.instance` access through the context; search settings
  are constructor arguments, and the test-mode reduction is already applied.
- **Static capabilities.** They are class attributes on the search (`type(self)`), not
  context members, so docs and the registry read them without a fit.
- **Identifier inputs.** Nothing in the context enters the search identifier; the
  identifier is computed from `__identifier_fields__` before the context exists.
- **Grid-search / EP orchestration.** Outer loops (grid search, sensitivity mapping,
  expectation propagation) build one context per inner fit; the context does not know
  it is inside one.

## Migration

- **A2** ships `FitContext`, `PoolFactory`, `start_points`, the objective factory and a
  bridge in `NonLinearSearch.fit`: a search that defines `run` is driven through the
  context, a search that only defines `_fit` keeps working unchanged. `Drawer` and
  `Nautilus` migrate as the proofs.
- **A5** migrates the rest, one PR each: Emcee, Zeus, BFGS; Dynesty, NSS, NUTS, SMC;
  MultiStart last (its `_fit` is split internally first).
- External subclasses that override `_fit` (the developer-tier `nss`, `ultranest` and
  `pyswarms` searches) keep working for at least one release after A5.

## Revision 1 (phase A2, 2026-10-08): what the bridge shipped

The signature `run(self, ctx) -> Any` and the member list above are unchanged. A2
pins the following details the table left open; each is flagged for review in the A2 PR.

- **`ctx.schedule`** takes the backend's total budget, which is a search setting the
  context cannot know: `next_budget(done, total)` and `chunks(total)`.
- **`ctx.start_points(n)`** returns `(parameters, figures_of_merit)` as `(n, n_dim)` and
  `(n,)` arrays. A search with no starting point to plot (`Drawer`) sets the class
  attribute `_plots_start_point = False`.
- **`ctx.update(internal)`** is synchronous: the backend is paused while it runs, so the
  internal state is read as it stands (no copy). The snapshot hand-off arrives with A3's
  samples adapter, which converts the samples once.
- **`ctx.checkpointer`** is the search's archive strategy, the class attribute
  `NonLinearSearch.checkpointer` (A3, `autofit/non_linear/checkpoint.py`,
  `docs/design/checkpointing.md`). **`ctx.resume`** is the search's
  `NonLinearSearch.resume_state` when the interrupted run's file exists and can be read
  (a damaged one is moved aside), else `None`: the
  `Checkpointer` handle, not the loaded state, because a backend may reopen its own native
  file (`Nautilus` resumes through `Sampler(filepath=...)`). **`ctx.rng`** is a
  `SeedSequence` of the search's `seed` attribute, if any, until A4's search-level seed.
- **`ctx.close(failed)`** is the cleanup the lifecycle rules require. On every exit it
  shuts down the pools the context built (closed and joined on success, terminated and
  joined on failure); on failure it also shuts the quick-update threads down and
  releases the compiled objectives.
- **`ctx.update(internal)`** saves the checkpoint before the update: the search's
  `resume_state` gets `save(internal)` (a no-op for a native file the backend writes
  itself), never `finalize`, which is the completion step.
- **The bridge is `NonLinearSearch._fit`**: when a search defines `run`, the base `_fit`
  builds the `Fitness` and the context (after the gates `start_resume_fit` runs) and calls
  `run(ctx)`, so every caller of `_fit` (and the conformance suite's call counter) sees a
  migrated search exactly as before.
- **Search-side hooks** (not context members): `fitness_overrides(analysis)` lets a search
  add `Fitness` arguments (`Nautilus`: `batched`, `batch_size`), and `samples_cls` names the
  `Samples` class `raw_samples_from`'s result is converted into. `RawSamples` and
  `samples_from_raw` are A3's `autofit/non_linear/samples/adapter.py` (re-exported from
  `autofit/non_linear/search/fit_context.py`), and `samples_via_internal_from` is
  implemented once on `NonLinearSearch` over `raw_samples_from` for every search.

## Revision 2 (phase A3b, 2026-10-08): NSS on the bridge

The signature and the member list are unchanged.

- **`NSS` moved onto `run(ctx)`** ahead of A5, because A3b needed it on `Fitness`: it samples
  through `ctx.fitness.objective("scalar", compile=False)` (blackjax traces it inside its own
  jitted step), resumes from `ctx.resume` (its `NativeFileCheckpointer("nss_checkpoint.pkl")`)
  and switches the `Fitness` quick-update cadence off through `fitness_overrides`, since it
  fires its own between outer iterations. `make_fitness` is now the only `Fitness`
  construction site in `autofit/non_linear/search`, and NSS's resume likelihood sanity check
  runs when the bridge builds that `Fitness`, before sampling.
- **The bridge repeats the REQUIRED gate** (`capabilities.check_jax_required`) before it
  builds the `Fitness`, so a caller that reaches `_fit` without `fit` gets the shared message
  for every `run(ctx)` search, not a tracer error from the backend.
- **The JAX preflight** (`autofit/non_linear/search/preflight.py`) runs in `start_resume_fit`
  after the test-mode bypass and the REQUIRED gate, before the context exists: the x64 check
  and one `jax.eval_shape` trace of the declared objective kind (and its gradient kind for
  `gradient == "uses"`). `run` therefore only ever sees a likelihood that traces.

## Revision 3 (phase A4, 2026-10-14): the search-level seed

The signature and the member list are unchanged.

- **`ctx.rng`** is the `SeedSequence` of the one search-level `seed` that every search now
  accepts (`autofit/non_linear/search/seed.py`, decision D4). Stream 0 is spawned when the
  context is built and feeds the initializer (`ctx.start_points`, which no longer uses the
  global `random` module), so `ctx.rng.spawn(k)` hands the backend streams `1..k`. Grid-search
  children get an independent child sequence through a spawn key that is neither serialized
  nor hashed. Backends that take a raw integer seed (Nautilus, NSS, BlackJAXNUTS, SMC) and
  MultiStart's own `(seed, stream)` draws receive a child-specific seed derived from that
  spawn key (`seed.child_seed`); a standalone search passes its raw seed through unchanged.
- **BlackJAXNUTS / SMC read `seed=42` as the default.** main ran them with an unhashed
  default `seed=42` and wrote `seed: 42` into every default `search.json` and pickle. So
  that every such output keeps its identifier, a 42 (from the constructor, `from_dict` or an
  unpickled main search) becomes the unhashed default `None`; the backend still runs with 42.
  An explicit `seed=42` on these two searches therefore shares the default's identity and
  output folder; any other explicit seed is hashed.
- **The aggregator keeps persisted identities.** `SearchOutput.id` (also the database
  scrape's key) is the md5 of the output's `.identifier` description when the output has
  one, and is recomputed from the loaded search and model only when it does not.
- **`ctx.test_mode_level`**: the level-1 reduction is applied by a post-init hook from the
  search's `test_mode_budget` (phase A4a), so `run` sees the reduced budget on `self`.

## Revision 4 (phase A5, 2026-10-14): every search on `run(ctx)`

The signature `run(self, ctx) -> Any` and the member list are unchanged.

- **Every PyAutoFit search is on the bridge.** A5 moved Emcee, Zeus, BFGS/LBFGS,
  DynestyStatic, DynestyDynamic, BlackJAXNUTS, SMC and the four MultiStart searches onto
  `run(ctx)`, joining Drawer, Nautilus (A2) and NSS (A3b);
  `def _fit(` under `autofit/non_linear/search` is only the base class's bridge. Seeded
  `samples.csv` of every migrated search is byte-identical to the pre-A5 `_fit`.
- **The legacy pool shims are gone.** `make_pool`, `make_sneaky_pool` and their
  one-core decorator were removed from `execution.py`; `PoolFactory` is the only pool
  source (`ctx.pool(n, **pool_kwargs)`, `ctx.pool.sneaky(fitness)`, and
  `self._pools(analysis)` for an external search that still overrides `_fit`, which keeps
  working for at least one more release). Dynesty's `ForkPool` takes its worker pool from
  `ctx.pool`, so the JAX fork rule and the context's pool shutdown cover it too.
  `SneakyPool` stays, built only by `PoolFactory.sneaky`.
- **`ctx.start_points(n)` honours one more search-side hook**, `_start_points_in_test_mode`
  (default `True`; `Zeus` sets `False`): whether the initializer may return its test-mode
  samples under `PYAUTO_TEST_MODE=1` (Zeus always drew real start points). Like
  `_plots_start_point` it is a class attribute, not a context member.
- **Searches whose start points are not `(parameters, figures_of_merit)`** keep the
  search's own `start_points` helper (the one initializer call site): Dynesty needs the
  unit-cube live points without a start-point plot, and MultiStart draws its broad
  population through `_broad_starts` on its `(seed, stream)` sequences (A4).
- **Archive writes.** A search whose resume state is its archive (`MultiStart`'s dill)
  saves through `ctx.update` at an intermediate boundary and through `ctx.checkpointer`
  at the last one; Zeus and BFGS, which declare no resume state, still archive their
  dill after every chunk with `ctx.paths.save_search_internal`, and NUTS/SMC their pickle
  with `output_search_internal`, exactly as before.
- **MultiStart's `run`** is split into `_step_functions`, `_restored_state`,
  `_fresh_state` and `_step_loop`; its quick-update cadence is a `fitness_overrides`
  entry, so the bridge builds the same `Fitness`.
- **`FitLifecycle` is not introduced (D22).** The migrations left no lifecycle code
  duplicated across searches that the mixins cannot host: every chore the design note
  lists (Fitness, pools, start points, seed streams, schedule, update, cleanup) is in the
  bridge and `FitContext`, and what stays in each `run` is the backend's own loop.
- **The template.** `autofit/non_linear/search/_template/search.py` is a complete,
  runnable search whose module docstring states this contract and the six PyAutoFit
  touch points of a new search; `test_template_search.py` runs both conformance layers on
  a copy of it (`template_toy_search.py`).
- **Unknown constructor keywords** that no `__init__` in the search's MRO names are
  logged as a warning (never raised); `use_jax_vmap=None`, which
  `SettingsSearch.search_dict` hands every search, is not reported.
