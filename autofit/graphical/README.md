# `autofit.graphical` — the mathematics, exactly as implemented

This package fits **factor graphs** — joint models over many datasets
and/or shared parameters — using **expectation propagation (EP)**. This
document states the statistical machinery in formal equations, with each
equation anchored to the class or method that implements it, so that the
code can be verified against the math line-by-line (by a human or an AI
agent). It documents what the code *does*; design intent beyond that is
marked explicitly.

Notation: `a, b` index factors; `i, j` index variables; `η` are natural
parameters; `T(x)` sufficient statistics; `A(η)` the log-partition
function; `h(x)` the base measure.

---

## 1. The model

A factor graph over variables `x = (x₁, …, x_n)`:

    p(x) ∝ ∏ₐ fₐ(xₐ)                                                (1)

where `xₐ` is the subset of variables factor `a` touches. Factors are
`Factor` objects (`factor_graphs/factor.py`) wrapping arbitrary
callables; a `FactorGraph` (`factor_graphs/graph.py`) is their product.
Priors participate as factors of their own (`declarative/factor/prior.py`,
`MeanField.from_priors`): a prior is one more term in Eq. (1).

In the declarative interface (`declarative/`), each dataset contributes
an `AnalysisFactor` whose value is `Analysis.log_likelihood_function`,
and `FactorGraphModel` assembles Eq. (1) from those plus the prior
factors.

## 2. The approximating family

The approximation is fully factorised over both factors and variables
("mean field"):

    q(x) = ∏ₐ qₐ(x),      qₐ(x) = ∏ᵢ qₐᵢ(xᵢ)                        (2)

- `qₐᵢ` — one **message** per (factor, variable): an exponential-family
  distribution (`autofit/messages/`),

      qₐᵢ(x) = h(x) exp( ηₐᵢ · T(x) − A(ηₐᵢ) )                       (3)

- `MeanField` (`mean_field.py`) is one factor's `{Variable → message}`
  dictionary, i.e. one `qₐ`.
- `EPMeanField` (`expectation_propagation/ep_mean_field.py`) is the full
  `{Factor → MeanField}` map, i.e. `q(x)`. Every update makes a new one; it
  shares the messages of all other factors, and the index from each variable
  to the factors with a message on it, with the one before
  (`FactorMessages`, `expectation_propagation/factor_messages.py`). Factors
  are looked up by equality, never by identity: the declarative `graph`
  rebuilds its `PriorFactor`s. No version is modified by an update, as
  `EPHistory` holds them all.

Because messages are exponential-family, products and quotients are
sums and differences of natural parameters
(`MessageInterface.sum_natural_parameters`, message `__mul__` /
`__truediv__`; powers scale them, `AbstractMessage.__pow__`):

    ∏ₖ qₖ(x) ∝ h(x) exp( (Σₖ ηₖ) · T(x) )                            (4)

The global approximation to the posterior of `xᵢ` is the product of
every factor's message on it: `q(xᵢ) ∝ ∏ₐ qₐᵢ(xᵢ)`
(`EPMeanField.mean_field`).

Non-Gaussian priors (Uniform, LogUniform, LogGaussian) are represented
as a base `NormalMessage` composed with deterministic transforms
(`TransformedMessage`, `messages/composed_transform.py`); the message
algebra operates on the base-space natural parameters and the transform
stack maps to physical space. See the module docstring of
`composed_transform.py` for the composition-order convention.

## 3. One EP update

For each factor `a` in turn (`EPOptimiser.run`,
`expectation_propagation/optimiser.py`):

### 3.1 Cavity — `EPMeanField.factor_approximation`

Everything except factor `a`:

    q^{\a}(x) = ∏_{b ≠ a} q_b(x)          η_cav,i = Σ_{b≠a} η_{bi}   (5)

The code multiplies, for each variable of `a`, the messages of the other
factors that have one on it, in factor order. For a variable with more than
100 messages (`MAX_DIRECT_MESSAGES`, `factor_messages.py`) their natural
parameters are summed in a tree with 8 branches at each node (`SumTree`).
An update changes the sums on one path through it, and the cavity is the sum
of the branches beside that path, so both cost `O(log n)` for `n` factors.
Nothing is subtracted, so the digits of the cavity are not lost next to a
precise message, and no error builds up from update to update. The order of
the additions is another, so the last digits differ from those of the product
in factor order. The code packages
`(factor, cavity_dist, factor_dist, model_dist)` into a
`FactorApproximation` (`mean_field.py`), where
`model_dist = factor_dist × cavity_dist` is the current full
approximation restricted to factor `a`'s variables.

### 3.2 Tilted distribution — the factor optimiser

The exact factor times the cavity:

    p̂ₐ(x) = fₐ(x) q^{\a}(x) / Ẑₐ ,   Ẑₐ = ∫ fₐ(x) q^{\a}(x) dx       (6)

`FactorApproximation.__call__` evaluates `log fₐ + log q^{\a}`. The
tilted distribution is then *fitted* by the factor's optimiser:

- **Sampling path** (`AbstractSearch.optimise`,
  `non_linear/search/abstract_search.py`): the cavity messages are
  installed as the model's priors (`prior.with_message`), a non-linear
  search (Dynesty, Nautilus, Emcee, …) samples Eq. (6), and the result
  is projected per §3.3.
- **Laplace path** (`LaplaceOptimiser`, `graphical/laplace/`):
  quasi-Newton ascent on `log p̂ₐ` (`newton.py`: BFGS/SR1 with Wolfe
  line search, `line_search.py`), then a Gaussian at the optimum whose
  covariance is the inverse of the **actual Hessian of `log p̂ₐ` at the
  mode**, assembled by central finite differences of the tilted gradient
  (`newton.finite_difference_hessian`; `hessian="fd"`, the default; step
  `fd_step` = 1e-2 × the mean-field std, floored at `fd_min_step`) and
  Cholesky-factorised as one full matrix so that the per-variable
  marginal blocks of its inverse are exact
  (`OptimisationState.inv_hessian_blocks` → `MeanField.from_opt_state`
  → `from_mode_covariance`, `from_mode` on each message). If the Hessian
  is not finite or not negative-definite at the mode — a boundary mode
  such as a scatter driven to zero — the update is *skipped* with
  `StatusFlag.BAD_PROJECTION` rather than written. Factors with more
  than `hessian_max_size` (default 64) flattened free parameters fall
  back, with a log line, to `hessian="quasi"`, which keeps the
  pre-2026-09 path (the quasi-Newton diagonal secant, refined at
  `n_refine` random draws from the mean field; not deterministic).
- **Moments path** (`LaplaceOptimiser(projection="moments")`,
  `graphical/laplace/moments.py`): the tilted moments of Eq. (8) by
  nested quadrature instead of the mode. **Outer** variables — a
  hierarchical factor's scale (`_HierarchicalFactor.scale_variables`,
  the `sigma`-named argument of its parent distribution) and any
  variable whose message has a bounded support (a
  `TruncatedGaussianPrior`), unless its limits are distant — are
  integrated by a tensor
  Gauss–Legendre rule of `n_quadrature` (64) nodes per variable in the
  message's base coordinate `u` (σ itself for Normal/TruncatedNormal
  messages, log σ for a `LogGaussianPrior`), on the support clipped to
  the cavity `mean ± quadrature_half_width (8) · std`; further passes
  (at most 4) re-window onto the tilted `mean ± 8 · max(std, node
  spacing)` while a pass finds the tilted std under a quarter of the
  scale its window was built from, or mass at a non-support window
  edge. **Inner** variables — the rest — are integrated at each
  outer node `s_j` by a conditional Laplace approximation (mode
  `m_j` by quasi-Newton warm-started from the previous node, polished
  by Newton steps on central differences of the tilted log-density
  *values*, covariance `Σ_j = (−H_j)⁻¹`, both in the base coordinate),
  which is exact when the conditional is Gaussian — the
  hierarchical-Gaussian case. The limits of a bounded variable that is
  not a scale are distant when at most 1e-6 (`EDGE_MASS`) of its cavity,
  as an untruncated Gaussian, lies beyond them (~4.75 std from a single
  limit). It is then an inner variable, provided its tilted density
  keeps to that mass too; if it does not, it is made an outer one, and
  every bounded variable is if the projection fails for another reason.
  A factor with no scale and only distant limits keeps its bounded
  variables outer. Each node carries

      log w_j = log w_GL,j + log p̂ₐ(m_j, s_j)
                + (d/2) log 2π − ½ log det(−H_j)                     (6a)

  and `logsumexp(log w)` is the tilted normalisation `Ẑₐ` (§5). Eq. (6a)
  has no Jacobian: the cavity message of a transformed variable is already
  a density in `u` (its `logpdf` omits `|du/dx|`, PyAutoFit#1498), and both
  integrals run over `u`. Moments
  go through each message's own `project` (Eq. 9, via
  `MeanField.from_weighted_nodes`). The path is deterministic (no
  random draws) and costs ~0.6–2 s / ~1200–2000 factor calls per
  hierarchical-factor update in numpy. A factor with no outer variable,
  more than `moment_max_outer` (2) of them, a non-scalar one, more than
  `moment_max_size` (4) flattened free parameters, or deterministic
  variables takes the Laplace path unchanged; the default is
  `projection="mode"`. An empty cavity window, zero tilted mass, a
  non-finite moment, residual edge mass or a non-concave inner Hessian at
  a node carrying more than 1e-10 of the mass is a `BAD_PROJECTION`, an
  inner search that does not converge at such a node a `FAILURE`; both
  return the mean field unchanged.
- **Gauss–Hermite refinement** (`LaplaceOptimiser(n_gauss_hermite=15)`,
  `graphical/laplace/gauss_hermite.py`, PyAutoFit#1823): the tilted moments
  of Eq. (8) for a general factor with few parameters, started at the
  Laplace path's result. A tensor rule of `n_gauss_hermite` nodes per
  parameter is placed on a Gaussian `N(m, C)` in the base coordinates `u`,

      Ẑₐ ≈ Σ_k w_k p̂(u_k) / N(u_k | m, C),   u_k = m + L z_k,  L Lᵀ = C   (6b)

  where `p̂ = fₐ q^{\a}` is unnormalised. The tilted mean and covariance under
  the rule give the next `N(m, C)`, until they agree (at most 12 passes). As
  for Eq. (6a) there is no Jacobian. The projection goes through
  `MeanField.from_weighted_nodes` and carries `log_norm = log Ẑₐ`. The rule is
  then checked against one with a node fewer per parameter on a Gaussian 1.4
  times as wide, and against a fine grid along each principal axis through the
  mean, which finds a narrow peak between the nodes. If they differ by more than 0.05 std in the mean, 10 % in the
  covariance or 0.05 in `log Ẑₐ` (heavy tails, edges, several modes), if more
  than 1e-6 of the mass lies beyond a truncation limit, or if the factor
  cannot be evaluated at a node, the Laplace projection is kept and the status
  messages say why. A second mode goes unnoticed if it is much narrower than a
  tenth of the cavity or, with more than one parameter, away from the axes.
  Not applied to a factor with more than `gauss_hermite_max_size` (3)
  flattened free parameters or with deterministic variables, nor when the
  Laplace path itself fails: a tilted density without an interior mode needs
  `projection="moments"`. It costs about 3 to 5 times `n^d` factor calls per
  update, and `21 n d` more for the grids. On a tilted density of a Poisson count of zero (log rate `N(0, 2²)`)
  15 nodes bring the error in the mean from 0.32 std to below 0.001.
- **Gamma and Beta variables** (`graphical/laplace/unconstrained.py`): a
  variable with a `GammaMessage` or `BetaMessage` is fitted in `u = log x` or
  `u = logit x`, as the density `p̂(x(u)) |dx/du|`. In x the density can have its
  mode on a limit, and elsewhere its mode and curvature are not its mean and
  variance. The projection is the message with the mean and variance of x under
  p̂ (`from_mode`, which takes these two), summed over a lattice in u
  (`laplace/lattice.py`). Its axes are those of the Laplace fit, it grows from
  the mode to where p̂ is `e⁻¹⁶` of its peak, and its step is halved until the
  moments agree with those of twice the step (0.01 std, 2 %). It also looks at
  32 points per parameter over the cavity, so it finds other peaks, except some
  that are narrower than about 0.1 of the cavity's std (0.05 for one
  parameter). It is used without `n_gauss_hermite` being set, and turned off
  by `n_gauss_hermite=0`, for

  - any number of parameters that are independent under p̂, such as the elements
    of an array: a lattice for each, with about 70 to 250 factor calls per
    parameter, more for shapes well below 0.5. Peaks that only appear if four or
    more parameters move together can be missed;
  - up to 3 others: one lattice over them all, or, if that takes too many
    points, one over a Gamma or Beta variable with another over the rest at each
    of its values. This resolves a scale whose fit has mass towards zero, where
    the widths of the others go to zero with it, also if they have several
    peaks. It takes about 500 to 10000 calls for two parameters and 4000 to
    20000 for three. A sum that does not converge can take some 25000, and
    20000 more for each Gamma or Beta variable, before the update falls back.

  For any other factor, or if the sum does not converge, the projection is the
  message whose own density of u has the mode and curvature of p̂: `α = 1/s²`,
  `β = α e^{−m}` for a mode `m` and inverse curvature `s²` in `log x`. That is
  exact if p̂ is itself a Gamma (Beta) density, and otherwise can be off by a
  sizeable part of a std: a warning is logged once per factor. On 45
  one-parameter test densities with shapes from 0.5 to 20 the lattice is within
  1e-5 std of the mean and 1e-5 of the variance; the mode and curvature in u
  are off by up to 0.56 std and 84 %, 0.08 std and 2 % in the median. If the
  search in u fails, it is repeated once from the best point of a scan along each
  parameter. Matching the mean and variance is not quite Eq. (8), which for
  these families matches `E[log x]` (and `E[log(1 − x)]`) with `E[x]`; the two
  agree when p̂ is in the family. The quotient of two Gamma or Beta messages
  need not be a message: a factor that widens or splits its cavity has no valid
  message of its own (§4), so its update is reverted and it is reported as stale.
- **Exact path** (`ExactFactorFit`,
  `expectation_propagation/factor_optimiser.py`): if the factor is
  itself a message of the same family as the cavity
  (`Factor.has_exact_projection`), the tilted distribution is conjugate
  and the update is the closed-form natural-parameter sum — no sampler.
  A factor of any other form can supply its own closed form, see *The
  contract of an exact factor* below. `EPOptimiser.from_meanfield`
  auto-selects this path for every factor that claims it, and so does
  `FactorGraphModel.optimise` (§7). `EPOptimiser(...)` selects it only for a
  `PriorFactor` and takes `factor_optimisers={factor: ExactFactorFit()}` for
  any other.
  A `PriorFactor` takes this path under every `EPOptimiser` unless an
  optimiser is given for it explicitly: its site message is the prior's own,
  and its `Ẑₐ` is the integral of prior times cavity. A numerical fit is not
  equivalent for a transformed prior (Uniform, LogUniform, LogGaussian): in
  physical space the prior's density multiplies a cavity density that already
  carries the transform's Jacobian, and the prior's message is lost
  (PyAutoFit#1861).

**The contract of an exact factor.** `Factor(f, *variables)` reads three
optional methods from the callable `f` (`AbstractFactor._set_factor`). Each is
given one message per argument of `f`, in order, then one per deterministic
variable (`factor_out`):

- `has_exact_projection(*messages) -> bool`: whether the closed form holds for
  messages of these families. `EPOptimiser.from_meanfield` asks it once, with
  the factor's starting messages.
- `calc_exact_projection(*cavity) -> tuple`: the **model** distribution, one
  message per argument: the tilted distribution of Eq. (6) projected by its
  moments, Eq. (8). The factor sets the evidence: the sum of `log_norm` over
  the returned messages (and over the elements of each) must be `log Ẑₐ`, so a
  joint factor of several variables puts it on one of them.
  `AbstractFactor.calc_exact_projection` moves the sum onto
  `MeanField.log_norm`, where §5 reads it. A factor that leaves every
  `log_norm` at 0 is fitted correctly but the evidence of the graph lacks its
  term.
- `calc_exact_update(*cavity) -> tuple`: the **factor's own** normalised
  messages, which `ExactFactorFit` multiplies into the cavity. It needs no
  `log_norm`: the evidence is the integral of the messages times the cavity. It
  is for a factor that is a message; it is preferred when both are defined.

A variable that no other factor constrains reaches both `calc_` methods as a
message of zero precision (`zeros_like`), and counts as a flat density of 1 in
`Ẑₐ`. `PriorFactor` and `ProbitModel`
(`test_autofit/graphical/regression/test_exact.py`) are examples.

**Factors with exact projections** (`graphical/factors/`, exported from
`autofit.graphical`):

- `LinearGaussianFactor(x, y, sigma, A, b)`: `y ~ N(A x + b, sigma²)`, with
  `y` data or a variable and `x` one variable or several. Exact when every
  cavity message is a `NormalMessage`. With `v = 0` for data, and `m`, `V` the
  cavity's means and (diagonal) variances,

      P    = V_x⁻¹ + Aᵀ diag(σ² + v_y)⁻¹ A
      E[x] = m_x + P⁻¹ Aᵀ diag(σ² + v_y)⁻¹ (m_y − A m_x − b)
      E[y] = g (A E[x] + b) + (1 − g) m_y,       g = v_y / (σ² + v_y)
      Var[y] = g σ² + g² diag(A P⁻¹ Aᵀ)
      log Ẑₐ = log N( m_y ; A m_x + b, diag(σ² + v_y) + A V_x Aᵀ )

  A `y` that no other factor constrains (`v_y = ∞`) is a prediction: `x` keeps
  its cavity and `log Ẑₐ = 0`. An `x` that neither this factor nor a prior
  determines is an error. `P⁻¹` is full, and `Var[y]` is taken over all of it; it is cut to its
  diagonal only in the messages returned for `x`. Two factors that share two
  or more elements of `x` therefore lose their correlation: the means EP
  converges to are still exact, the variances are not. `log Ẑₐ` includes the
  constant `−Σ log(σ √2π)` unless `normalised=False`. `sigma` cannot be a
  variable: a scatter to be fitted is a `HierarchicalFactor`. With any other
  cavity the factor has an analytic gradient and is fitted numerically.
- `TruncatedNormalFactor(x, mean, sigma, lower_limit, upper_limit)`: limits on
  a variable whose messages are Normal. Exact for a `NormalMessage` cavity:
  the tilted distribution is a truncated normal, and its mean, variance and
  mass (`truncated_normal_moments`) give the projected message and `log Ẑₐ`.
- `PoissonCountFactor(rate, counts, exposure)`: `k ~ Poisson(λ E)`. Exact for a
  `GammaMessage` cavity `(α, β)`, whose posterior is `(α + Σk, β + ΣE)`, with

      log Ẑₐ = Σ (k log E − log k!) + A(α + Σk, β + ΣE) − A(α, β),
      A(α, β) = log Γ(α) − α log β

- `BinomialFactor(probability, successes, trials)`: `k ~ Binomial(n, p)`, a
  Bernoulli factor for `n = 1`. Exact for a `BetaMessage` cavity `(α, β)`,
  whose posterior is `(α + Σk, β + Σ(n − k))`, with

      log Ẑₐ = Σ log C(n, k) + log B(α + Σk, β + Σ(n − k)) − log B(α, β)

  A `GammaMessage` or `BetaMessage` variable has no prior class in the
  declarative layer, so both are for graphs built from `Factor`s.
  Any other factor on such a variable is fitted by `LaplaceOptimiser`, in log
  or logit space.

**No process pool inside a factor search.** The sampling path refuses a
factor optimiser built with `number_of_cores > 1` (`AbstractSearch.optimise`
raises `SearchException`; human ruling 2026-09-09). A forked likelihood worker
that dies is silently replaced by `multiprocessing.Pool`, but the task it was
running is never re-issued, so the `Pool.map` driving the fit blocks forever
and the EP run hangs to the wall clock rather than failing (RAL job 342351_0,
27 hours). Factor searches are therefore built with `number_of_cores=1`, and
parallelism comes from a vectorised JAX likelihood — `Analysis(use_jax=True)`,
which puts Nautilus on `fit_x1_cpu` with `vectorized=True` and no pool at all.

**One compile per factor, not per sweep.** The JAX likelihood of an
`AnalysisFactor` is compiled in the factor's first search and reused by its
later ones (`autofit/non_linear/compile_cache.py`). The cavity distribution is
not part of a log likelihood, which is the objective of the nested samplers. A
log posterior (Emcee, Zeus) is made of the reused log likelihood and a small
function of the priors, which have the cavity of the step: only that is compiled
at every step, in some 0.05 s. The last digit of some log posteriors differs
from that of one compiled function, in which the compiler can round the end of
the likelihood and the priors together. Set
`PYAUTO_JAX_EP_REUSE_LOG_POSTERIOR=0` to compile the log posterior as one
function at every step. The function of the latent variables
is traced at every step, and compiled only if its trace has changed, for
instance as it reads the distribution of a prior, or if it uses a JAX callback.
(EP takes no minimizers, as
they give no widths.) Still compiled at every step are the loops that NUTS, SMC
and NSS compile around the likelihood, and factors that are handed the EP state
(`EPAnalysisFactor`). The likelihood is compiled again when the factor's
analysis, or the constants, classes or assertions of its model, have changed,
and at every step if the analysis holds something whose state cannot be read (a
lock, an object of a compiled extension). A changed module global or class
attribute is not seen: set `PYAUTO_JAX_EP_COMPILE_CACHE=0` to compile at every
step. The compiled code of every factor stays in memory with the factor.

### 3.3 Projection (moment matching) — `AbstractMessage.project`

Find the family member closest to the tilted distribution in inclusive
KL:

    q* = argmin_q KL( p̂ₐ ‖ q )                                        (7)

For an exponential family this is **moment matching**:

    E_{q*}[ T(x) ] = E_{p̂ₐ}[ T(x) ]                                   (8)

Implemented as importance-weighted sample moments over the search's
weighted samples `{x_s, log w_s}`:

    E[T] ≈ Σ_s w̃_s T(x_s) / Σ_s w̃_s ,   w̃_s = exp(log w_s − max log w)  (9)

(`AbstractMessage.project`; the max-log-weight shift is the standard
numerical stabilisation, and the mean weight supplies the projection's
`log_norm`). `from_sufficient_statistics` then inverts Eq. (8) to
natural parameters per family. On the Laplace path the "projection" is
the Gaussian mode/covariance construction instead, except for Gamma and
Beta variables, whose mean and variance are matched (§3.2).

On the moments path (§3.2) the same Eq. (9) runs over quadrature nodes
rather than samples: `log w_s` are the node weights of Eq. (6a), the
outer variables sit at their Gauss–Legendre nodes `s_j`, and each inner
conditional `N(m_j, Σ_j)` is expanded into the 3^d points
`m_j + L_j z`, `z ∈ {−√3, 0, √3}^d`, `L_j L_jᵀ = Σ_j`, with the order-3
Gauss–Hermite weights `{1/6, 2/3, 1/6}` — all in the base coordinate, and
exact there for the first two moments, so the matched variance is the
law of total variance `E[Σ_j] + Var[m_j]`. The weights are shifted so every projected message
has `log_norm` 0 and the projection carries `log_norm = log Ẑₐ`
(`MeanField.from_weighted_nodes`). A `TruncatedNormalMessage` takes the
matched `(E, Var)` as its *parent* mean and variance
(`invert_sufficient_statistics`), so its own truncated moments differ
from the matched ones when the mass is near a limit; exact inversion of
truncated moments is out of scope. The moments of the truncated message
itself are `TruncatedNormalMessage.truncated_moments()`.

### 3.4 Factor update with damping — `MeanField.update_factor_mean_field`

Divide out the cavity and damp with `δ ∈ (0, 1]`:

    qₐ^new = (q*)^δ (qₐ^old)^{1−δ} / (q^{\a})^δ                       (10)

equivalently, an exponential moving average on natural parameters:

    ηₐ ← (1 − δ) ηₐ + δ ( η_{q*} − η_cav )                            (11)

`δ` is supplied by an `ApproxUpdater` (`optimiser.py`): `SimplerUpdater`
(one fixed value), `FactorUpdater` (per factor), `ScheduledUpdater` (per
sweep), or `DynamicUpdater`
(per variable, `δᵢ ∝ min_count / count(i)` — variables shared by more
factors update more slowly). `δ` may therefore be a scalar or a
per-variable `MeanField` of scalars.

The declarative API accepts this policy explicitly:

    factor_graph.optimise(
        optimiser,
        updater=af.SimplerUpdater(delta=0.5),
    )

`ScheduledUpdater` sets `δ` by the sweep, from a sequence or a function of the
sweep's index: `af.ScheduledUpdater([0.3, 0.6, 1.0])`. The optimiser calls
`ApproxUpdater.start_sweep(sweep)` at the start of every sweep, from 0 in each
run, which an updater of your own may override; one that only defines `delta`
needs no change. In a `StochasticEPOptimiser` a sweep is one batch.
A `δ` of 0 holds a factor's message. A run does not take such an update for
convergence.

`updater=None` is the default and preserves the existing undamped
`SimplerUpdater(delta=1.0)` behaviour. Damping is problem-dependent rather
than a universal convergence fix; in particular, it has worsened hierarchical
scale collapse in repeated-run diagnostics, so a damped configuration should
be validated across repeated fits.

**Invalid-projection fallback**: if the division produces an invalid
message (e.g. negative variance — possible because Eq. (10)'s
subtraction of natural parameters is not closed in the family),
`update_factor_mean_field` reverts the invalid parameters to the
previous message per-parameter (`update_invalid`) and flags
`StatusFlag.BAD_PROJECTION`.

The updater's `invalid_projection` replaces the invalid parameters instead
(PyAutoFit#1823), e.g. `af.SimplerUpdater(invalid_projection="flat")`:

- `"revert"` (default): the previous message, as above.
- `"flat"`: a message that carries no information, `(q^{\a})^ε` with
  `ε = 1e-12` (`FLAT_PRECISION`). The factor then says nothing about the
  variable, and its posterior is the cavity. `ε` is not zero because a Normal
  message of zero precision has an infinite log-partition, which would make
  the evidence NaN; with this one `log sₐ` and `Zᵢ` stay finite and their
  large terms cancel. The flat message is not damped by `δ`. A family that
  cannot represent it reverts, and the status says so.
- `"damp"`: Eq. (10) with `δ` halved for those parameters until they are
  valid, at most 10 times (`MAX_DELTA_HALVINGS`), after which they revert.

Every mode flags the update `BAD_PROJECTION` with `success=False`, so a
replaced projection cannot end the run as converged, and the status messages
name each variable and what became of it. A replaced parameter counts as
changed: it is not in `reverted_variables` or a **STALE FACTORS** line, as its
message is not the one it started with. A factor that is flat in every sweep
is therefore seen only in its `BAD_PROJECTION` flags. A mode other than the
default is part of the output folder's identifier.

**Failed factor update**: a factor's own optimiser may *raise* rather
than return — most commonly `InitializerException`, when EP has driven
the factor to a state where every drawn start point has the same figure
of merit, or where the cavity contradicts the assertions of its model. `factor_step` catches this, degrades to the factor's previous
message, and flags `StatusFlag.EXCEPTION`, so one bad factor costs one
sweep's update rather than the whole graph fit. This is distinct from a
*returned* `StatusFlag.FAILURE` (e.g. the Laplace optimiser's "line
search failed"), which EP absorbs routinely. A factor that raises on
every sweep is not going to start working, so after
`max_consecutive_failures` (default 3) consecutive raises on one factor
`run` stops sweeping early; only raises are counted, and the count
resets on any sweep that does not raise. Every raise is recorded in
`ep_history.csv` as an `EXCEPTION` row and logged as a warning.

**Skipped factor update**: an update whose optimiser returned
`success=False` (a failed line search), or whose Hessian at the mode is
not finite or not negative-definite (a boundary mode such as a scatter
driven to zero), is not written back: `optimise_approx` hands back the
mean field it was given, unchanged, and `update_factor_mean_field` then
returns the factor's previous message (`last_dist`) with `updated=False`
and the flag it arrived with — `FAILURE` from the line search, or
`BAD_PROJECTION` with a message naming the factor and the reason from
the Hessian check — plus a "factor update skipped" message. When the
projection succeeds but dividing out the cavity is invalid for *some*
variables (their marginal precision is below the cavity's), only those
variables revert to the previous message (`update_invalid`) and the
status names each of them with both precisions; the others update, so
the step is flagged `BAD_PROJECTION` but still counts as an update. When
*every* variable reverts, nothing moved: that is a skipped update rather
than an update, so a factor whose projection is rejected on every sweep
is named stale instead of passing silently. A skipped update does not
count towards `max_consecutive_failures` (only raises do), but a factor
that is skipped on every sweep never updates, and the **STALE FACTORS**
warning covers that case too.

**A gradient lost to 32-bit precision**: a `Factor` differentiates itself by
forward differences with a step of `eps = 1e-8`, which a 32-bit likelihood
cannot resolve: every difference is exactly zero, and the start point passes
for the mode. When the factor's own gradient is exactly zero where the
optimiser stopped, `LaplaceOptimiser` therefore evaluates the factor at
larger steps (`laplace/gradient_check.py`; the dtype alone does not tell,
as a likelihood may return a Python float). If they show a slope that moves
the mode by more than 0.1 of its width, the update is skipped as a `FAILURE`
and one warning for the factor names the remedy: compute in 64-bit, or raise
the factor's `eps` together with the optimiser's tolerances. A larger `eps`
alone is not enough, because the forward difference is then biased and the
line search fails near the mode. The slope has to show on both sides of the
point, so a mode at a kink or at the edge of a flat region stays `NO_CHANGE`,
as a smooth one does. A gradient that really is zero costs up to about 20 more
factor calls per parameter in each update.
Not checked: a factor with its own gradient or with deterministic variables,
a gradient lost in only some of the parameters, and the moments path
(PyAutoFit#1823).

The result is still returned in that state — a partly-failed graph may
still hold converged messages worth having — but never quietly. If
enough factors raise, *nothing* in the mean field changes, so the KL
step of Eq. (12) is zero and `EPHistory` declares convergence — in
practice within two sweeps, before any per-factor count reaches its
threshold — and the mean field holds the starting priors for those
factors. `run` therefore checks, once the sweeps are over, whether any
factor raised or was skipped on every sweep and never once updated, and
emits a **STALE FACTORS**
warning naming them: logged, and written into `ep_diagnostics.results`
beside the sigma-collapse warnings. Read that file before trusting a
mean field from a run that logged failures. A factor that failed
intermittently but landed at least one update is not stale and is not
reported.

Staleness is also reported **per variable**: a variable that reverts on
every projection while its factor's other variables move leaves the
factor "updated" and unreported at factor level, yet its own posterior is
still the message it started with — the hierarchical-scatter case of
§3.5 — so `run` names each such (factor, variable) pair in the same
**STALE FACTORS** block. `ep_history.csv` carries the raw signal as a
`reverted_variables` column, one semicolon-separated list of the
variables each update did not move. Its `seconds` column is the time each
update took, without the diagnostics and output.

### 3.5 Caveat — a hierarchical *scatter* cannot be projected by its mode

For a hierarchical factor `N(xᵢ | μ, σ)` the tilted density in `σ` is
proportional to `1/σ` at `xᵢ = μ`: it is unbounded as `σ → 0`, so its
*mode* sits at or near the boundary even when its *mean* does not, and
its posterior is strongly skewed. A mode-based (Laplace) projection of
`σ` therefore has no valid Gaussian to write: before 2026-09 the
secant "covariance" let it write one anyway, collapsing the scatter to
~0 with a tiny error (#1405); with the Hessian at the mode the update is
skipped or reverted instead, so the scatter stays near its prior with
an honest width (closed-form benchmark, seed 0: EP 9.4 ± 3.6 against
the exact 6.6 ± 2.9, inside the exact 5–95 % interval, where it used to
read 2e-4 ± 0). The parent **mean** and the per-dataset variables are
recovered. This is a property of projecting by the mode, not of the
implementation: a hand-rolled EP with the same Gaussian family
reproduces the stale-factor state under a Laplace projection (every
site update rejected, the scatter returned at its prior) and recovers the
closed form under moment matching
(`autofit_workspace_test/scripts/graphical/analytic_ep_minimal.py`,
autofit_workspace_test#91).

What to do with it:

- Trust EP for the parent **mean** and the per-dataset variables; read the
  hierarchical **scatter** from a joint sampler over
  `factor_graph.global_prior_model` (the `graphical/` pattern) before
  quoting it, or project the hierarchical factor by its moments:
  `factor_graph.optimise(af.LaplaceOptimiser(projection="moments"))`
  (§3.2), which integrates σ over its support instead of seeking a mode
  and so updates the scatter where the Laplace path skips it
  (PyAutoFit#1654).
- Prefer a log-scale parameterisation of the scatter
  (`LogGaussianPrior`), whose tilted density is bounded, over a
  `GaussianPrior`/`TruncatedGaussianPrior` truncated at zero: it
  updates (benchmark: 23 of 25 updates succeed) though it still carries
  a bias (log σ 1.53 ± 0.39 vs 1.83 ± 0.36 exact).
- Read `ep_history.csv`: a hierarchical factor with zero `SUCCESS`
  updates has returned its prior, whatever the numbers look like; the
  STALE FACTORS warning names it.
- The achievable ceiling is not zero even for the right projection:
  moment matching of a Gaussian site onto the skewed `σ` posterior
  carries a bias of order `|Δmean|/std ≲ 0.08`, `|std/std_ref − 1| ≲ 0.15`
  on the closed-form benchmark (seeds 0–4). Judge any EP scatter against
  that, not against a sampler's digits.

The closed-form benchmark and its parity tables are the regression
check for this section:
`autofit_workspace_test/scripts/graphical/analytic_*.py`.

## 4. Convergence — `EPHistory` (`expectation_propagation/history.py`)

After each factor update the history records the new `EPMeanField`. The
marginals, the evidence and the KL divergences of the history and of
`EPDiagnostics` are brought up to date from the variables the update touched
(`FactorMessages`, `MeanFieldKL`). They are equal to the last bit to those of
the whole graph, or to rounding if a variable has more than 100 messages (§3.1).
So the cost of an update does not grow with the graph: 1 to 2 ms without the fit
of the factor, with 800 factors on one variable as with 12,800, also with
`DynamicUpdater` and with factors that have no evidence. There are two
exceptions. `StochasticEPOptimiser` builds the graph of each subset anew. And
the messages on a variable are multiplied one by one, whatever their number, if
they are of different kinds or shapes or have different limits.

Termination when either:

    KL( q_t ‖ q_{t−1} ) = Σᵢ KL( q_t(xᵢ) ‖ q_{t−1}(xᵢ) ) < kl_tol     (12)

(`FactorHistory.kl_divergence`, summed per-variable via `MeanField.kl`;
default `kl_tol = 1e-1`), or the log-evidence change drops below
`evidence_tol`, or a user callback fires.

Eq. (12) is a sum over the graph, is read off the update of one factor, and
shrinks with the damping: with a small `δ` it is met far from the fixed point.
`EPHistory(kl_tol=None, residual_tol=1e-4)` instead ends a run after a whole
sweep whose largest *undamped* residual,

    max_{a,i} KL( q*ₐ(xᵢ) ‖ q(xᵢ) ) ,                                (12a)

is below `residual_tol`, where `q*ₐ` is the fit of factor `a`'s tilted
distribution and `q` the global mean field it was fitted against; the two are
equal at a fixed point of EP. It never ends a run in the first sweep, nor
after a sweep in which an update failed or was rejected.
`EPHistory.sweep_residuals` lists the residual of each sweep, which factor and
variable it is from, and the updates that were not made. A stochastic factor
search has a residual of the order of its noise, which the tolerance has to
allow for. The residual is the size of one step, not the distance to the fixed
point: on a loopy graph with strong links, where each sweep moves the messages
little, `1e-4` can stop a run many posterior widths away. Check that a much
smaller tolerance gives the same result.

**KL direction contract**: `m.kl(other)` means `KL(m ‖ other)`, for every
message family. `TruncatedNormalMessage.kl` is the KL of the truncated
densities, not of the Gaussians they are cut from. (Findings F2 and F6 of
issue #1332, both fixed.) It holds far outside the limits too, with an absolute
error of about 1e-6 for a `mean` 1e5 `sigma` away that grows as the distance
squared.

## 5. Evidence — `EPMeanField.log_evidence`

The EP approximation to the model evidence factorises as:

    Zᵢ = ∫ ∏ₐ qₐᵢ(xᵢ) dxᵢ                       (per variable)        (13)
    sₐ = Ẑₐ / ∏_{i ∈ a} ∫ qₐᵢ(xᵢ) q^{\a}(xᵢ) dxᵢ  (per factor)          (14)
    Z  = ∏ᵢ Zᵢ ∏ₐ sₐ                                                  (15)

`Zᵢ` is computed in closed form from log-partitions
(`MessageInterface.log_normalisation`):

    log ∫ ∏ₖ qₖ = Σₖ (log hₖ − A(ηₖ)) − ( log h − A(Σₖ ηₖ) )          (16)

The per-factor `Ẑₐ` (Eq. 6) is carried on `MeanField.log_norm` by the
projection: a search-driven factor update records the sampler's
log-evidence of the tilted fit there (`AbstractSearch.optimise` →
`MeanField.from_priors(..., log_norm=...)`), and an exact update the
integral of the factor's message times the cavity. A Laplace update records
`log p̂ₐ(m) + (d/2) log 2π + ½ log det Σ`, with the whole covariance Σ of the
`d` free parameters at the mode `m` (`MeanField.from_opt_state`), although the
projection keeps only its widths. The diagonal estimate of `hessian="quasi"`,
so of a factor above `hessian_max_size`, has no correlations: the evidence is
then a rough one. Limits of two or more correlated variables which cut the
density off are taken as independent.

`sₐ` is the scale of the factor's message: `sₐ qₐ` has the integral `Ẑₐ`
against the cavity, so it stands in for `fₐ` in the model's evidence.
`MeanField.update_factor_mean_field` evaluates Eq. 14 at each update, for the
message it keeps after damping or a revert, and stores `log sₐ` as the
`log_norm` of the factor's mean field. Two points matter (PyAutoFit#1864):

- The cavity is the **normalised** product of the other messages, the
  distribution every optimiser fits against. Dividing `Ẑₐ` by `∏ Zᵢ` instead
  is right only where exactly two messages meet at a variable.
- `sₐ` belongs to the cavity of its own update. `Ẑₐ` cannot be combined with
  messages that have changed since.

All three legs of the 2026-07 audit's finding F7 (#1332) are now fixed:
(a) `MeanField.__truediv__`/`__pow__` propagate `log_norm` (#1351),
(b) the search-driven projection records `Ẑₐ` (this section),
(c) the truncated-normal log-partition is complete (#1345). Evidence-
correct model comparison additionally requires **nested-sampling factor
searches**. An MCMC search estimates no evidence, so its factor's
`log_norm` is NaN and so is the total (#1874): `log_evidence` is NaN as soon as
any factor search gives no evidence. One warning says so, and
`ep_diagnostics.results` names every such factor.

## 6. Deterministic variables

Three composition mechanisms exist; they are **not** interchangeable.
**Decision (EP review Phase 5, #1336, 2026-07-10): keep all three —
no unification, no deprecation.** The trade-off users should choose by:
compound priors / shared variables are statistically *tighter* (the
relation holds exactly inside each factor), while `factor_out` trades
that exactness for modularity (the deterministic variable receives its
own messages and `q(z)` factorises from its parents). The declarative
surface for deterministic quantities is the explicit compound pattern
(e.g. `model.sigma * 2.355`), pinned by the seam tests (§7); the
`model.<property>` sugar from #1153 was deliberately retired.

1. **Graph-level deterministic variables**: `Factor(..., factor_out=v)`
   declares outputs computed by the factor
   (`FactorValue.deterministic_values`); the Laplace path maintains a
   separate curvature estimate for them
   (`quasi_deterministic_update`, `laplace/newton.py`), and their
   approximate distributions live in the cavity
   (`FactorApproximation.deterministic_dist`).
2. **Compound prior arithmetic** (`mapper/prior/arithmetic/`):
   deterministic relations expressed on priors at model-composition
   time (e.g. `prior_a * matrix + prior_b`).
3. **Free shared variables**: share a prior across factors and encode
   the relation inside the likelihood.

## 7. The lowering contract (declarative → graph)

`autofit.graphical` is two layers: the **inner layer** above (factor
graphs, messages, EP updates — this document's §1–§6) and the
**declarative layer** (`declarative/`: `FactorGraphModel`,
`AnalysisFactor`, `HierarchicalFactor`) that scientists actually use.
This section is the seam contract: what every declarative concept
*lowers to* on the graph, and which inner-layer capabilities survive
the translation. When either layer changes, this table is the thing to
re-verify (see the seam tests in
`test_autofit/graphical/test_declarative_deterministic.py`).

| Declarative concept | Lowers to | Notes / invariants |
|---|---|---|
| `FactorGraphModel(*factors)` | `FactorGraph` = the product Eq. (1) | one graph; `mean_field_approximation()` builds the `EPMeanField` |
| `AnalysisFactor(prior_model, analysis, optimiser)` | one `Factor` whose value is `analysis.log_likelihood_function` on the instance built from its variables | carries its own tilted-fit optimiser (§3.2) |
| each free `Prior` | one graph `Variable` **and** one `PriorFactor` | priors are ordinary factors (§1); a `PriorFactor` is updated in closed form (§3.2) unless `factor_optimisers` names an optimiser for it |
| the *same prior object* assigned to several models | one shared `Variable` connecting those factors | this is how information flows between datasets |
| `optimise(..., updater=...)` | `EPOptimiser(updater=...)` | the supplied update policy survives lowering unchanged; omitting it preserves the undamped `delta=1.0` default |
| compound prior (`prior_a * x + prior_b`, `mapper/prior/arithmetic/`) | **no graph variable** — the arithmetic is evaluated at instance-creation inside every factor that references it; only its component priors are variables | the relation is enforced *exactly* inside each tilted fit (no extra approximation — cf. §6); consequently the compound quantity has no message, no marginal, no evidence contribution of its own. (A `model.<property>` sugar for building these was deliberately reverted in `be6411755`.) |
| `HierarchicalFactor` | one `Factor` per drawn variable (plus the distribution's parameter variables) | deliberate dimensionality choice |
| a `Factor` with an exact projection (§3.2) whose variables are all priors, such as a `LinearGaussianFactor`, given to `FactorGraphModel` like any other factor | one `ExactModelFactor` around the same function, updated by `ExactFactorFit` | the closed form needs the priors' messages in its own family, which for a `LinearGaussianFactor` or `TruncatedNormalFactor` means `GaussianPrior`s; for any other prior the factor is fitted with the optimiser given to `optimise`, with a warning. Priors are scalars, so a vector is a list of priors: `LinearGaussianFactor([w0, w1], y=theta, sigma=s, A=[x0, x1])`. A fit of the whole graph with one search includes the factor's log density, on numpy only. The identifier of the EP output folder includes its class, its settings and its data. If one of them is not a number, an array, a text or a message (a function, say), it includes values of the log density and the closed form at the priors instead. As for the data of any analysis, they are not part of that of a fit of the whole graph with one search: use another name or `unique_tag` when you change them |
| — (no declarative expression) | `Factor(..., factor_out=v)` graph-level deterministic variables (§6.1) | **not reachable** from the declarative layer, by design as of the 2026-07 review (Phase 5, #1336): it trades the exact in-factor relation for a factorised q(v) with messages |

Contract for contributors: a new statistical capability lands in the
inner layer **together with** its row in this table — either a
declarative expression, or an explicit "not exposed" entry with the
reason. Capabilities that exist below but are silently absent above are
the seam's known failure mode.

## 8. Reading

- T. Minka (2001), *Expectation Propagation for Approximate Bayesian
  Inference* — the algorithm of §3.
- A. Vehtari et al. (2020), *Expectation propagation as a way of life*
  (JMLR 21(17)) — the data-partitioned framing this package follows
  (one factor per dataset, Eq. (1)).
- M. Seeger (2005), *Expectation propagation for exponential families*
  — the natural-parameter algebra of §2–§3.
