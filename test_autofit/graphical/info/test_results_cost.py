import autofit as af
from autofit import graphical as g


class Analysis(af.Analysis):
    def log_likelihood_function(self, instance):
        return -1.0


class CountingApprox:
    """
    An `EPMeanField` stand-in that counts evaluations of its `mean_field` property,
    each of which multiplies every message in the graph.
    """

    def __init__(self, model_approx):
        self._mean_field = model_approx.mean_field
        self.n_evaluations = 0

    @property
    def mean_field(self):
        self.n_evaluations += 1
        return self._mean_field


def test_results_text_evaluates_the_mean_field_once():
    centre = af.GaussianPrior(mean=0.0, sigma=1.0)
    graph_model = g.FactorGraphModel(
        *(
            g.AnalysisFactor(
                af.Model(
                    af.ex.Gaussian,
                    centre=centre,
                    normalization=af.GaussianPrior(mean=1.0, sigma=1.0),
                    sigma=af.GaussianPrior(mean=1.0, sigma=0.1),
                ),
                analysis=Analysis(),
            )
            for _ in range(3)
        )
    )
    model_approx = CountingApprox(graph_model.mean_field_approximation())

    text = graph_model.graph.make_results_text(model_approx)

    assert "centre" in text
    assert model_approx.n_evaluations == 1


def test_related_factors():
    shared, first, second = (
        af.GaussianPrior(mean=0.0, sigma=1.0) for _ in range(3)
    )

    def make(prior, name):
        return g.AnalysisFactor(
            af.Collection(shared, prior), analysis=Analysis(), name=name
        )

    b, a = make(first, "b"), make(second, "a")
    graph = g.FactorGraphModel(b, a, include_prior_factors=False).graph

    assert graph.related_factors(shared) == [a, b]
    assert graph.related_factors(shared, excluded_factor=a) == [b]
    assert graph.related_factors(first) == [b]
    assert graph.related_factors(af.GaussianPrior(mean=0.0, sigma=1.0)) == []
