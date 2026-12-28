import pytest

import autofit as af


def _samples(log_likelihood):
    sample = af.Sample(
        log_likelihood=log_likelihood,
        log_prior=0.0,
        weight=1.0,
        kwargs={("centre",): 1.0, ("normalization",): 1.0, ("sigma",): 1.0},
    )
    return af.Samples(model=af.Model(af.ex.Gaussian), sample_list=[sample])


@pytest.mark.parametrize("name", ["samples", "latent_samples"])
def test__replaced_samples_are_not_loaded(session, name):
    """Both stayed attached to the row, and the first ones were loaded."""
    session.add(af.db.Fit(id="fit"))
    session.commit()

    for log_likelihood in (1.0, 2.0, 3.0):
        # The samples which are replaced are not loaded before.
        session.expunge_all()
        setattr(session.query(af.db.Fit).one(), name, _samples(log_likelihood))
        session.commit()
        session.expunge_all()

        (sample,) = getattr(session.query(af.db.Fit).one(), name).sample_list
        assert sample.log_likelihood == log_likelihood
