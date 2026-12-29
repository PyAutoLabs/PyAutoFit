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


@pytest.mark.parametrize("name", ["samples", "latent_samples"])
def test__row_with_more_than_one(session, name):
    """Earlier versions did not detach the samples which were replaced."""
    fit = af.db.Fit(id="fit")
    session.add(fit)
    setattr(fit, name, _samples(1.0))
    for log_likelihood in (2.0, 3.0):
        other = af.db.Fit(id=str(log_likelihood))
        setattr(other, name, _samples(log_likelihood))
        session.add(other)
    session.flush()
    session.execute(af.db.sa.text(f"UPDATE object SET {name}_for_id = 'fit'"))
    session.commit()

    setattr(session.get(af.db.Fit, "fit"), name, _samples(4.0))
    session.commit()

    (sample,) = getattr(session.get(af.db.Fit, "fit"), name).sample_list
    assert sample.log_likelihood == 4.0


@pytest.mark.parametrize("name", ["samples", "latent_samples"])
def test__replaced_before_the_row_is_written(session, name):
    fit = af.db.Fit(id="fit")
    session.add(fit)
    setattr(fit, name, _samples(1.0))
    setattr(fit, name, _samples(2.0))
    session.commit()

    (sample,) = getattr(session.get(af.db.Fit, "fit"), name).sample_list
    assert sample.log_likelihood == 2.0


@pytest.mark.parametrize("name", ["samples", "latent_samples"])
def test__samples_are_kept_if_there_are_no_new_ones(session, name):
    """The scraper catches this error if an output has no samples file any more."""
    fit = af.db.Fit(id="fit")
    session.add(fit)
    setattr(fit, name, _samples(1.0))
    session.commit()

    with pytest.raises(AttributeError):
        setattr(fit, name, None)
    session.commit()

    (sample,) = getattr(session.get(af.db.Fit, "fit"), name).sample_list
    assert sample.log_likelihood == 1.0
