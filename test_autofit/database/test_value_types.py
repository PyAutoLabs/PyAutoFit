"""
Numbers stored in the database come back with the type they were saved with: a model attribute such as a
mesh `shape=(16, 16)` must not reload as `(16.0, 16.0)` (PyAutoLabs/PyAutoGalaxy#835).
"""
import shutil
from pathlib import Path

from sqlalchemy import text

import autofit as af
from autofit import database as db
from autofit.database import Fit


class Mesh:
    def __init__(self, shape=(3, 3)):
        self.shape = shape
        self.flag = False


def _reloaded_fit(session, fit):
    fit_id = fit.id
    session.add(fit)
    session.commit()
    session.expunge_all()
    return session.query(Fit).filter(Fit.id == fit_id).one()


def test__model_and_instance__ints_bools_and_floats_keep_their_types(session):
    model = af.Collection(mesh=af.Model(Mesh, shape=(16, 16)), n=7, scale=1.0)

    instance = model.instance_from_prior_medians()
    # `af.Model` turns a bool constructor argument into a float `Constant`, so the bool is set on the instance.
    instance.mesh.flag = True

    fit = _reloaded_fit(session, Fit(id="fit", model=model, instance=instance))

    for reloaded in (fit.model, fit.instance):
        assert reloaded.mesh.shape == (16, 16)
        assert all(type(value) is int for value in reloaded.mesh.shape)
        assert type(reloaded.n) is int
        assert reloaded.scale == 1.0
        assert type(reloaded.scale) is float

    assert fit.instance.mesh.flag is True


def test__value_type_unset__loads_as_float(session):
    """Rows written before `value_type` existed have it NULL and load as floats, as they always did."""
    fit = _reloaded_fit(session, Fit(id="fit", instance=af.Collection(n=7)))

    session.execute(text("UPDATE value SET value_type = NULL"))
    session.commit()
    session.expunge_all()

    n = session.query(Fit).one().instance.n

    assert n == 7.0
    assert type(n) is float


def test__value__in_memory_round_trip():
    assert db.Object.from_object((1, 2.5, True))() == (1, 2.5, True)
    assert [type(value) for value in db.Object.from_object((1, 2.5, True))()] == [
        int,
        float,
        bool,
    ]


def test__old_database__migrates_and_keeps_new_value_types(tmp_path):
    """A database written before `value_type` existed gains the column on open, then saves typed values."""
    old_database = Path(__file__).parent / "migration" / "database.sqlite"
    database = tmp_path / "database.sqlite"
    shutil.copy(old_database, database)

    session = db.open_database(str(database))

    columns = [row[1] for row in session.execute(text("PRAGMA table_info(value)"))]
    assert "value_type" in columns

    # Saved as a bare object, not a `Fit`: another test adds a column to the `Fit` mapper for the session.
    value = db.Object.from_object(7)
    session.add(value)
    session.commit()
    value_id = value.id
    session.expunge_all()

    reloaded = session.query(db.Object).filter(db.Object.id == value_id).one()()

    assert reloaded == 7
    assert type(reloaded) is int

    session.close()
