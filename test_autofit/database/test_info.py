import pytest

from autofit import database as db
from autofit.database.aggregator.info import Info


@pytest.fixture(
    name="fit"
)
def make_fit():
    return db.Fit(
        id="id",
        info={
            "key": "value"
        }
    )


def test_create(
        fit
):
    assert fit.info["key"] == "value"


@pytest.fixture(
    autouse=True
)
def add_to_session(
        session,
        fit
):
    session.add(fit)
    session.commit()


def test_query(
        aggregator,
        fit
):
    assert aggregator.query(
        aggregator.info["key"] == "value"
    ) == [fit]


def test_no_info_file_for_an_in_memory_database(session, caplog, tmp_path, monkeypatch):
    """
    An in-memory database has no file for the ``.info`` summary to sit beside, which is
    not a failure to write it.
    """
    monkeypatch.chdir(tmp_path)

    info = Info(session)
    assert info.path is None

    info.write()

    assert "Failed to write database info" not in caplog.text
    assert not list(tmp_path.iterdir())


def test_info_file_is_written_beside_a_database_file(tmp_path):
    engine = db.sa.create_engine(f"sqlite:///{tmp_path / 'database.sqlite'}")
    db.Base.metadata.create_all(engine)
    with db.sa.orm.Session(engine) as session:
        session.add(db.Fit(id="on_disk"))
        session.commit()
        Info(session).write()
    engine.dispose()

    assert "on_disk" in (tmp_path / "database.info").read_text()
