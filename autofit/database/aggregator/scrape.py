import json
import logging
import os
from hashlib import md5
from pathlib import Path, PurePath
from typing import List, NamedTuple, Optional, Union

from .. import model as m
from ..sqlalchemy_ import sa
from autofit.aggregator.search_output import GridSearch, SearchOutput

logger = logging.getLogger(__name__)


class Scraper:
    def __init__(
        self,
        directory: Union[Path, str],
        session: sa.orm.Session,
        reference: Optional[dict] = None,
        completed_only: bool = True,
    ):
        """
        Facilitates scraping of data output into a directory
        into the database.

        Parameters
        ----------
        directory
            A directory in which data has been stored
        session
            A database session
        reference
            A dictionary mapping search names to model paths
        completed_only
            If True, only completed fits will be scraped
        """
        self.directory = directory
        self.session = session
        self.reference = reference

        from autofit.aggregator.aggregator import Aggregator as ClassicAggregator

        self.aggregator = ClassicAggregator.from_directory(
            self.directory,
            reference=self.reference,
            completed_only=completed_only,
        )
        # The identifiers of the rows which got values of another output (``_fits``).
        self._changed = set()

    def scrape(self):
        """
        Recursively scrape fits from the directory and
        add them to the session

        Raises
        ------
        AggregatorException
            If an output would be added to the row of another fit. Nothing is added.
        """
        self._check_identities()
        for fit in self._fits():
            self.session.add(fit)
        for grid_search in self._grid_searches():
            self.session.add(grid_search)

    def _check_identities(self):
        """
        Raise an ``AggregatorException`` if an output would be added to the row of another
        fit, which is in the database or in the same directory.

        All outputs are checked before the first is added, so that the database is not left
        with some of them.
        """
        child_ids = {
            f"{_row_id_of(item)}_{i}"
            for item in self.aggregator
            for i, _ in enumerate(item.children)
        }

        rows = {}
        sub_fits = {}
        for item in self.aggregator:
            self._check_children(item)
            if _is_sub_fit(item):
                row_id = _row_id_of(item)
                self._check_sub_fit(item, sub_fits.get(row_id))
                sub_fits.setdefault(row_id, item)
                continue

            row = rows.get(item.id) or self._row_of(item)

            if item.id in child_ids:
                # Only a custom identifier can be that of a child analysis.
                _check_custom_identity(_Row(), item)
            if row is not None:
                if item.custom_identifier is not None:
                    _check_custom_identity(row, item)
                else:
                    _check_name(row, item)

            # What is known is kept if the search of an output cannot be loaded.
            if item.name is not None and (row is None or row.path_prefix is None):
                row = _Row(
                    name=item.name,
                    unique_tag=item.unique_tag,
                    path_prefix=_path_prefix_of(item),
                    directory=item.directory,
                )
            rows[item.id] = row or _Row(directory=item.directory)

    def _check_children(self, item: SearchOutput):
        """
        Raise an ``AggregatorException`` if a child analysis would be added to the row of
        another fit, whose custom identifier is e.g. ``run_0``.
        """
        from autofit import exc

        for i, _ in enumerate(item.children):
            child_id = f"{_row_id_of(item)}_{i}"
            row = self._fit_with_id(child_id)
            if row is not None and row.parent_id != _row_id_of(item):
                raise exc.AggregatorException(
                    f"The child analysis {i} of the output at {item.directory} has the "
                    f"custom identifier {child_id!r} of another fit in the database. "
                    f"Nothing was added. Give the fit a different identifier, or add it to "
                    f"another database."
                )

    def _check_sub_fit(self, item: SearchOutput, other: Optional[SearchOutput]):
        """
        Raise an ``AggregatorException`` if the row of a fit of sensitivity mapping or
        expectation propagation is of another fit.

        Two runs with the same identifier (e.g. of other data, in folders with another path
        prefix) have the same rows. The outputs do not record the path prefix, so the runs
        are told apart by the maximum log likelihood of the fit. That in the database can be
        another if the fit was not finished when it was added.

        Parameters
        ----------
        item
            The output of the fit.
        other
            An output with the same row which is added now, if there is one.
        """
        from autofit import exc

        columns = (m.Fit.is_complete, m.Fit.max_log_likelihood)
        query = self.session.query(*columns)

        # Only a fit with a parent, as an ordinary one can have an empty name too.
        earlier_version = query.filter(
            m.Fit.id == item.id,
            m.Fit.name == "",
            sa.func.coalesce(m.Fit.path_prefix, "") == "",
            m.Fit.parent_id.is_not(None),
        )
        if earlier_version.first() is not None:
            raise exc.AggregatorException(
                f"The output at {item.directory} is a fit of sensitivity mapping or "
                f"expectation propagation. The database was made by an earlier version, "
                f"which mixed such fits in one row. Nothing was added. Delete the database "
                f"and build it again from the output folders."
            )

        if other is not None:
            where = f"at {other.directory}"
            recorded = _max_log_likelihood_of(other)
        else:
            row = query.filter(m.Fit.id == _row_id_of(item)).one_or_none()
            if row is None or not row.is_complete:
                return
            where = "in the database"
            recorded = row.max_log_likelihood

        if recorded is None:
            return
        current = _max_log_likelihood_of(item)
        if current is None or current == recorded:
            return

        raise exc.AggregatorException(
            f"The output at {item.directory} is a fit of sensitivity mapping or expectation "
            f"propagation, with the identifier of the fit {where}, but another maximum log "
            f"likelihood. They are of two runs which the database does not tell apart (e.g. "
            f"of other data, or one run made again), so they would be mixed. Nothing was "
            f"added. Add the runs to different databases, or run one again with a different "
            f"unique_tag (af.DirectoryPaths(unique_tag=...)) and move its old output out of "
            f"the folder."
        )

    def _row_of(self, item: SearchOutput) -> Optional["_Row"]:
        """
        What the row of the database with the identifier of an output records of its fit,
        or ``None`` if there is no row. The files of the row are not loaded.
        """
        columns = (
            self.session.query(m.Fit.name, m.Fit.unique_tag, m.Fit.path_prefix)
            .filter(m.Fit.id == item.id)
            .one_or_none()
        )
        return None if columns is None else _Row(*columns)

    def _fits(self):
        """
        Scrape data output into a directory tree so it can be added to the
        aggregator database.

        Returns
        -------
        Generator yielding Fit database objects
        """
        logger.info(f"Scraping directory {self.directory}")
        logger.info(f"{len(self.aggregator)} searches found")
        for item in self.aggregator:
            logger.info(
                f"Creating fit for: "
                f"{item.path_prefix} "
                f"{item.unique_tag} "
                f"{item.name} "
                f"{item.id} "
            )

            max_log_likelihood = (
                _max_log_likelihood_of(item)
                if _is_sub_fit(item)
                else item.max_log_likelihood
            )

            try:
                fit = self._retrieve_model_fit(item)
                if fit.is_complete and not item.is_complete:
                    logger.warning(
                        f"The output at {item.directory} is not finished, so the finished "
                        f"fit in the database with identifier {fit.id} is kept"
                    )
                    continue
                if max_log_likelihood is not None or fit.max_log_likelihood is None:
                    # The fit was continued or made again. Its samples and files are
                    # replaced below, so all of the row is that of this output.
                    if fit.max_log_likelihood != max_log_likelihood:
                        self._changed.add(fit.id)
                    fit.is_complete = item.is_complete
                    fit.max_log_likelihood = max_log_likelihood
                    fit.instance = item.instance
                    if fit.path_prefix is None and None not in (fit.name, item.name):
                        # Added before the path prefix was recorded.
                        fit.path_prefix = _path_prefix_of(item)
                logger.warning(
                    f"Fit already existed with identifier {fit.id}, and is updated from "
                    f"{item.directory}"
                )
            except sa.orm.exc.NoResultFound:
                fit = m.Fit(
                    id=_row_id_of(item),
                    name=item.name,
                    unique_tag=item.unique_tag,
                    model=item.model,
                    instance=item.instance,
                    is_complete=item.is_complete,
                    info=item.info,
                    max_log_likelihood=max_log_likelihood,
                    parent_id=item.parent_identifier,
                    # Tells apart another fit with this identifier (``_check_identities``).
                    path_prefix=_path_prefix_of(item),
                )

            _add_files_fit(fit, item)
            for i, child_analysis in enumerate(item.children):
                child_id = f"{fit.id}_{i}"
                child_fit = self._fit_with_id(child_id)
                if child_fit is None:
                    child_fit = m.Fit(id=child_id)
                    fit.children.append(child_fit)
                _add_files_fit(child_fit, child_analysis, is_child=True)

            yield fit

    def _grid_searches(self):
        """
        Retrieve grid searches recursively from an output directory by
        searching for the .is_grid_search file.

        Should be called after adding Fits as it relies on querying fits

        Yields
        ------
        Fit objects representing grid searches with child fits associated
        """
        for item in self.aggregator.grid_searches():
            cells = [
                self._retrieve_model_fit(search)
                for search in item.children
                if _is_cell_of(search, item)
            ]
            grid_search = self._row_of_grid_search(item, cells)
            if grid_search is None:
                logger.warning(
                    f"The grid search at {item.directory} has no cells, so it cannot be "
                    f"told apart from the fit in the database with the identifier "
                    f"{item.id!r}. It is not added"
                )
                continue

            is_changed = any(cell.id in self._changed for cell in cells)
            # Another copy of this grid search in the directory did not change them again.
            self._changed.difference_update(cell.id for cell in cells)
            if grid_search.is_complete and not item.is_complete and not is_changed:
                logger.warning(
                    f"The grid search at {item.directory} is not finished, so the finished "
                    f"one in the database is kept"
                )
            else:
                if is_changed or not grid_search.children:
                    # What is stored, e.g. the result, is not of these cells.
                    grid_search.jsons = []
                    grid_search.pickles = []
                    grid_search.arrays = []
                    grid_search.hdus = []
                    grid_search.fits = []
                grid_search.is_complete = item.is_complete
                _add_files(grid_search, item)

            for cell in cells:
                if cell not in grid_search.children:
                    grid_search.children.append(cell)
            yield grid_search

    def _row_of_grid_search(
        self, item: GridSearch, cells: List[m.Fit]
    ) -> Optional[m.Fit]:
        """
        The row of a grid search or sensitivity mapping, which is a new one if it was not
        added before.

        The identifier of its output is its ``unique_tag``, which other grid searches can
        have too, or which is empty. So it is found by its cells, which have rows of their
        own. It is ``None`` if it has no cells, and there is a row with its identifier.

        Parameters
        ----------
        item
            The output of the grid search.
        cells
            The rows of its cells.
        """
        for cell in cells:
            row = self._fit_with_id(cell.parent_id)
            if row is not None and row.is_grid_search:
                return row

        row_id = item.id
        row = self._fit_with_id(row_id)
        if row is not None:
            if not cells:
                return None
            if row.is_grid_search and not row.children and "result" not in row:
                # Added when it only began, before it had cells.
                return row
            # Of something else. The cells are only those of this grid search.
            values = [item.id, *sorted(cell.id for cell in cells)]
            row_id = md5(json.dumps(values).encode()).hexdigest()

        return m.Fit(id=row_id, unique_tag=item.unique_tag, is_grid_search=True)

    def _fit_with_id(self, row_id: Optional[str]) -> Optional[m.Fit]:
        """
        The row with an identifier, or ``None``. A query, unlike ``Session.get``, also finds
        a row which was added now and is not written yet.
        """
        return self.session.query(m.Fit).filter(m.Fit.id == row_id).one_or_none()

    def _retrieve_model_fit(self, item) -> m.Fit:
        """
        Retrieve a Fit, if one exists, corresponding to a given SearchOutput

        Parameters
        ----------
        item
            A SearchOutput from the classic Aggregator

        Returns
        -------
        A fit with the corresponding identifier

        Raises
        ------
        NoResultFound
            If no fit is found with the identifier
        """
        return self.session.query(m.Fit).filter(m.Fit.id == _row_id_of(item)).one()


class _Row(NamedTuple):
    """
    What the row of a fit records of it. ``None`` is not recorded, and the ``directory`` is
    only known for an output which is added now.
    """

    name: Optional[str] = None
    unique_tag: Optional[str] = None
    path_prefix: Optional[str] = None
    directory: Optional[Path] = None


def _is_cell_of(item: SearchOutput, grid_search: GridSearch) -> bool:
    """
    Whether an output in the folder of a grid search is one of its cells, and not one of
    another grid search in that folder.
    """
    for folder in item.directory.parents:
        if (folder / ".is_grid_search").exists():
            return folder == grid_search.directory
    return False


def _is_sub_fit(item: SearchOutput) -> bool:
    """
    Whether an output is of a fit of sensitivity mapping or expectation propagation. These
    record a parent, and an empty name and path prefix. A cell of a grid search has a name.
    """
    return (
        item.name == ""
        and not _path_prefix_of(item)
        and item.custom_identifier is None
        and bool(item.parent_identifier)
    )


def _row_id_of(item: SearchOutput) -> str:
    """
    The identifier of the row of an output, which is the identifier of its search.

    The searches of a sensitivity mapping or of expectation propagation often only differ by
    their data, which is not in the identifier. That of the run is added for these, and the
    folder of the fit in the run (``centre_5.0/[base]`` or ``factor/optimization_1``). They
    stay the same if the run is moved, copied or renamed.
    """
    if not _is_sub_fit(item):
        return item.id

    # Not resolved, as a link can have another name.
    directory = Path(os.path.abspath(item.directory))
    run = item.parent_identifier
    for folder in directory.parents:
        if (folder / ".is_grid_search").exists():
            # A sensitivity mapping. The fits do not record its unique tag, but this does.
            run += (folder / ".is_grid_search").read_text()
            break

    # The last two folders, or more if the name of a factor has a ``/``. This is only seen
    # if the folder of the run has the name of its identifier.
    place = directory.parts[-2:]
    for folder in directory.parents:
        if folder.name == item.parent_identifier:
            place = directory.relative_to(folder).parts
            break

    # Not an ``Identifier``, which depends on the config: a row must be found again.
    values = [item.id, run, *place]
    return md5(json.dumps(values).encode()).hexdigest()


def _max_log_likelihood_of(item: SearchOutput) -> Optional[float]:
    """
    The maximum log likelihood of an output, from its summary if it has no samples.
    """
    value = item.max_log_likelihood
    if value is None:
        try:
            value = item.samples_summary.max_log_likelihood_sample.log_likelihood
        except AttributeError:
            pass
    return value


def _path_prefix_of(item: SearchOutput) -> str:
    prefix = item.path_prefix or ""
    return prefix.as_posix() if isinstance(prefix, PurePath) else str(prefix)


def _check_name(row: _Row, item: SearchOutput):
    """
    Raise an ``AggregatorException`` if ``row``, which has the identifier of ``item``, is of
    a fit with another name or path prefix.

    Neither is part of the identifier, so two fits with the same settings, model and unique
    tag have the same one, also if their data is not the same. The row would have values of
    both.

    The fits of sensitivity mapping and of expectation propagation record an empty name and
    path prefix. They have other identifiers in the database (``_row_id_of``).

    Parameters
    ----------
    row
        The row, of the database or of an output which is added now.
    item
        The output of a search.
    """
    if row.name is None or item.name is None:
        return

    if row.path_prefix is None:
        recorded, current = Path(row.name), Path(item.name)
        accepted = (current,)
    else:
        prefix = Path(_path_prefix_of(item))
        recorded, current = Path(row.path_prefix) / row.name, prefix / item.name
        accepted = (current,)
        if row.directory is None:
            # Until 2024 the unique tag was added to the path prefix, so either can have it.
            tag = item.unique_tag or ""
            if current == Path(row.path_prefix) / tag / row.name:
                return
            accepted += (prefix / tag / item.name,)

    if recorded in accepted:
        return

    from autofit import exc

    def describe(path):
        if path == Path():
            return "no name"
        return f"the name '{path.as_posix()}'"

    where = "in the database" if row.directory is None else f"at {row.directory}"

    raise exc.AggregatorException(
        f"The output at {item.directory}, with {describe(current)}, has the settings, model "
        f"and unique_tag of the fit {where}, with {describe(recorded)}. The database does "
        f"not tell fits apart by their name or path_prefix, so they would be mixed. Nothing "
        f"was added. Add them to different databases, or fit one again with a different "
        f"unique_tag and move its old output out of the folder."
    )


def _check_custom_identity(fit: _Row, item: SearchOutput):
    """
    Raise an ``AggregatorException`` when ``item``, an output with a custom
    ``identifier=`` string, would reuse the row ``fit`` stored under that identifier
    by a different search (another name, unique tag or path prefix, or a generated
    row such as child ``0`` of the fit ``run``, which a custom ``run_0`` collides
    with). A custom identifier is not a hash of the search, so the same literal can
    name two different fits; merging the second into the first row would mix them.
    Rescraping the same output finds its own row and passes.
    """
    from autofit import exc

    stored = (fit.name, fit.unique_tag, fit.path_prefix or "")
    incoming = (item.name, item.unique_tag, _path_prefix_of(item))
    if stored != incoming:
        raise exc.AggregatorException(
            f"The custom identifier {item.id!r} of the output at {item.directory} is "
            f"already the identifier of a different database fit (name, unique_tag, "
            f"path_prefix {stored} against {incoming}). Give the fit a different "
            f"identifier, or scrape it into another database."
        )


SAMPLES_FILES = ("samples_info.json", "samples.csv")


def _missing_samples_files(item: SearchOutput, name: str = "") -> str:
    """
    The end of the warning that a samples table was not loaded: which files are missing.
    """
    directory = item.files_path / name if name else item.files_path
    missing = [
        filename for filename in SAMPLES_FILES if not (directory / filename).exists()
    ]
    if not missing:
        return ""
    return f": there is no {' or '.join(missing)} in {directory}"


def _has_samples_files(item: SearchOutput, name: str = "") -> bool:
    """
    Whether the output holds any part of a samples table: ``samples_info.json`` or
    ``samples.csv``, in ``files`` or, for ``name="latent"``, in ``files/latent``. A
    search writes both or neither, so one without the other is a damaged output.
    """
    directory = item.files_path / name if name else item.files_path
    return any((directory / filename).exists() for filename in SAMPLES_FILES)


def _add_files_fit(fit: m.Fit, item: SearchOutput, is_child: bool = False):
    """
    Add the samples, latent samples and files of an output to its database row.

    Two outputs have no samples by design and are skipped without a warning: the
    latent samples of an analysis that defines no latent variables, and the samples of
    a child analysis (``analyses/analysis_<i>``), which are its parent's. Samples that
    are missing from a search of its own, or are there but do not load, are warned about.

    Parameters
    ----------
    fit
        The database row the output is added to.
    item
        The output of a search, or of one of its child analyses.
    is_child
        Whether ``item`` is a child analysis.
    """
    if not is_child or _has_samples_files(item):
        try:
            fit.samples = item.samples
        except AttributeError:
            logger.warning(
                f"Failed to load samples for {fit.id}{_missing_samples_files(item)}"
            )

    if _has_samples_files(item, "latent"):
        try:
            fit.latent_samples = item.latent_samples
        except AttributeError:
            logger.warning(
                f"Failed to load latent variables for {fit.id}"
                f"{_missing_samples_files(item, 'latent')}"
            )

    _add_files(fit, item)


def _add_files(fit: m.Fit, item: SearchOutput):
    """
    Load files from the path and add them to the database.

    Parameters
    ----------
    fit
        A fit to which the pickles belong
    """
    for json_output in item.jsons:
        fit.set_json(json_output.name, json_output.dict)

    for pickle_output in item.pickles:
        fit.set_pickle(pickle_output.name, pickle_output.value)

    for array_output in item.arrays:
        if array_output.name in ("samples", "latent_samples"):
            continue
        try:
            fit.set_array(array_output.name, array_output.value)
        except ValueError:
            logger.debug(f"Failed to load array {array_output.name} for {fit.id}")

    for fits in item.fits:
        fit.set_fits(fits.name, fits.value)
