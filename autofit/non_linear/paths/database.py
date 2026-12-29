from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Optional, Union, TYPE_CHECKING

from autonerves.output import conditional_output, should_output
from .abstract import ANALYSIS_TAG_FILE, NOT_RECORDED, AbstractPaths
import numpy as np

from autonerves.dictable import to_dict, from_dict
from autofit.non_linear.samples.summary import SamplesSummary

if TYPE_CHECKING:
    from autofit.database.model import Fit


class DatabasePaths(AbstractPaths):
    stores_search_internal = False
    has_timer = False

    def __init__(
        self,
        session,
        name: Optional[str] = None,
        path_prefix: Optional[str] = None,
        is_identifier_in_paths=True,
        parent=None,
        save_all_samples=False,
        unique_tag: Optional["str"] = None,
    ):
        super().__init__(
            name=name,
            path_prefix=path_prefix,
            is_identifier_in_paths=is_identifier_in_paths,
            parent=parent,
        )
        self.session = session
        self._fit = None
        self.save_all_samples = save_all_samples
        self.unique_tag = unique_tag

    __nullify_fields__ = ("session",)

    parent: "DatabasePaths"

    @AbstractPaths.parent.setter
    def parent(self, parent: "DatabasePaths"):
        """
        The search performed before this search. For example, a search
        that is then compared to searches during a grid search.

        For database paths the parent must also be database paths.
        """
        if not (parent is None or isinstance(parent, DatabasePaths)):
            raise TypeError(
                "The parent of search that uses the database must also use the database"
            )
        self._parent = parent
        if hasattr(self, "session"):
            # Look the row up again, which gives it the new parent.
            self._fit = None

    @property
    def is_grid_search(self) -> bool:
        return self.fit.is_grid_search

    def create_child(
        self,
        name: Optional[str] = None,
        path_prefix: Optional[str] = None,
        is_identifier_in_paths: Optional[bool] = None,
        identifier: Optional[str] = None,
    ) -> "DatabasePaths":
        """
        Create a paths object which is the child of some parent
        paths object. This is done during a GridSearch so that
        results can be stored in the correct directory. It also
        allows database fit objects to be related correctly.

        If no instance is set the prior median model is used
        to ensure that the parent object is queryable.

        Parameters
        ----------
        identifier
        name
        path_prefix
        is_identifier_in_paths
            If False then this path's identifier will not be
            added to its output path.

        Returns
        -------
        A new paths object
        """
        self.fit.is_grid_search = True
        if self.fit.instance is None:
            self.fit.instance = self.model.instance_from_prior_medians()
        child = type(self)(
            session=self.session,
            name=name or self.name,
            path_prefix=path_prefix or self.path_prefix,
            is_identifier_in_paths=(
                is_identifier_in_paths
                if is_identifier_in_paths is not None
                else self.is_identifier_in_paths
            ),
            parent=self,
        )
        child.model = self.model
        child.search = self.search
        child.analysis_tag = self.analysis_tag
        child._identifier = identifier
        return child

    def for_sub_analysis(self, analysis_name: str) -> "DatabasePaths":
        """
        Paths for an analysis which is a child of another analysis.

        The analysis of one factor of a graph (``analyses/analysis_<i>``) is part of this
        fit, not a search with a fit of its own, so it is given ``DatabaseAnalysisPaths``.
        """
        match = re.fullmatch(r"analyses/analysis_(\d+)", analysis_name)
        if match is None:
            return super().for_sub_analysis(analysis_name)
        return DatabaseAnalysisPaths(
            parent=self, analysis_name=analysis_name, index=int(match.group(1))
        )

    def save_analysis_tag(self):
        """
        Record ``analysis_tag`` as the fit's ``analysis_tag`` json when it is set
        (directly, not through ``save_json``, so ``output.yaml`` cannot switch it off).
        """
        if self.analysis_tag is not None:
            self.fit.set_json(ANALYSIS_TAG_FILE, {"analysis_tag": self.analysis_tag})

    def recorded_analysis_tag(self):
        """
        The tag recorded on the database row of the current identifier, read without
        touching the session: no row is created or staged, no parent is assigned and
        nothing is flushed, so checking an output (tagged or not) never writes to the
        database. A cached row of another identifier is not consulted.
        """
        fit = self._existing_fit()
        if fit is None:
            return NOT_RECORDED
        try:
            return fit.get_json(ANALYSIS_TAG_FILE)["analysis_tag"]
        except KeyError:
            return NOT_RECORDED

    def check_name(self, is_cell: bool = False):
        """
        Raise ``FitNameMismatch`` if the row of the current identifier was made by a fit
        with another name or path prefix.

        Neither is part of the identifier. Two searches with the same settings, model and
        unique tag would share the row, and the second be given the result of the first.
        This is so even if the row has no samples yet, as both would then write to it.

        ``None`` is not recorded: the scraper of an output folder does not write the name of
        a grid search, and did not write the path prefix of a fit in earlier versions.

        Parameters
        ----------
        is_cell
            Whether this is a cell of a grid search, whose name the user cannot choose.
        """
        fit = self._existing_fit()
        if fit is None or fit.name is None:
            return

        name = Path(self.name)

        if fit.path_prefix is None:
            description = "name"
            recorded = Path(fit.name)
            current = name
            accepted = (current,)
        else:
            description = "path_prefix and name"
            recorded = Path(fit.path_prefix) / fit.name
            current = Path(self.path_prefix) / name
            # Until 2024 the unique tag was added to the path prefix.
            accepted = (current, Path(self.path_prefix) / (self.unique_tag or "") / name)

        if recorded in accepted:
            return

        from autofit import exc

        advice = "Give this search a different unique_tag"
        if not is_cell:
            advice += (
                f" if it is another fit (e.g. of other data). If it is the same fit, use "
                f"the {description} of the row"
            )

        raise exc.FitNameMismatch(
            f"The database already has a fit with the settings, model and unique_tag of "
            f"{'a cell of this grid search' if is_cell else 'this search'}, made with the "
            f"{description} '{recorded.as_posix()}' instead of '{current.as_posix()}'. "
            f"The database does not tell fits apart by these, so the result of the other "
            f"fit would be loaded. Nothing was written. {advice}."
        )

    def holds_prior_fit(self) -> bool:
        """
        Whether the database row of the current identifier holds a fit (it is
        complete, or has samples), read without touching the session like
        ``recorded_analysis_tag``. A row holding only pre-fit metadata is no fit.
        """
        fit = self._existing_fit()
        if fit is None:
            return False
        return bool(fit.is_complete) or fit._samples is not None

    def holds_prior_fit_in_archive(self) -> bool:
        return False

    def _existing_fit(self, identifier: Optional[str] = None) -> Optional["Fit"]:
        """
        The row stored under ``identifier``, by default the current one, or ``None``
        when there is none.

        A row added to the session but not yet flushed (``session.new``) is found
        first: the query below suppresses autoflush (checking must not write), so
        it cannot see pending rows.
        """
        from autofit.database.model import Fit

        identifier = identifier or self.identifier
        if self._fit is not None and self._fit.id == identifier:
            return self._fit
        for pending in self.session.new:
            if isinstance(pending, Fit) and pending.id == identifier:
                return pending
        with self.session.no_autoflush:
            return self.session.query(Fit).filter(Fit.id == identifier).one_or_none()

    def zip_remove(self):
        """
        Remove files from both the symlinked folder and the output directory
        """
        from autofit.database.aggregator.info import Info

        self.session.commit()
        Info(self.session).write()

        if self.remove_files:
            shutil.rmtree(self.output_path, ignore_errors=True)

    def __getstate__(self):
        d = self.__dict__.copy()
        # Paths which were unpickled, e.g. with the checkpoint of a search, have none.
        d.pop("session", None)
        return d

    @conditional_output
    def save_json(self, name, object_dict: Union[dict, list], prefix: str = ""):
        """
        Save a dictionary as a json file in the database

        Parameters
        ----------
        name
            The name of the json
        object_dict
            The dictionary to save
        """
        self.fit.set_json(name, object_dict)

    def load_json(self, name: str, prefix: str = "") -> Union[dict, list]:
        """
        Load a json file from the database

        Parameters
        ----------
        name
            The name of the json

        Returns
        -------
        The loaded dictionary
        """
        return self.fit.get_json(name)

    @property
    def samples(self):
        """
        The samples of the fit, with the model being fitted as ``DirectoryPaths.samples``
        has. The model stored with them is a copy whose priors have the identifiers of
        the run that wrote it, so the samples of one analysis of a graph could not be
        told apart by the priors of that analysis.

        Pickled paths may only have the row of an earlier fit (see ``fit``), which is
        returned with the model it was sampled with.
        """
        fit = self.fit
        samples = fit.samples
        if (
            samples is not None
            and self.model is not None
            and fit.id == self.identifier
        ):
            samples.model = self.model
        return samples

    def load_samples_of(self, identifier: str):
        """
        The samples of the fit stored under ``identifier``, an earlier fit of this search,
        with the model stored with them. ``None`` when there are none.
        """
        if hasattr(self, "session"):
            fit = self._existing_fit(identifier)
        else:
            # Pickled, so only the row it had is there.
            fit = self._fit
            if fit is not None and fit.id != identifier:
                fit = None
        return None if fit is None else fit.samples

    @conditional_output
    def save_array(self, name, array: np.ndarray):
        """
        Save an array as a json file in the database

        Parameters
        ----------
        name
            The name of the array
        array
            The array to save
        """
        self.fit.set_array(name, array)

    def load_array(self, name: str) -> np.ndarray:
        """
        Load an array from the database

        Parameters
        ----------
        name
            The name of the array

        Returns
        -------
        The loaded array
        """
        return self.fit.get_array(name)

    @conditional_output
    def save_fits(self, name: str, fits, prefix: str = ""):
        """
        Save a fits file in the database

        Parameters
        ----------
        name
            The name of the fits file
        fits
            The fits file to save
        """
        self.fit.set_fits(name, fits)

    def load_fits(self, name: str, prefix: str = ""):
        """
        Load a fits file from the database

        Parameters
        ----------
        name
            The name of the fits file

        Returns
        -------
        The loaded hdu
        """
        return self.fit.get_fits(name)

    @conditional_output
    def save_object(self, name: str, obj: object, prefix: str = ""):
        self.fit[name] = obj

    def load_object(self, name: str, prefix: str = ""):
        return self.fit[name]

    def remove_object(self, name: str):
        del self.fit[name]

    def is_object(self, name: str) -> bool:
        return name in self.fit

    def save_search_internal(self, obj):
        pass

    def load_search_internal(self):
        pass

    def remove_search_internal(self):
        pass

    @property
    def fit(self) -> Fit:
        from autofit.database.model import Fit
        from autofit.database.sqlalchemy_ import sa

        if (
            self._fit is not None
            and self._fit.id != self.identifier
            and hasattr(self, "session")
        ):
            # The search was used again, for another model or analysis tag: the cached row
            # belongs to the earlier fit. Pickled paths have no session, so only that row.
            self._fit = None
        if self._fit is None:
            try:
                self._fit = (
                    self.session.query(Fit).filter(Fit.id == self.identifier).one()
                )
            except sa.orm.exc.NoResultFound:
                self._fit = Fit(
                    id=self.identifier,
                    is_complete=False,
                    unique_tag=self.unique_tag,
                    path_prefix=self.path_prefix,
                    name=self.name,
                )
                self.session.add(self._fit)

            # Only once: when an earlier result is read, the parent may have been used again
            # and have the row of a later fit.
            if self.parent is not None:
                self._fit.parent = self.parent.fit
        return self._fit

    @property
    def is_complete(self) -> bool:
        return self.fit.is_complete

    def completed(self):
        self.fit.is_complete = True

    def save_summary(
        self,
        samples,
        latent_samples,
        log_likelihood_function_time,
        visualization_time = None,
    ):
        self.fit.instance = samples.max_log_likelihood()
        self.fit.max_log_likelihood = samples.max_log_likelihood_sample.log_likelihood

    def save_samples(self, samples):
        if not self.save_all_samples:
            samples = samples.minimise()

        self.fit.samples = samples
        self.fit.set_json("samples_info", samples.samples_info)

    def save_samples_summary(
        self, samples_summary: SamplesSummary, name="samples_summary"
    ):
        model = samples_summary.model

        filter_args = tuple(
            arg_name
            for arg_name in (
                "errors_at_sigma_1",
                "errors_at_sigma_3",
                "values_at_sigma_1",
                "values_at_sigma_3",
                "max_log_likelihood_sample",
                "median_pdf_sample",
            )
            if not should_output(arg_name)
        )

        samples_summary.model = None
        self.fit.set_json(
            name or "samples_summary",
            to_dict(samples_summary, filter_args=filter_args),
        )
        samples_summary.model = model

    def load_samples_summary(self) -> SamplesSummary:
        try:
            summary_dict = self.fit.get_json("samples_summary")
        except KeyError:
            raise FileNotFoundError(
                f"No samples_summary saved for fit {self.identifier}"
            )
        samples_summary = from_dict(summary_dict)
        samples_summary.model = self.model

        return samples_summary

    def save_latent_samples(self, latent_samples):
        if not self.save_all_samples:
            latent_samples = latent_samples.minimise()
        self.fit.latent_samples = latent_samples

    def load_latent_samples(self):
        return self.fit.latent_samples

    def _load_samples(self):
        samples = self.fit.samples
        samples.model = self.model
        return samples

    def load_samples(self):
        return self._load_samples().sample_list

    def load_samples_info(self):
        return self._load_samples().samples_info

    def save_all(self, info, *_, **kwargs):
        self.fit.info = info
        self.fit.model = self.model
        if info:
            self.save_json("info", info)
        self.save_json("search", to_dict(self.search))
        self.save_json("model", to_dict(self.model))
        self.save_analysis_tag()

        from autofit.database.aggregator.info import Info

        self.session.commit()
        Info(self.session).write()


class DatabaseAnalysisPaths(DatabasePaths):
    def __init__(self, parent: DatabasePaths, analysis_name: str, index: int):
        """
        What one analysis of a graph (``FactorGraphModel``) saves during a fit which is
        written to a database.

        It is kept in a row that is a child of the fit's, with no model or samples of its
        own, as when the output folder of such a fit is added to a database (``Scraper``).
        ``Aggregator.child_values`` reads it.

        Parameters
        ----------
        parent
            The paths of the fit.
        analysis_name
            The folder of the analysis in the fit's output, e.g. for its images.
        index
            The position of the analysis in the graph.
        """
        self.analysis_name = analysis_name
        self.index = index
        super().__init__(session=parent.session, parent=parent)
        self.analysis_tag = parent.analysis_tag

    @property
    def identifier(self) -> str:
        return f"{self.parent.identifier}_{self.index}"

    @property
    def output_path(self) -> Path:
        return self.parent.output_path / self.analysis_name

    @property
    def is_complete(self) -> bool:
        return self.parent.is_complete

    @property
    def fit(self) -> Fit:
        from autofit.database.model import Fit

        if self._fit is None or self._fit.id != self.identifier:
            parent_fit = self.parent.fit
            self._fit = (
                self.session.query(Fit).filter(Fit.id == self.identifier).one_or_none()
            )
            if self._fit is None:
                self._fit = Fit(id=self.identifier)
                self.session.add(self._fit)
            self._fit.parent = parent_fit
        return self._fit
