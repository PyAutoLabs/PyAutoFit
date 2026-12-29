import os

from emcee.backends import HDFBackend


class ResumableHDFBackend(HDFBackend):
    def __init__(self, filename, holds_chain: bool = False, **kwargs):
        """
        emcee's `HDFBackend`, except that a file which cannot be read raises instead of being
        taken for one that was never initialised.

        `HDFBackend.initialized` is `False` for any `OSError`, and `emcee.EnsembleSampler` then
        deletes the chain in the file to start a new one. So one failed read, e.g. on a network
        filesystem, would destroy the chain of the run being resumed.

        Parameters
        ----------
        filename
            The HDF5 file the chain is stored in.
        holds_chain
            `True` if the file is known to exist, because a run is being resumed from it. That it
            cannot be found is then an error too.
        kwargs
            Passed to `HDFBackend`.
        """
        super().__init__(filename=filename, **kwargs)
        self.holds_chain = holds_chain

    @property
    def initialized(self) -> bool:
        if not self.holds_chain and not os.path.exists(self.filename):
            return False
        with self.open() as f:
            return self.name in f
