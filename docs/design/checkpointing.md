# Design note: archives, resume states and checkpointing

Status: search-extensibility phase A3 (decision D5). Implemented in
`autofit/non_linear/checkpoint.py`; the samples conversion that reads the archive is
`autofit/non_linear/samples/adapter.py`. This note fixes the meaning of the two kinds
of internal state, how they are written, what happens when they are corrupt, and which
files survive the end of a fit.

## Two kinds of internal state

A search's `search_internal/` folder used to hold one thing that meant two things: a
checkpoint an interrupted run resumes from, and the post-hoc archive of the backend's
results. The config key `output.search_internal: false` deletes the folder at the end
of a fit, so searches whose results could not be rebuilt without it (Emcee,
BlackJAX NUTS, SMC) forced the key on in their `__init__`, which leaked to every later
search in the process. A3 separates the two:

| Role | Class attribute | Default | Written | Read by |
|---|---|---|---|---|
| **archive** (`result_internal`) | `NonLinearSearch.checkpointer` | `DillCheckpointer()` | at the end of the fit (`output_search_internal` -> `checkpointer.finalize`), and by searches that also save it mid-run | `Result.search_internal`, `samples_via_internal_from` on a completed folder |
| **resume state** | `NonLinearSearch.resume_state` | `None` | by the backend during the run | the search's own resume path; `samples_via_internal_from` falls back to it when no archive exists yet |

Only searches that genuinely resume an interrupted run declare a resume state, and
`resumable = True` is declared only for them: Dynesty and Nautilus (native backend
checkpoints), NSS (its own pickle), MultiStart (whose archive dill is also its resume
state) and Emcee (whose HDF backend is both). BlackJAX NUTS and SMC start every `_fit`
afresh, so they are not resumable and have no resume state.

| Search | Archive | Resume state |
|---|---|---|
| Emcee | `NativeFileCheckpointer("search_internal.hdf", load_emcee_backend, retain_after_completion=True)` | the same file |
| Zeus, BFGS, LBFGS, Drawer | `DillCheckpointer()` | none |
| BlackJAX NUTS, SMC | `PickleCheckpointer()` (`search_internal.pickle`, retained) | none |
| DynestyStatic, DynestyDynamic | `DillCheckpointer()` | `NativeFileCheckpointer("savestate.save", <Sampler>.restore)` |
| Nautilus | `DillCheckpointer(strip_attributes=("pool_l", "pool_s"))` | `NativeFileCheckpointer("checkpoint.hdf5", ...)`; only nautilus can reopen it (inside a `Sampler` built with the run's prior and likelihood), so its loader raises `NotImplementedError` |
| NSS | `DillCheckpointer()` | `NativeFileCheckpointer("nss_checkpoint.pkl", _load_checkpoint)` (written, read and deleted by NSS's `run(ctx)`) |
| MultiStart* | `DillCheckpointer()` | the same file |

Every existing filename is kept, so output folders written before A3 still load.

## Atomic writes

Every file autofit writes itself is written atomically: `Checkpointer.save` dumps to a
sibling temporary file (`<name>.<pid>.tmp`) and `os.replace`s it into place
(`autofit.tools.util.open_atomic`). A write interrupted by an exception, a
`KeyboardInterrupt`, a full disk or a killed process therefore leaves the previous
file whole, and the temporary file is removed on the exception paths.

Native files are written by their backend, with the backend's own guarantees:
dynesty's `save_sampler` writes `savestate.save.tmp` and renames it; NSS's
`_save_checkpoint` uses the same tmp-and-rename; emcee's `HDFBackend` and nautilus's
`checkpoint.hdf5` are HDF5 files appended in place by `h5py`, so an interrupted write
can leave them unreadable. `NativeFileCheckpointer.save` and `finalize` are no-ops:
autofit never writes or rewrites a native file.

## Nautilus at 91 or more parameters

nautilus-sampler 1.0.5 cannot write its own checkpoint for a model with 91 or more
free parameters. `Ellipsoid.write` (`nautilus/bounds/basic.py`, lines 404-407) stores
each ellipsoid bound's `n_dim x n_dim` float64 matrices (`A`, `B`, `B_inv`) as HDF5
attributes, and `Sampler.write` creates the file with `h5py.File(filepath, 'x')`
(`nautilus/sampler.py`, line 1270), which uses HDF5's earliest file format. That
format caps an object-header message at 64 KiB, so from `n_dim = 91`
(`91**2 * 8` bytes > 64 KiB) the first write after an ellipsoid bound raises
`OSError: Unable to synchronously create attribute (object header message is too large)`
and the run dies, although the sampler itself is fine.

The workaround is `_large_attribute_hdf5()` in `autofit/non_linear/search/nest/nautilus/search.py`.
Around sampler construction and the sampling loop, on both execution paths
(`fit_x1_cpu` and `fit_multiprocessing`), it replaces `nautilus.sampler.h5py` with a
proxy whose `File` defaults to `libver=('v108', 'latest')`. That is the HDF5 1.8 format,
which stores attributes of any size densely. Every other attribute is the real `h5py`'s,
and the module is restored when the block exits. The checkpoint then round-trips and
resumes at any `n_dim`. A file written this way needs HDF5 >= 1.8 to read, which every
supported h5py has. The workaround is to be removed once nautilus fixes this upstream;
`test__d100_ellipsoid_write_fails_in_nautilus_default_format` is a strict xfail that
starts XPASSing (and so fails) when that happens.

Two related settings on `af.Nautilus`:

- **Live-point floor.** nautilus's ellipsoid fit needs more points than dimensions
  (`Ellipsoid.compute`, `nautilus/bounds/basic.py`, lines 298-300), and nothing checks
  this before the first bound. `Nautilus.check_model` (run by `fit`, and again at the
  top of `run(ctx)`) raises `SearchException` (`NAUTILUS_N_LIVE_MESSAGE`) before any
  likelihood call unless `n_live > prior_count` and, when set,
  `n_points_min >= prior_count + 1`.
- **`checkpoint=False`.** This passes no filepath to nautilus, so no `checkpoint.hdf5`
  is written and an interrupted fit starts again from scratch. It is an explicit
  resume-less mode rather than a fix. It does not change the samples, so it is not an
  identifier field.

Upstream issue: <link pending>.

## Corruption

A corrupt file is never silently replaced by a different source of samples:

- `Checkpointer.load` raises whatever its deserialiser raises (`EOFError`,
  `pickle.UnpicklingError`, `OSError` from `h5py`, ...). It never converts a corrupt
  file into `FileNotFoundError`.
- `NonLinearSearch.samples_from` falls back to `samples.csv` (with a WARNING) only for
  `FileNotFoundError` and `NotImplementedError` (A0b's narrowed fallback), so a
  corrupt archive surfaces as an error rather than as silently older samples.
- On the resume path, a damaged file is moved aside, never deleted: its
  `search_internal/` folder is renamed `search_internal.failed_<utc>/`, a warning says so
  and the search starts fresh (`resume_state_usable`). `FitContext` does this for every
  search with a resume state, and Zeus and BFGS / LBFGS do it for the archive they continue
  from.

Only a short list of errors shows that a file is damaged. Any other is raised, with a note
saying that the file was left where it is, because the file may be sound: the operating
system could not read it, a package is not installed, a pickled class has moved, there is
not enough memory, or JAX has no device for the arrays.

| File | Errors that show damage |
|---|---|
| pickle, dill (`pickle_shows_damage`) | `EOFError`, `UnpicklingError` |
| dynesty's savestate (`savestate_shows_damage`) | those, and `MemoryError` (a damaged pickle can ask for any amount of memory) |
| HDF5: Emcee, Nautilus (`hdf5_shows_damage`) | `HDF5_PROBE_ERRORS`, unless the error has an `errno` or names one in its text (`h5py` does that for a read which fails once the file is open) |

NSS's checkpoint is probed by unpickling its NumPy arrays only, so no JAX device is needed.

Another job may be using the same output, so a file is only moved if it fails twice,
`PROBE_INTERVAL` seconds apart, and has not changed in between or since. A file that is
being written can look damaged for a moment, and a second job rerunning the same damaged
fit must not move the new folder of the first. So the job that moves a folder first claims it,
by creating the file `.moving_aside` in it, which only one job can do, and then checks the file
once more. A job which finds that the folder has gone starts fresh.

A job killed between the two leaves its claim, and later reruns then raise and say to delete it.
It is not taken over automatically: two jobs could both judge it abandoned.

A file that was read, but that the search then fails to resume from, is not overwritten
either: Zeus, BFGS and LBFGS raise, and MultiStart moves a state without the entries it
needs aside. Emcee reads its chain through `ResumableHDFBackend`, because emcee's own backend
takes a file it cannot open for an empty one, whose chain the sampler then deletes.

Nothing removes the `search_internal.failed_<utc>/` folders. If the cause persists, each
rerun can add one: on a full disk, for example, an interrupted HDF5 write damages the file
again, and the folders use the disk up further. Delete them by hand once they are not needed.

## Retention precedence

When a fit completes, `NonLinearSearch.post_fit_output` decides which files survive,
in this order:

1. **`checkpointer.retain_after_completion`.** When true (Emcee, BlackJAX NUTS, SMC),
   the archive is always kept: their results cannot be rebuilt without it. This
   replaces the three `conf.instance["output"]["search_internal"] = True` mutations
   those searches made in `__init__`; constructing a search never changes the
   configuration.
2. **`output.search_internal`** (`config/output.yaml`). Otherwise, `true` keeps the
   archive and `false` removes the whole `search_internal/` folder (archive, resume
   state and timer files).
3. **The resume state** is deleted once the fit completes, because there is nothing
   left to resume, unless it is the archive's own file (Emcee, MultiStart) or declares
   `retain_after_completion`.
4. **Zipping.** Whatever survives is archived in `<identifier>.zip` and restored by
   `paths.restore()`, so a completed folder unzipped later loads its archive again.

A retained archive is therefore always readable after completion: a completed Dynesty
folder keeps `search_internal.dill`, which is what `samples_via_internal_from` reads
(`savestate.save` is the resume state and is removed).

## Loading, and outputs written before A3

Loading is injected rather than hard-coded in `paths`: `DirectoryPaths` knows its
search (`paths.search`), and `DirectoryPaths.load_search_internal()` asks that
search's `checkpointer`. `Result.search_internal` and every `samples_via_internal_from`
go through it.

Format-aware legacy detection is kept, not replaced by a dill-only fallback. The emcee
probe that used to live inline in `DirectoryPaths.load_search_internal` ("a nasty
hack") moved to `checkpoint.load_legacy_search_internal(directory)`, which tries, in
order, `search_internal.hdf` (an emcee `HDFBackend`), `search_internal.pickle` (NUTS,
SMC) and `search_internal.dill`. It is used when the paths has no search (a folder
opened on its own) and when a checkpointer's own archive file is absent, so an output
folder written before its search chose a strategy still loads.

Per output kind:

| Paths | Archive save | Archive load |
|---|---|---|
| `DirectoryPaths` (and `SubDirectoryPaths`) | the strategy's file under `files/search_internal/` | the strategy, then the legacy probe |
| zipped output | restored from the `.zip` by `paths.restore()` | as `DirectoryPaths` |
| `DatabasePaths` | no-op (results live in the database) | `None` |
| `NullPaths` | no-op | `None` |
| summary-only output (no `search_internal/`, e.g. `output.search_internal: false`) | n/a | `FileNotFoundError`, so `samples_from` and `Result.samples` use `samples.csv` |

The resume state is separate. Dynesty, Nautilus, Emcee, NSS and MultiStart write it into the
output folder of a fit with a database too, so a stopped fit resumes and a damaged file
is moved aside, as without a database. The file is kept when the fit completes, as there is no
archive to replace it (`general.output.remove_files: true` deletes it with the rest of the
folder).

Before any fit resumes, with or without a database, the best point of the file is evaluated with the
data of the fit (`FitContext._check_likelihood_of_resume_state`). If its likelihood has changed, the
fit stops with an error and the file is left as it is. The check of the earlier result
(`Fitness.check_log_likelihood`) does not replace this. A stopped fit may have written no result.
The result in the output folder can also be of another fit than the file, because a fit with a
database uses the same folder as one of the same name without, but writes only the file there.

The aggregator never reads the archive: it rebuilds samples from `samples.csv` and
`samples_info.json["class_path"]`, which A3 leaves unchanged (the golden fixtures in
`test_autofit/non_linear/samples/golden/` pin `samples.csv` byte for byte).
