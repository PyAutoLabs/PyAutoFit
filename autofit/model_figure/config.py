"""
The single gate every model figure is written behind.

``output.yaml``'s ``model_figure`` key is read **strictly** here so that both
the per-search ``model.png`` hook (``autofit.non_linear.paths.directory``) and
the EP factor-graph figures ask the same question of the same key.
"""

from autonerves import conf

__all__ = ["model_figure_enabled", "ep_overlays"]


def model_figure_enabled() -> bool:
    """
    Whether `model.png` -- the model figure drawn beside `model.info` -- is written.

    The `output.yaml` key `model_figure` is read **strictly**: an absent key means
    off.

    This deliberately does NOT use `autonerves.output.should_output`
    (`autonerves/output.py:should_output`), which falls back to `output.yaml`'s
    `default:` entry whenever a key is absent. That entry is `true` in every
    workspace, so a brand new key that so far only exists in the library's own
    default config would silently switch the figure ON in every config which has
    not yet added it. Only a config that explicitly opts in writes the file.
    """
    try:
        return bool(conf.instance["output"]["model_figure"])
    except KeyError:
        return False


def ep_overlays() -> tuple:
    """
    The overlays an EP run draws on its `graph_state.png`
    (`autofit.model_figure.ep.overlays.OVERLAYS`): the names under the `output.yaml` key
    `model_figure_ep_overlays`, and none if it is absent or empty.

    A key of its own, and not one nested under `model_figure`: `autonerves` cannot merge a
    mapping in one config with a bool in another, and configs already hold the bool.
    """
    try:
        names = conf.instance["output"]["model_figure_ep_overlays"]
    except KeyError:
        return ()
    if not isinstance(names, (list, tuple)):
        names = (names,) if names else ()
    return tuple(names)
