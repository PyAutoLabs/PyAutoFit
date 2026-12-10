"""
The look of the static results site (``autofit.export.site``): the page shell, a few
components and the one stylesheet, written to ``assets/site.css``.

Every page is rendered in Python and is self-contained: no JavaScript, no fetches, only
relative links, so the site opens from ``file://`` and from any static host alike. It
is phone-first and follows the reader's light / dark preference. Colour is reserved for
result states (``ok`` / ``warn`` / ``bad``, ``muted`` for superseded) and for marking a
finding that is not confirmed; everything else is plain type.

Every value that comes from a result (names, reasons, file contents) goes through
``escape``; only the HTML a ``SiteHook`` returns is inserted as it is.
"""
import html
import json
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

CSS = """\
:root{color-scheme:light dark;--bg:#fff;--fg:#1f2328;--muted:#59636e;--line:#d8dee4;
 --panel:#f6f8fa;--accent:#0b6fa4;--ok:#1a7f37;--warn:#9a6700;--bad:#d1242f}
@media(prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#f0f6fc;--muted:#9198a1;
 --line:#2c333c;--panel:#151b23;--accent:#5ec7f5;--ok:#3fb950;--warn:#d29922;
 --bad:#f85149}}
*{box-sizing:border-box}
body{margin:0 auto;max-width:77.5rem;padding:0 1rem 4rem;background:var(--bg);
 color:var(--fg);font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,
 Arial,sans-serif;-webkit-text-size-adjust:100%;overflow-wrap:anywhere}
@media(min-width:46rem){body{padding:0 1.5rem 4rem}}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
header{padding:1.2rem 0 .4rem;border-bottom:1px solid var(--line);margin-bottom:1rem}
header h1{margin:.2rem 0;font-size:1.5rem}
nav.crumbs{font-size:.9rem;color:var(--muted)}
h2{font-size:1.15rem;margin:1.6rem 0 .5rem;padding-bottom:.2rem;
 border-bottom:1px solid var(--line)}
.muted{color:var(--muted)}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.state{font-weight:600;white-space:nowrap}
.state.muted{font-weight:400}
.stats{display:flex;flex-wrap:wrap;gap:.5rem;padding:0;margin:.5rem 0;list-style:none}
.stats li{border:1px solid var(--line);border-radius:8px;padding:.35rem .7rem;
 background:var(--panel)}
.stats b{font-size:1.15rem;margin-right:.3rem}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.93rem}
th,td{text-align:left;padding:.35rem .6rem .35rem 0;border-bottom:1px solid var(--line);
 vertical-align:top}
th{color:var(--muted);font-weight:600}
td.num{font-variant-numeric:tabular-nums}
pre{overflow-x:auto;background:var(--panel);border:1px solid var(--line);
 border-radius:8px;padding:.7rem;font-size:.85rem}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.9em}
dl.fields{display:grid;grid-template-columns:max-content 1fr;gap:.2rem 1rem;margin:.5rem 0}
dl.fields dt{color:var(--muted)}dl.fields dd{margin:0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(15rem,1fr));gap:1rem}
.grid figure{margin:0;border:1px solid var(--line);border-radius:8px;overflow:hidden;
 background:var(--panel)}
.grid img{display:block;width:100%;height:auto;background:#fff}
.grid figcaption{padding:.4rem .6rem;font-size:.88rem}
.grid .empty{padding:2rem .6rem;text-align:center}
details summary{cursor:pointer;color:var(--accent)}
footer{margin-top:3rem;font-size:.85rem;color:var(--muted)}
.badge{display:inline-block;border:1px solid currentColor;border-radius:4px;
 padding:0 .35rem;font-size:.8rem;white-space:nowrap}
ul.timeline{list-style:none;padding:0;margin:.5rem 0}
ul.timeline li{padding:.4rem 0;border-bottom:1px solid var(--line)}
ul.timeline .date{color:var(--muted);font-variant-numeric:tabular-nums;margin-right:.6rem}
ul.timeline li.note{font-size:.88rem;color:var(--muted)}
ul.timeline li.note .tag{font-style:italic;margin-right:.4rem}
.small{font-size:.85rem}
.gallery{display:grid;gap:1.5rem;margin:.5rem 0}
.gallery .row{display:grid;grid-template-columns:60% 1fr;gap:1rem;align-items:start;
 padding-bottom:1.5rem;border-bottom:1px solid var(--line)}
@media(max-width:50rem){.gallery .row{grid-template-columns:1fr}}
.gallery figure{margin:0}
.gallery img{display:block;width:100%;height:auto;background:#fff;
 border:1px solid var(--line);border-radius:8px}
.gallery figcaption{padding:.3rem 0;font-size:.95rem}
.gallery .empty{padding:2rem .6rem;text-align:center;border:1px solid var(--line);
 border-radius:8px}
table.sigma{font-size:.82rem}
table.sigma td,table.sigma th{padding:.15rem .5rem .15rem 0}
table.sigma td.num{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
 white-space:nowrap}
"""

STATE_CLASS = {
    "completed": "ok",
    "running": "warn",
    "interrupted_valid_ckpt": "warn",
    "failed": "bad",
    "corrupt_zip": "bad",
    "corrupt_ckpt": "bad",
    "never_started": "bad",
    "superseded": "muted",
    # Completeness statuses.
    "done": "ok",
    "incomplete": "warn",
    "missing": "bad",
    "duplicate": "warn",
}


def escape(value) -> str:
    return "" if value is None else html.escape(str(value), quote=True)


def state(value: Optional[str], reason: Optional[str] = None) -> str:
    """
    A result state (or completeness status) in its colour, with its reason.
    """
    text = (
        f'<span class="state {STATE_CLASS.get(value or "", "")}">{escape(value)}</span>'
    )
    if reason:
        text += f' <span class="muted">{escape(reason)}</span>'
    return text


def finding_status(status: str, drafted_by: str, confirmed: Optional[str]) -> str:
    """
    How a finding's status reads: a confirmed one plainly with its date, a draft
    marked (an agent's draft as unconfirmed, in the warning colour, never the ``ok``
    one), a retracted one muted.
    """
    if status == "confirmed":
        return f'<span class="muted">confirmed {escape(confirmed)}</span>'
    if status == "draft" and drafted_by == "agent":
        return '<span class="badge warn">agent draft — not confirmed</span>'
    if status == "draft":
        return '<span class="badge muted">draft</span>'
    return f'<span class="badge muted">{escape(status)}</span>'


def link(href: str, text) -> str:
    return f'<a href="{escape(href)}">{escape(text)}</a>'


def stats(counts: Dict[str, int]) -> str:
    items = "".join(
        f'<li><b class="{STATE_CLASS.get(name, "")}">{count}</b>{escape(name)}</li>'
        for name, count in counts.items()
    )
    return f'<ul class="stats">{items}</ul>'


def table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """
    A table; ``rows`` hold HTML already escaped.
    """
    rows = list(rows)
    if not rows:
        return '<p class="muted">None.</p>'
    head = "".join(f"<th>{escape(header)}</th>" for header in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def fields(items: Iterable[Tuple[str, str]]) -> str:
    """
    A definition list; values are HTML already escaped.
    """
    body = "".join(f"<dt>{escape(key)}</dt><dd>{value}</dd>" for key, value in items)
    return f'<dl class="fields">{body}</dl>'


def figure_grid(figures: Iterable[Tuple[Optional[str], str, Optional[str]]]) -> str:
    """
    Captioned figures: each ``(image src or None, caption HTML, link href or None)``.
    """
    tiles = []
    for src, caption, href in figures:
        if src:
            image = f'<img src="{escape(src)}" alt="" loading="lazy">'
        else:
            image = '<div class="empty muted">no image</div>'
        if href:
            image = f'<a href="{escape(href)}">{image}</a>'
        tiles.append(f"<figure>{image}<figcaption>{caption}</figcaption></figure>")
    if not tiles:
        return '<p class="muted">None.</p>'
    return f'<div class="grid">{"".join(tiles)}</div>'


def page(
    title: str,
    body: str,
    depth: int,
    crumbs: Sequence[Tuple[str, str]] = (),
    footer: str = "",
) -> str:
    """
    A whole page. ``depth`` is how many folders below the site root it sits;
    ``crumbs`` are ``(href, text)`` pairs, relative to the page.
    """
    root = "../" * depth
    trail = " / ".join(link(href, text) for href, text in crumbs)
    nav = f'<nav class="crumbs">{trail}</nav>' if trail else ""
    foot = f"<footer>{footer}</footer>" if footer else ""
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(title)}</title>"
        f'<link rel="stylesheet" href="{root}assets/site.css"></head>'
        f"<body><header>{nav}<h1>{escape(title)}</h1></header>"
        f"<main>{body}</main>{foot}</body></html>\n"
    )


def plain(value):
    """
    A PyAutoFit ``to_dict`` document (``{"type": ..., "arguments": ...}``) as plain
    dicts and lists.
    """
    if isinstance(value, dict):
        if "arguments" in value and value.get("type") in ("instance", "dict"):
            return plain(value["arguments"])
        if "values" in value and value.get("type") in ("tuple", "list"):
            return [plain(item) for item in value["values"]]
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [plain(item) for item in value]
    return value


def _number(value) -> str:
    if isinstance(value, float):
        return escape(f"{value:.6g}")
    if isinstance(value, list) and all(isinstance(v, (int, float)) for v in value):
        return escape(", ".join(_number(v) for v in value))
    return escape(value)


_SAMPLE_COLUMNS = (
    ("max_log_likelihood_sample", "max log likelihood"),
    ("median_pdf_sample", "median PDF"),
)
_RANGE_COLUMNS = (("values_at_sigma_3", "3σ range"), ("values_at_sigma_1", "1σ range"))


def samples_summary(text: str) -> str:
    """
    A compact view of ``samples_summary.json``: its scalars, a parameter table of the
    samples and ranges it holds, and the raw document folded away.
    """
    try:
        document = plain(json.loads(text))
    except ValueError:
        return f"<pre>{escape(text)}</pre>"
    parts = []
    if isinstance(document, dict):
        scalars = [
            (key, _number(value))
            for key, value in document.items()
            if isinstance(value, (int, float, str)) and not isinstance(value, bool)
        ]
        columns: List[Tuple[str, Dict]] = []
        for key, label in _SAMPLE_COLUMNS:
            sample = document.get(key)
            if isinstance(sample, dict) and isinstance(sample.get("kwargs"), dict):
                columns.append((label, sample["kwargs"]))
                if key == "max_log_likelihood_sample":
                    for name in ("log_likelihood", "log_prior"):
                        if isinstance(sample.get(name), (int, float)):
                            scalars.append((name, _number(sample[name])))
        for key, label in _RANGE_COLUMNS:
            if isinstance(document.get(key), dict):
                columns.append((label, document[key]))
        if scalars:
            parts.append(fields(scalars))
        if columns:
            names = []
            for _, values in columns:
                names.extend(name for name in values if name not in names)
            rows = [
                [f"<code>{escape(name)}</code>"]
                + [_number(values.get(name)) for _, values in columns]
                for name in names
            ]
            parts.append(table(["parameter"] + [label for label, _ in columns], rows))
    parts.append(
        "<details><summary>samples_summary.json</summary>"
        f"<pre>{escape(json.dumps(document, indent=1))}</pre></details>"
    )
    return "".join(parts)


def _common_prefix(names: Sequence[str]) -> int:
    """
    How many leading dotted segments every name shares, always leaving at least the
    last segment of each.
    """
    split = [name.split(".") for name in names]
    if not split:
        return 0
    count = 0
    shortest = min(len(parts) for parts in split)
    while count < shortest - 1 and len({parts[count] for parts in split}) == 1:
        count += 1
    return count


def sigma_table(text: Optional[str], max_parameters: int, results_href: str) -> Optional[str]:
    """
    The fit-gallery view of a ``samples_summary.json``: the log evidence and maximum
    log likelihood, then one row per free parameter with its median PDF value and 3σ
    range. Above ``max_parameters`` parameters, a link to the result page instead.
    ``None`` when there is no summary or it does not parse.
    """
    if not text:
        return None
    try:
        document = plain(json.loads(text))
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(document, dict):
        return None
    median = document.get("median_pdf_sample")
    median = median.get("kwargs") if isinstance(median, dict) else None
    median = median if isinstance(median, dict) else {}
    sigma = document.get("values_at_sigma_3")
    sigma = sigma if isinstance(sigma, dict) else {}
    names = list(median) + [name for name in sigma if name not in median]

    scalars = []
    if isinstance(document.get("log_evidence"), (int, float)):
        scalars.append(("log evidence", _number(document["log_evidence"])))
    best = document.get("max_log_likelihood_sample")
    if isinstance(best, dict) and isinstance(best.get("log_likelihood"), (int, float)):
        scalars.append(("max log likelihood", _number(best["log_likelihood"])))
    if not names and not scalars:
        return None

    parts = [fields(scalars)] if scalars else []
    if len(names) > max_parameters:
        parts.append(
            f'<p class="muted">{len(names)} parameters — see '
            f"{link(results_href, 'model.results')}</p>"
        )
        return "".join(parts)
    drop = _common_prefix([str(name) for name in names])
    rows = []
    for name in names:
        short = ".".join(str(name).split(".")[drop:])
        bounds = sigma.get(name)
        if isinstance(bounds, list) and len(bounds) == 2:
            bounds = f"[{_number(bounds[0])}, {_number(bounds[1])}]"
        else:
            bounds = _number(bounds)
        rows.append(
            f'<tr><td><code title="{escape(name)}">{escape(short)}</code></td>'
            f'<td class="num">{_number(median.get(name))}</td>'
            f'<td class="num">{bounds}</td></tr>'
        )
    if rows:
        parts.append(
            '<div class="scroll"><table class="sigma"><thead><tr><th>parameter</th>'
            "<th>median</th><th>3σ range</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>"
        )
    return "".join(parts)


def gallery(rows: Iterable[Tuple[Optional[str], str, Optional[str], str]]) -> str:
    """
    One row per object: ``(image src or None, caption HTML, link href or None, side
    HTML)``, the image large on the left and the side HTML on the right.
    """
    items = []
    for src, caption, href, side in rows:
        if src:
            image = f'<img src="{escape(src)}" alt="" loading="lazy">'
        else:
            image = '<div class="empty muted">no image</div>'
        if href:
            image = f'<a href="{escape(href)}">{image}</a>'
        items.append(
            f'<div class="row"><figure><figcaption>{caption}</figcaption>{image}'
            f"</figure><div>{side}</div></div>"
        )
    if not items:
        return '<p class="muted">None.</p>'
    return f'<div class="gallery">{"".join(items)}</div>'
