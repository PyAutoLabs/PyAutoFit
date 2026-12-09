"""
``python -m autofit.export``: package, verify and compare from the shell.

    python -m autofit.export package LIBRARY DIST [--cap-gb 10 | --n-parts 5] [--title T]
        [--repo PATH ...] [--replan]
    python -m autofit.export verify DIST
    python -m autofit.export site INDEX_DIR SITE [--library library.yaml] [--title T]
        [--hook package.module:attribute] [--force] [--findings DIR] [--project-root DIR]
    python -m autofit.export publish ROOT [ROOT ...] --index-dir D --site S
        [--library library.yaml] [--hook package.module:attribute] [--title T]
        [--findings DIR] [--project-root DIR]
        [--upload "CMD {site} ..."] [--timeout SECONDS]
    python -m autofit.export compare A.csv B.csv [--key id] [--exact col,...]
        [--gate col,...] [--threshold 3] [--floor 0] [--rel-floor 0] [--report parity.md]

``verify`` and ``compare`` exit 0 when the package is whole / the tables agree, 1
when they do not, and 2 on an error. ``package`` and ``site`` exit 0, or 2 on an
error; ``site`` reads an existing results index (``python -m autofit.results index``)
and never updates it. ``--findings`` puts a project's findings on the site's timeline
(``--project-root``: where their figure paths resolve; default the folder holding
their ``wiki/``). ``publish`` updates the index of the ROOTs, rebuilds the site,
runs the upload command (no shell; ``{site}`` and ``{index}`` substituted) and writes
``<site>.publish.json`` / ``<site>.publish.jsonl`` beside the site: it exits 0 when all of that
worked, 1 when the upload failed or timed out, and 2 on any other error.
"""
import argparse
import sys


def _list(value):
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def command_package(arguments) -> int:
    from autofit.export.package import package

    try:
        report = package(
            arguments.library,
            arguments.dist,
            cap_gb=arguments.cap_gb,
            n_parts=arguments.n_parts,
            title=arguments.title,
            repos=arguments.repo or (),
            replan=arguments.replan,
        )
    except Exception as exception:
        print(f"package failed: {type(exception).__name__}: {exception}", file=sys.stderr)
        return 2
    print(report)
    return 0


def command_verify(arguments) -> int:
    from autofit.export.verify import verify

    try:
        report = verify(arguments.dist)
    except Exception as exception:
        print(f"verify failed: {type(exception).__name__}: {exception}", file=sys.stderr)
        return 2
    print(report)
    return 0 if report.ok else 1


def command_compare(arguments) -> int:
    from autofit.export.parity import compare

    try:
        report = compare(
            arguments.a,
            arguments.b,
            key=_list(arguments.key),
            exact=_list(arguments.exact),
            gate=_list(arguments.gate),
            threshold=arguments.threshold,
            floor=arguments.floor,
            rel_floor=arguments.rel_floor,
        )
        markdown = report.to_markdown()
        if arguments.report:
            with open(arguments.report, "w") as f:
                f.write(markdown)
    except Exception as exception:
        print(f"compare failed: {type(exception).__name__}: {exception}", file=sys.stderr)
        return 2
    print(markdown)
    return 0 if report.passed else 1


def command_site(arguments) -> int:
    from autofit.export.site import site

    try:
        report = site(
            arguments.index_dir,
            arguments.site,
            library=arguments.library,
            title=arguments.title,
            hook=arguments.hook,
            force=arguments.force,
            findings=arguments.findings,
            project_root=arguments.project_root,
        )
    except Exception as exception:
        print(f"site failed: {type(exception).__name__}: {exception}", file=sys.stderr)
        return 2
    print(report)
    return 0


def command_publish(arguments) -> int:
    from autofit.export.publish import exit_code, publish

    try:
        report = publish(
            arguments.roots,
            arguments.index_dir,
            arguments.site,
            library=arguments.library,
            hook=arguments.hook,
            title=arguments.title,
            upload=arguments.upload,
            timeout_s=arguments.timeout,
            findings=arguments.findings,
            project_root=arguments.project_root,
        )
    except Exception as exception:
        print(f"publish failed: {type(exception).__name__}: {exception}", file=sys.stderr)
        return 2
    code = exit_code(report)
    print(report, file=sys.stderr if code else sys.stdout)
    return code


def _findings_arguments(parser):
    parser.add_argument(
        "--findings", default=None, help="A folder of finding files for the timeline."
    )
    parser.add_argument(
        "--project-root",
        default=None,
        help="Where findings' figure paths resolve (default: the folder holding wiki/).",
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m autofit.export",
        description="Package, verify, compare and publish PyAutoFit results libraries.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    package = commands.add_parser("package", help="Package a library folder.")
    package.add_argument("library")
    package.add_argument("dist")
    size = package.add_mutually_exclusive_group()
    size.add_argument("--cap-gb", type=float, default=None)
    size.add_argument("--n-parts", type=int, default=None)
    package.add_argument("--title", default=None)
    package.add_argument("--repo", action="append", help="A git checkout to record.")
    package.add_argument("--replan", action="store_true")
    package.set_defaults(function=command_package)

    verify = commands.add_parser("verify", help="Check a package is whole.")
    verify.add_argument("dist")
    verify.set_defaults(function=command_verify)

    compare = commands.add_parser("compare", help="Diff two results tables.")
    compare.add_argument("a", help="The table under test.")
    compare.add_argument("b", help="The reference table.")
    compare.add_argument("--key", default="id", help="Comma-separated key columns.")
    compare.add_argument("--exact", default="", help="Columns that must be equal.")
    compare.add_argument("--gate", default="", help="Value columns that gate.")
    compare.add_argument("--threshold", type=float, default=3.0)
    compare.add_argument("--floor", type=float, default=0.0)
    compare.add_argument("--rel-floor", type=float, default=0.0)
    compare.add_argument("--report", default=None, help="Write the markdown here.")
    compare.set_defaults(function=command_compare)

    site = commands.add_parser("site", help="Build a static HTML site of a results index.")
    site.add_argument("index_dir", help="A results index folder (records/ + index.json).")
    site.add_argument("site", help="The folder the site is written to.")
    site.add_argument("--library", default=None, help="A library.yaml to check against.")
    site.add_argument("--title", default=None)
    site.add_argument("--hook", default=None, help="A SiteHook as package.module:attribute.")
    site.add_argument("--force", action="store_true", help="Rewrite every result.")
    _findings_arguments(site)
    site.set_defaults(function=command_site)

    publish = commands.add_parser(
        "publish", help="Update the index, rebuild the site and run an upload command."
    )
    publish.add_argument("roots", nargs="+", help="Folders holding results (output/).")
    publish.add_argument("--index-dir", required=True, help="The results index folder.")
    publish.add_argument("--site", required=True, help="The folder the site is written to.")
    publish.add_argument("--library", default=None, help="A library.yaml to check against.")
    publish.add_argument("--hook", default=None, help="A SiteHook as package.module:attribute.")
    publish.add_argument("--title", default=None)
    _findings_arguments(publish)
    publish.add_argument(
        "--upload", default=None, help="Upload command; {site} and {index} are substituted."
    )
    publish.add_argument("--timeout", type=float, default=3600, help="Upload timeout (s).")
    publish.set_defaults(function=command_publish)

    arguments = parser.parse_args(argv)
    return arguments.function(arguments)


if __name__ == "__main__":
    sys.exit(main())
