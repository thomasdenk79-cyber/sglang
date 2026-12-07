import os
import pathlib
import re

try:
    from sglang._version import __version__, __version_tuple__
except ImportError:
    try:
        import importlib.metadata

        __version__ = importlib.metadata.version("sglang")
        __version_tuple__ = tuple(__version__.split("."))
    except Exception:
        try:
            from setuptools_scm import get_version

            # point to the directory containing pyproject.toml.
            project_root = pathlib.Path(__file__).parent.parent.parent
            __version__ = get_version(
                root=str(project_root), fallback_version="0.0.0.dev0"
            )
            __version_tuple__ = tuple(__version__.split("."))
        except Exception:
            # Fallback for development without build
            __version__ = "0.0.0.dev0"
            __version_tuple__ = (0, 0, 0, "dev0")


def _git_head(root: pathlib.Path):
    """Read HEAD of a (possibly worktree) checkout without running git."""
    try:
        git = root / ".git"
        if git.is_file():
            line = git.read_text().strip()
            if not line.startswith("gitdir:"):
                return None
            git = (root / line[len("gitdir:") :].strip()).resolve()
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head
        ref = head[len("ref:") :].strip()
        common = git / "commondir"
        common_dir = (git / common.read_text().strip()) if common.is_file() else git
        for base in (git, common_dir):
            if (base / ref).is_file():
                return (base / ref).read_text().strip()
        packed = common_dir / "packed-refs"
        if packed.is_file():
            for row in packed.read_text().splitlines():
                if row.endswith(" " + ref):
                    return row.split(" ", 1)[0]
    except OSError:
        pass
    return None


def _engine_sha():
    # The launcher knows the exact mounted tree; the build-time _version.py
    # is only regenerated when extensions are rebuilt and goes stale.
    sha = os.environ.get("SGLANG_ENGINE_SHA") or _git_head(
        pathlib.Path(__file__).resolve().parent.parent.parent
    )
    if sha and re.fullmatch(r"[0-9a-f]{7,40}", sha):
        return sha[:12]
    return None


_sha = _engine_sha()
if _sha is not None:
    __version__ = f"{__version__.split('+', 1)[0]}+speedy.{_sha}"
    __version_tuple__ = tuple(__version__.split("."))
