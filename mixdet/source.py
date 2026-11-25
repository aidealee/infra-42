"""Prepare two exact Git trees; keep local edits intact on repeated setup."""
import os
import subprocess
import tempfile
from pathlib import Path

from .profiles import LOCK, PATCH, UPSTREAM_SHA, engine_root


def git(path, *args, env=None, output=True):
    result = subprocess.run(["git", "-c", "core.longpaths=true", "-C", str(path), *map(str, args)],
                            check=True, env=env, stdout=subprocess.PIPE if output else None)
    return result.stdout.decode("utf-8").strip() if output else None


def expected_tree(src):
    # Materialize only the Git index for the expected patched tree, independently
    # of the worktree being checked. This includes newly added patch files.
    with tempfile.TemporaryDirectory() as temp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(temp) / "index")}
        git(src, "read-tree", UPSTREAM_SHA, env=env)
        git(src, "apply", "--cached", "--whitespace=nowarn", PATCH, env=env)
        return git(src, "write-tree", env=env)


def verify_tree(kind, src):
    if kind not in ("upstream", "project"):
        raise ValueError(f"Unknown engine {kind}")
    if git(src, "rev-parse", "HEAD") != UPSTREAM_SHA:
        raise ValueError(f"{kind}: expected {UPSTREAM_SHA} in {src}")
    if git(src, "diff", "--name-only"):
        raise ValueError(f"{kind}: local edits in {src}; use a clean preparation directory")
    extra = git(src, "ls-files", "--others", "--exclude-standard", "--", "python/sglang")
    if extra:
        raise ValueError(f"{kind}: untracked runtime sources in {src}: {extra}")
    wanted = expected_tree(src) if kind == "project" else git(src, "rev-parse", "HEAD^{tree}")
    if git(src, "write-tree") != wanted:
        raise ValueError(f"{kind}: staged tree differs from pinned sources in {src}")
    return wanted


def prepare(engines, source=None):
    root = engine_root()
    root.mkdir(parents=True, exist_ok=True)
    for kind in engines:
        if kind not in ("upstream", "project"):
            raise ValueError(f"Unknown engine {kind}")
        dest = root / kind
        if not (dest / ".git").is_dir():
            if dest.exists() and any(dest.iterdir()):
                raise ValueError(f"Preparation directory is occupied: {dest}")
            dest.mkdir(exist_ok=True)
            git(dest, "init", "-q")
            git(dest, "config", "core.autocrlf", "false")
            git(dest, "config", "core.longpaths", "true")
        if subprocess.run(["git", "-C", str(dest), "rev-parse", "--verify", "--quiet", "HEAD"],
                          stdout=subprocess.DEVNULL).returncode:
            local = root / "upstream"
            origin = source or (str(local) if kind == "project" and (local / ".git").is_dir()
                                 else LOCK["repository"])
            git(dest, "fetch", "--no-tags", "--depth=1", origin, UPSTREAM_SHA, output=False)
            git(dest, "checkout", "-q", "--detach", UPSTREAM_SHA)
        if kind == "project" and git(dest, "rev-parse", "HEAD") == UPSTREAM_SHA:
            marker = dest / ".git" / "infra42-applied-tree"
            current = git(dest, "write-tree")
            base = git(dest, "rev-parse", "HEAD^{tree}")
            if current == base:
                git(dest, "apply", "--check", "--index", "--whitespace=nowarn", PATCH)
                git(dest, "apply", "--index", "--whitespace=nowarn", PATCH)
            elif marker.is_file() and marker.read_text().strip() == current:
                wanted = expected_tree(dest)
                if wanted != current:
                    if git(dest, "diff", "--name-only"):
                        raise ValueError(f"Uncommitted engine edits in {dest}")
                    # Change only files previously managed by this patch.
                    diff = subprocess.check_output(["git", "-C", str(dest), "diff",
                                                    "--full-index", "--binary", current, wanted])
                    subprocess.run(["git", "-C", str(dest), "apply", "--index",
                                    "--whitespace=nowarn", "-"], input=diff, check=True)
        tree = verify_tree(kind, dest)
        if kind == "project":
            marker.write_text(tree + "\n", encoding="ascii")
        print(f"{kind} {UPSTREAM_SHA} tree={tree} {dest}")
