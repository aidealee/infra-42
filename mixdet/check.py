"""Run the offline release checks against a prepared, pinned engine pair."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


def _bash():
    # Git for Windows installs bash alongside cmd/git.exe; that bash is
    # usually absent from PATH. Prefer it over the Windows WSL launcher.
    if os.name == "nt" and (git := shutil.which("git")):
        for directory in Path(git).resolve().parents:
            candidate = directory / "bin/bash.exe"
            if candidate.is_file():
                return str(candidate)
    return shutil.which("bash")


def _syntax(project):
    changed = subprocess.check_output(
        ["git", "-C", str(project), "diff", "--name-only", "-z", "HEAD"],
    ).decode().split("\0")
    sources = sorted((ROOT / "mixdet").rglob("*.py"))
    sources += sorted((ROOT / "tests").rglob("*.py"))
    sources += [project / name for name in changed if name.endswith(".py") and (project / name).is_file()]
    for path in sources:
        compile(path.read_bytes(), str(path), "exec")
    print(f"Compiled {len(sources)} Python sources, including changed engine modules.")
    scripts = [
        *sorted((ROOT / "scripts").rglob("*.sh")),
        *sorted((ROOT / "reproduce").rglob("*.sh")),
    ]
    if scripts:
        bash = _bash()
        if not bash:
            raise RuntimeError("Shell syntax checks require bash (Git Bash works on Windows).")
        for script in scripts:
            subprocess.run([bash, "-n", script.as_posix()], check=True)
    print(f"Checked shell syntax for {len(scripts)} project scripts.")


def main(argv=None):
    from .source import verify_tree
    from .profiles import engine_root

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", required=True)
    parser.add_argument("--upstream", type=Path, default=engine_root() / "upstream")
    parser.add_argument("--project", type=Path, default=engine_root() / "project")
    args = parser.parse_args(argv)
    upstream, project = args.upstream.resolve(), args.project.resolve()
    if upstream == project:
        parser.error("The upstream and project source trees must be distinct.")
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        MIXDET_UPSTREAM_SRC=str(upstream),
        MIXDET_PROJECT_SRC=str(project),
    )
    for kind, source in (("upstream", upstream), ("project", project)):
        verify_tree(kind, source)
        print(f"{kind}: {source}", flush=True)
    _syntax(project)
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and result.testsRun else 1
