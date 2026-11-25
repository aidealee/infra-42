"""CLI for both CPU acceptance and the four-H100 experiment host."""
import argparse
import json
import sys
import subprocess
import time
from datetime import datetime, timezone

from . import engine
from .profiles import ROOT, MODELS, MODES, PROFILE
from .source import prepare


def serve(args):
    if args.dry_run:
        spec = engine.launch_spec(args.model, args.mode, args.profile, port=args.port,
                                  group_size=args.group_size, window_size=args.window_size)
        print(json.dumps(spec, indent=2, ensure_ascii=False))
        return
    run = ROOT / "runs/gpu" / ("serve-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    with engine.running_server(args.model, args.mode, args.profile, run, port=args.port,
                               group_size=args.group_size, window_size=args.window_size) as url:
        print(f"{url}/generate  {run}", flush=True)
        try:
            while True:
                time.sleep(15)
                engine.fetch_info(url)
        except KeyboardInterrupt:
            return


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["check"]:
        from .check import main as run_checks
        return run_checks(argv[1:])
    p = argparse.ArgumentParser(prog="python -m mixdet")
    sub = p.add_subparsers(dest="command", required=True)
    src = sub.add_parser("prepare", help="Prepare the pinned upstream and patched project trees")
    src.add_argument("--engines", default="upstream,project")
    src.add_argument("--source", help="Use a local Git mirror containing the fixed commit")
    src.set_defaults(func=lambda a: prepare(a.engines.split(","), a.source))
    sub.add_parser("check", help="Run no-GPU acceptance tests")
    for name in ("serve", "gpu-prepare"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--model", required=True, choices=MODELS)
        cmd.add_argument("--profile", choices=[PROFILE], default=PROFILE)
        if name == "serve":
            cmd.add_argument("--mode", choices=MODES, default="ready-only")
            cmd.add_argument("--port", type=int, default=30000)
            cmd.add_argument("--window-size", type=int, default=64)
            cmd.add_argument("--group-size", type=int, default=8)
            cmd.add_argument("--dry-run", action="store_true")
            cmd.set_defaults(func=serve)
        else:
            cmd.set_defaults(func=lambda a: engine.gpu_prepare(a.model, a.profile))
    from .experiments import register_experiments
    register_experiments(sub)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
