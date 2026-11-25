"""Build the pinned GPU runtimes, launch native SGLang, and own its process tree."""
import contextlib
import csv
import hashlib
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import time
import venv
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from .profiles import (ROOT, MODES, PROFILE, UPSTREAM_SHA, engine_root, load_profile,
                       model_path, patch_digest, write_json)
from .source import verify_tree

CACHE = ROOT / ".cache"
COLLECTIVES = {"NCCL_ALGO": "allreduce:tree", "NCCL_PROTO": "Simple",
               "NCCL_MIN_NCHANNELS": "1", "NCCL_MAX_NCHANNELS": "1"}


def kind_for(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown serving mode {mode}")
    return "project" if mode in ("ready-only", "upstream-fill") else "upstream"


def runtime_python(kind):
    return CACHE / "venvs" / kind / "bin" / "python"


def settings_for(model, mode, profile, window_size, group_size, profile_verification):
    if window_size < 1 or group_size < 1:
        raise ValueError("Window and group size must be positive")
    options = dict(load_profile(model, profile)["settings"])
    options.update(enable_llm42=0, enable_deterministic_inference=0)
    if mode == "global":
        options["enable_deterministic_inference"] = 2
    if mode in ("upstream-dvr", "upstream-fill", "ready-only"):
        options.update(enable_llm42=3, llm42_window_size=window_size,
                       llm42_verify_batch_size=group_size, llm42_skip_mismatch=100)
    if kind_for(mode) == "project":
        options["llm42_group_policy"] = mode
    if profile_verification:
        if kind_for(mode) != "project":
            raise ValueError("CUDA verification timing requires the project worker")
        options["llm42_profile_verification"] = True
    return options


def launch_spec(model, mode, profile=PROFILE, *, port=30000, window_size=64, group_size=8,
                profile_verification=False):
    kind = kind_for(mode)
    options = settings_for(model, mode, profile, window_size, group_size, profile_verification)
    argv = [str(runtime_python(kind)), "-m", "sglang.launch_server", "--model-path",
            str(model_path(model)), "--host", "127.0.0.1", "--port", str(port)]
    for key, val in options.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(val, bool):
            if val:
                argv.append(flag)
        else:
            argv.extend([flag, str(val)])
    src = engine_root() / kind
    env = {**COLLECTIVES, "CUDA_VISIBLE_DEVICES": "0,1,2,3", "PYTHONPATH": str(src / "python"),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONNOUSERSITE": "1"}
    return dict(model=model, mode=mode, profile=profile, engine=kind, cwd=str(src),
                revision=load_profile(model)["revision"], upstream_commit=UPSTREAM_SHA,
                settings=options, argv=argv, env=env)


def hash_snapshot(model):
    spec = load_profile(model)
    directory = model_path(model)
    for name, item in spec["files"].items():
        file = directory / name
        if not file.is_file() or file.stat().st_size != item["bytes"]:
            raise ValueError(f"Missing or wrong-size snapshot file: {file}")
        if "sha256" in item:
            digest, expected = hashlib.sha256(), item["sha256"]
        else:
            digest, expected = hashlib.sha1(), item["git_blob_sha1"]
            digest.update(f"blob {item['bytes']}\0".encode())
        with file.open("rb") as fp:
            for block in iter(lambda: fp.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if cfg["architectures"] != [spec["architecture"]] or any(
            cfg[key] != spec[field] for key, field in (("num_attention_heads", "query_heads"),
                                                        ("num_key_value_heads", "kv_heads"))):
        raise ValueError(f"Unsupported architecture or attention head layout: {model}")
    return {n: [(directory / n).stat().st_size, (directory / n).stat().st_mtime_ns]
            for n in spec["files"]}


def command_output(argv, **kwargs):
    return subprocess.check_output(argv, text=True, **kwargs).strip()


def inspect_gpus():
    if sys.platform != "linux":
        raise RuntimeError("GPU serving requires the Linux CUDA container")
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    if visible != "0,1,2,3":
        raise ValueError(f"Four-GPU profile requires CUDA_VISIBLE_DEVICES=0,1,2,3, got {visible!r}")
    fields = ["index", "uuid", "name", "memory.total", "driver_version"]
    raw = command_output(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                          "--format=csv,noheader,nounits"])
    devices = [dict(zip(fields, map(str.strip, row))) for row in csv.reader(raw.splitlines())]
    if (len(devices) != 4 or {g["index"] for g in devices} != {"0","1","2","3"}
            or any("H100" not in g["name"] for g in devices)):
        raise RuntimeError(f"Expected four H100 GPUs, received {devices}")
    return dict(devices=devices, topology=command_output(["nvidia-smi", "topo", "-m"]))


def env_for_build(kind):
    root = runtime_python(kind).parent.parent
    return {**os.environ, "VIRTUAL_ENV": str(root),
            "PATH": str(root / "bin") + os.pathsep + os.environ["PATH"],
            "PYTHONPATH": str(engine_root() / kind / "python"), "PYTHONNOUSERSITE": "1"}


def build_runtime(kind, image_digest):
    src, py = engine_root() / kind, runtime_python(kind)
    tree = verify_tree(kind, src)
    key = dict(tree=tree, image_digest=image_digest, base_python=sys.version, root=str(src))
    marker = py.parent.parent / "infra42-build.json"
    if not (marker.is_file() and json.loads(marker.read_text()) == key and py.is_file()):
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(py.parent.parent)
        subprocess.run(["bash", "build_all.sh"], cwd=src, env=env_for_build(kind), check=True)
    # Verify the installed native extensions even after a cached build.
    probe = """import importlib.metadata as m, json, torch, sglang
from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
print(json.dumps(dict(source=sglang.__file__, cuda=torch.version.cuda,
    nccl=torch.cuda.nccl.version(), devices=torch.cuda.device_count(),
    packages={k:m.version(k) for k in ('sglang','sgl-kernel','torch','transformers','flashinfer-python')})))"""
    out = command_output([str(py), "-c", probe], cwd=src, env=env_for_build(kind))
    info = json.loads(out.splitlines()[-1])
    if not Path(info["source"]).resolve().is_relative_to((src / "python").resolve()) or info["devices"] != 4:
        raise RuntimeError(f"Wrong runtime import path or GPU count: {info}")
    for name, version in {"torch":"2.9.1","sgl-kernel":"0.3.21","transformers":"4.57.1",
                          "flashinfer-python":"0.6.3"}.items():
        if info["packages"][name].split("+")[0] != version:
            raise RuntimeError(f"{kind}: expected {name}=={version}, got {info['packages'][name]}")
    write_json(marker, key)
    return {**info, "tree": tree, "executable": str(py)}


def gpu_prepare(model, profile):
    spec = load_profile(model, profile)
    hardware = inspect_gpus()
    image = os.environ.get("MIXDET_IMAGE_DIGEST", "")
    import re
    if not re.fullmatch(r"(?:[^\s@]+@)?sha256:[0-9a-f]{64}", image):
        raise ValueError("Set MIXDET_IMAGE_DIGEST to the container's pulled RepoDigest (see reproduce/README.md)")
    file_stats = hash_snapshot(model)
    engines = {kind: build_runtime(kind, image) for kind in ("upstream", "project")}
    receipt = dict(model=model, revision=spec["revision"], profile=profile,
                   hardware=hardware, image_digest=image, upstream_commit=UPSTREAM_SHA,
                   patch_sha256=patch_digest(), engines=engines, snapshot=str(model_path(model)),
                   snapshot_stat=file_stats, platform=platform.platform())
    target = receipt_path(model,profile)
    write_json(target, receipt)
    print(target)


def receipt_path(model, profile):
    return CACHE / "gpu" / f"{profile}-{model}.json"


def check_runtime(launch):
    model, profile, kind = launch["model"], launch["profile"], launch["engine"]
    target = receipt_path(model, profile)
    if not target.is_file():
        raise RuntimeError("Run gpu-prepare for this model before serving")
    rec = json.loads(target.read_text())
    if (rec["revision"] != launch["revision"] or rec["patch_sha256"] != patch_digest()
            or rec["hardware"] != inspect_gpus() or rec["engines"][kind]["tree"] != verify_tree(kind, Path(launch["cwd"]))
            or rec["image_digest"] != os.getenv("MIXDET_IMAGE_DIGEST") or rec["snapshot"] != str(model_path(model))):
        raise RuntimeError("Runtime, model or topology changed. Run gpu-prepare again.")
    for n, (size, mtime) in rec["snapshot_stat"].items():
        st = (model_path(model) / n).stat()
        if (st.st_size, st.st_mtime_ns) != (size, mtime):
            raise RuntimeError(f"Snapshot file changed after gpu-prepare: {n}")
    return rec


def fetch_info(url):
    with urlopen(url + "/server_info", timeout=5) as res:
        return json.load(res)


def check_info(info, spec):
    for name, value in spec["settings"].items():
        actual = info.get(name)
        if name == "kv_cache_dtype" and actual == "bfloat16":
            actual = "bf16"
        if actual != value:
            raise RuntimeError(f"Effective setting {name}: {actual!r}, requested {value!r}")
    if Path(info["model_path"]).resolve() != model_path(spec["model"]):
        raise RuntimeError("Unexpected model in server_info")


def stop_group(process):
    # Workers share this new process group; the launcher may exit first.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


@contextlib.contextmanager
def running_server(model, mode, profile, run_dir, *, window_size=64, group_size=8,
                   profile_verification=False, audit_kv=False, cumulative=False, port=None):
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port or 0))
        port = sock.getsockname()[1]
    spec = launch_spec(model, mode, profile, port=port, window_size=window_size,
                       group_size=group_size, profile_verification=profile_verification)
    if cumulative:
        spec["settings"]["stream_output"] = False
        spec["argv"].remove("--stream-output")
    if audit_kv:
        if kind_for(mode) != "project":
            raise ValueError("KV audit requires the project worker")
        directory = run_dir / "kv-audit"
        directory.mkdir(exist_ok=False)
        spec["argv"].extend(["--llm42-audit-kv-dir", str(directory)])
        spec["settings"]["llm42_audit_kv_dir"] = str(directory)
    rec = check_runtime(spec)
    spec["patch_sha256"] = rec["patch_sha256"]
    spec["image_digest"] = rec["image_digest"]
    env = {**env_for_build(spec["engine"]), **spec["env"]}
    for name in ("NCCL_MAX_CTAS", "NCCL_MIN_CTAS"):
        if name in env and env[name] != "1":
            raise ValueError(f"Conflicting collective setting: {name}")
    if profile_verification:
        env["NCCL_DEBUG"] = "INFO"
        env["NCCL_DEBUG_SUBSYS"] = "INIT,GRAPH,COLL,TUNING"
        spec["env"].update({k: env[k] for k in ("NCCL_DEBUG", "NCCL_DEBUG_SUBSYS")})
    write_json(run_dir / "server-launch.json", spec)
    url = f"http://127.0.0.1:{port}"
    with (run_dir / "server.log").open("wb") as log:
        proc = subprocess.Popen(spec["argv"], env=env, cwd=spec["cwd"], stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + float(os.getenv("MIXDET_START_TIMEOUT", "1800"))
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited with {proc.returncode}; see {log.name}")
                try:
                    # /server_info is available while upstream is still warming up.
                    # /health returns 503 until the scheduler transitions to Up.
                    with urlopen(url + "/health", timeout=10) as response:
                        response.read()
                    info = fetch_info(url)
                    break
                except (URLError, TimeoutError, ConnectionError):
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Server did not become ready; see {log.name}")
                    time.sleep(1)
            check_info(info, spec)
            allowed = set(spec["settings"]) | {"version","model_path","served_model_name","port",
                                               "max_total_num_tokens","mem_fraction_static"}
            write_json(run_dir / "server-info.json", {k:v for k,v in info.items() if k in allowed})
            yield url
        finally:
            stop_group(proc)
