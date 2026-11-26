"""Build the pinned GPU runtimes, launch native SGLang, and own its process tree."""
import contextlib
import csv
import hashlib
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import time
import venv
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from .capacity import capacity_evidence, sample_memory
from .profiles import (ROOT, MODES, QWEN_PROFILE, UPSTREAM_SHA, engine_root, load_profile,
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


def settings_for(model, mode, profile, window_size, group_size, profile_verification, admission=None):
    profile_spec = load_profile(model, profile)
    tp8 = profile_spec["profile"] == QWEN_PROFILE
    if window_size is None:
        window_size = 32 if tp8 else 64
    if window_size < 1 or group_size < 1:
        raise ValueError("Window and group size must be positive")
    options = dict(profile_spec["settings"])
    if admission is not None:
        if not tp8 or admission not in (8, 16):
            raise ValueError("Admission override is defined only for TP8 (8 or 16)")
        options.update(max_running_requests=admission + 16, pp_max_micro_batch_size=admission,
                       cuda_graph_max_bs=admission)
    if tp8 and group_size > options["max_running_requests"] - options["pp_max_micro_batch_size"]:
        raise ValueError("Verification group exceeds the spare physical request rows")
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


def launch_spec(model, mode, profile=None, *, port=30000, window_size=None, group_size=8,
                profile_verification=False, admission=None):
    kind = kind_for(mode)
    spec = load_profile(model, profile)
    profile = spec["profile"]
    options = settings_for(model, mode, profile, window_size, group_size, profile_verification, admission)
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
    env = {**COLLECTIVES, "CUDA_VISIBLE_DEVICES": visible_devices(options["tp_size"]),
           "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONPATH": str(src / "python"),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONNOUSERSITE": "1"}
    if profile == QWEN_PROFILE:
        env["SGLANG_ENABLE_ALLREDUCE_FUSION"] = "0"
    return dict(model=model, mode=mode, profile=profile, engine=kind, cwd=str(src),
                revision=spec["revision"], upstream_commit=UPSTREAM_SHA,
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
    if spec["profile"] == QWEN_PROFILE:
        check_qwen_snapshot(directory, spec, cfg)
    return {n: [(directory / n).stat().st_size, (directory / n).stat().st_mtime_ns]
            for n in spec["files"]}


def check_qwen_snapshot(directory, spec, cfg):
    index = json.loads((directory / "model.safetensors.index.json").read_bytes())
    locked = {name for name in spec["files"] if name.endswith(".safetensors")}
    if (len(locked) != 118 or set(index["weight_map"].values()) != locked
            or index["metadata"]["total_size"] != spec["weight_bytes"]):
        raise ValueError("Qwen weight index does not match the 118 locked shards")
    for key, field in (("head_dim", "head_dim"), ("num_hidden_layers", "layers"),
                       ("num_experts", "experts"), ("num_experts_per_tok", "experts_per_token"),
                       ("moe_intermediate_size", "expert_intermediate_size"), ("eos_token_id", "eos_token_id")):
        if cfg[key] != spec[field]:
            raise ValueError(f"Unexpected Qwen config value: {key}")
    generation = json.loads((directory / "generation_config.json").read_bytes())
    if cfg["torch_dtype"] != "bfloat16" or generation["eos_token_id"] != spec["generation_eos_ids"]:
        raise ValueError("Unexpected Qwen precision or generation EOS IDs")
    check_snapshot_files(directory, spec)


def check_snapshot_files(directory, spec):
    # HF tokenizers can load additional or external templates in preference to
    # tokenizer_config.json. Only the published non-runtime extras are allowed.
    allowed = set(spec["files"]) | {"README.md", "LICENSE", "config_1m.json", ".gitattributes", ".cache", ".git"}
    extra = {entry.name for entry in directory.iterdir()} - allowed
    if extra:
        raise ValueError(f"Unpinned files in the Qwen snapshot: {sorted(extra)}")


def command_output(argv, **kwargs):
    return subprocess.check_output(argv, text=True, **kwargs).strip()


def visible_devices(count):
    return ",".join(map(str, range(count)))


def validate_hardware(devices, topology, count):
    indices = {str(i) for i in range(count)}
    if (len(devices) != count or {gpu["index"] for gpu in devices} != indices
            or len({gpu["uuid"] for gpu in devices}) != count
            or any("H100" not in gpu["name"] for gpu in devices)):
        raise RuntimeError(f"Expected {count} distinct H100 GPUs, received {devices}")
    if count == 8:
        if any(not 79000 <= int(gpu["memory.total"]) <= 83000 for gpu in devices):
            raise RuntimeError("TP8 requires the 80 GB H100 SKU on every GPU")
        labels = ["GPU" + str(i) for i in range(count)]
        matrix = {}
        for line in topology.splitlines():
            fields = line.split()
            if fields[:count] == labels:
                continue
            if fields and fields[0] in labels and len(fields) >= count + 1:
                matrix[fields[0]] = fields[1:count + 1]
        if set(matrix) != set(labels) or any(
                (cell != "X" if i == j else not re.fullmatch(r"NV[1-9][0-9]*", cell))
                for i, label in enumerate(labels) for j, cell in enumerate(matrix[label])):
            raise RuntimeError("The TP8 node requires NVLink paths between all 28 GPU pairs (nvidia-smi topo -m)")
    return dict(devices=sorted(devices, key=lambda gpu: int(gpu["index"])), topology=topology)


def inspect_gpus(count):
    if sys.platform != "linux":
        raise RuntimeError("GPU serving requires the Linux CUDA container")
    required = visible_devices(count)
    visible = os.getenv("CUDA_VISIBLE_DEVICES", required)
    if visible != required:
        raise ValueError(f"Profile requires CUDA_VISIBLE_DEVICES={required}, got {visible!r}")
    fields = ["index", "uuid", "pci.bus_id", "name", "memory.total", "driver_version"]
    raw = command_output(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                          "--format=csv,noheader,nounits"])
    devices = [dict(zip(fields, map(str.strip, row))) for row in csv.reader(raw.splitlines())]
    return validate_hardware(devices, command_output(["nvidia-smi", "topo", "-m"]), count)


def env_for_build(kind):
    root = runtime_python(kind).parent.parent
    return {**os.environ, "VIRTUAL_ENV": str(root),
            "PATH": str(root / "bin") + os.pathsep + os.environ["PATH"],
            "PYTHONPATH": str(engine_root() / kind / "python"), "PYTHONNOUSERSITE": "1"}


def build_runtime(kind, image_digest, hardware, spec):
    src, py = engine_root() / kind, runtime_python(kind)
    tree = verify_tree(kind, src)
    key = dict(tree=tree, image_digest=image_digest, base_python=sys.version, root=str(src))
    marker = py.parent.parent / "infra42-build.json"
    if not (marker.is_file() and json.loads(marker.read_text()) == key and py.is_file()):
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(py.parent.parent)
        subprocess.run(["bash", "build_all.sh"], cwd=src, env=env_for_build(kind), check=True)
    # Verify the installed native extensions even after a cached build.
    probe = """import ctypes as c, importlib.metadata as m, json, sys, torch, sglang, uuid
from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
driver = c.CDLL("libcuda.so.1")
def checked(result):
    if result:
        raise RuntimeError(f"CUDA driver error {result} while mapping rank to UUID")
checked(driver.cuInit(0))
mapping = []
for rank in range(torch.cuda.device_count()):
    device = c.c_int()
    raw = (c.c_ubyte * 16)()
    checked(driver.cuDeviceGet(c.byref(device), rank))
    checked(driver.cuDeviceGetUuid_v2(c.byref(raw), device))
    prop = torch.cuda.get_device_properties(rank)
    mapping.append(dict(rank=rank, uuid="GPU-" + str(uuid.UUID(bytes=bytes(raw))),
                        name=prop.name, total_bytes=prop.total_memory,
                        compute_capability=[prop.major, prop.minor]))
layout = {}
if len(sys.argv) > 1:
    from sglang.srt.configs.model_config import ModelConfig
    cfg = ModelConfig(sys.argv[1], dtype="bfloat16", context_length=16384, trust_remote_code=False)
    hf = cfg.hf_config
    layout = dict(architecture=hf.architectures, dtype=str(cfg.dtype), layers=hf.num_hidden_layers,
                  local_kv_heads=cfg.get_num_kv_heads(len(mapping)), experts=hf.num_experts,
                  experts_per_token=hf.num_experts_per_tok, eos_ids=sorted(cfg.hf_eos_token_id))
print(json.dumps(dict(source=sglang.__file__, cuda=torch.version.cuda,
    nccl=torch.cuda.nccl.version(), devices=len(mapping), cuda_rank_map=mapping, model_config=layout,
    fa3_module=flash_attn_varlen_func.__module__,
    packages={k:m.version(k) for k in ('sglang','sgl-kernel','torch','triton','transformers','flashinfer-python')})))"""
    count = len(hardware["devices"])
    probe_env = {**env_for_build(kind), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                 "CUDA_VISIBLE_DEVICES": visible_devices(count)}
    probe_args = [str(py), "-c", probe]
    if spec["profile"] == QWEN_PROFILE:
        probe_args.append(str(model_path(spec["alias"])))
    out = command_output(probe_args, cwd=src, env=probe_env)
    info = json.loads(out.splitlines()[-1])
    if not Path(info["source"]).resolve().is_relative_to((src / "python").resolve()) or info["devices"] != count:
        raise RuntimeError(f"Wrong runtime import path or GPU count: {info}")
    if ({row["uuid"].lower() for row in info["cuda_rank_map"]}
            != {row["uuid"].lower() for row in hardware["devices"]}):
        raise RuntimeError(f"CUDA ordinals do not map to the selected physical H100s: {info['cuda_rank_map']}")
    if spec["profile"] == QWEN_PROFILE:
        expected = dict(architecture=[spec["architecture"]], dtype="torch.bfloat16", layers=spec["layers"],
                        local_kv_heads=1, experts=spec["experts"], experts_per_token=spec["experts_per_token"],
                        eos_ids=sorted(spec["generation_eos_ids"]))
        if info["model_config"] != expected:
            raise RuntimeError(f"Unexpected native Qwen model layout or EOS set: {info['model_config']}")
    for name, version in {"torch":"2.9.1","sgl-kernel":"0.3.21","transformers":"4.57.1",
                          "flashinfer-python":"0.6.3"}.items():
        if info["packages"][name].split("+")[0] != version:
            raise RuntimeError(f"{kind}: expected {name}=={version}, got {info['packages'][name]}")
    write_json(marker, key)
    return {**info, "tree": tree, "executable": str(py), "build_key": key}


def gpu_prepare(model, profile, *, dry_run=False):
    spec = load_profile(model, profile)
    profile = spec["profile"]
    if dry_run:
        shards = {n:v["bytes"] for n,v in spec["files"].items() if n.endswith(".safetensors")}
        print(json.dumps(dict(model=spec["model_id"], revision=spec["revision"], profile=profile,
                              snapshot=str(model_path(model)), shards=len(shards), shard_bytes=sum(shards.values()),
                              tp_size=spec["settings"]["tp_size"], upstream_commit=UPSTREAM_SHA,
                              builds=[dict(engine=k, cwd=str(engine_root() / k), argv=["bash", "build_all.sh"],
                                           executable=str(runtime_python(k))) for k in ("upstream","project")]),
                         indent=2))
        return
    hardware = inspect_gpus(spec["settings"]["tp_size"])
    image = os.environ.get("MIXDET_IMAGE_DIGEST", "")
    if not re.fullmatch(r"(?:[^\s@]+@)?sha256:[0-9a-f]{64}", image):
        raise ValueError("Set MIXDET_IMAGE_DIGEST to the container's pulled RepoDigest (see reproduce/README.md)")
    file_stats = hash_snapshot(model)
    engines = {kind: build_runtime(kind, image, hardware, spec) for kind in ("upstream", "project")}
    if engines["upstream"]["cuda_rank_map"] != engines["project"]["cuda_rank_map"]:
        raise RuntimeError("The two engine environments disagree on the CUDA rank mapping")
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
            or rec["hardware"] != inspect_gpus(launch["settings"]["tp_size"])
            or rec["engines"][kind]["tree"] != verify_tree(kind, Path(launch["cwd"]))
            or rec["image_digest"] != os.getenv("MIXDET_IMAGE_DIGEST") or rec["snapshot"] != str(model_path(model))):
        raise RuntimeError("Runtime, model or topology changed. Run gpu-prepare again.")
    if profile == QWEN_PROFILE:
        check_snapshot_files(model_path(model), load_profile(model, profile))
        marker = runtime_python(kind).parent.parent / "infra42-build.json"
        if not marker.is_file() or json.loads(marker.read_bytes()) != rec["engines"][kind].get("build_key"):
            raise RuntimeError("GPU runtime build identity changed; run gpu-prepare again")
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
def running_server(model, mode, profile, run_dir, *, window_size=None, group_size=8, admission=None,
                   profile_verification=False, audit_kv=False, audit_plan=None, moe_probe_dir=None,
                   monitor_memory=False, cumulative=False, port=None):
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port or 0))
        port = sock.getsockname()[1]
    spec = launch_spec(model, mode, profile, port=port, window_size=window_size,
                       group_size=group_size, profile_verification=profile_verification,
                       admission=admission)
    if audit_plan is not None and not audit_kv:
        raise ValueError("An audit plan requires a dedicated KV audit server")
    if audit_kv and profile_verification:
        raise ValueError("KV audit and performance profiling require separate processes")
    for name in ("SGLANG_EXTERNAL_MODEL_PACKAGE", "INFRA42_MOE_PROBE_DIR"):
        if os.environ.get(name):
            raise ValueError(f"Remove ambient {name} before launching the pinned server")
    if moe_probe_dir is not None:
        if spec["profile"] != QWEN_PROFILE or audit_kv or profile_verification:
            raise ValueError("MoE tracing requires a dedicated Qwen launch")
        directory = Path(moe_probe_dir).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        spec["env"].update(SGLANG_EXTERNAL_MODEL_PACKAGE="mixdet.diagnostic_models",
                           INFRA42_MOE_PROBE_DIR=str(directory),
                           PYTHONPATH=str(Path(spec["cwd"]) / "python") + os.pathsep + str(ROOT))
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
        if audit_plan is not None:
            plan = Path(audit_plan).resolve(strict=True)
            spec["argv"].extend(["--llm42-audit-plan", str(plan)])
            spec["settings"]["llm42_audit_plan"] = str(plan)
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
    monitor = (sample_memory(run_dir / "server-memory.json", rec["engines"][spec["engine"]]["cuda_rank_map"])
               if monitor_memory else contextlib.nullcontext(None))
    with (run_dir / "server.log").open("wb") as log, monitor as mark_ready:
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
                                               "max_total_num_tokens","mem_fraction_static","cuda_graph_bs"}
            write_json(run_dir / "server-info.json", {k:v for k,v in info.items() if k in allowed})
            if spec["profile"] == QWEN_PROFILE:
                with open(log.name, encoding="utf-8", errors="replace") as lines:
                    capacity = capacity_evidence(info, spec, lines)
                write_json(run_dir / "server-capacity.json", capacity)
                if capacity["problems"]:
                    raise RuntimeError("GPU capacity check failed: " + "; ".join(capacity["problems"]))
            if mark_ready:
                mark_ready()
            yield url
        finally:
            stop_group(proc)
