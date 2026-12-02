"""Run the YOLO head's last layers under real FHE (tfhe-rs) in Modal.

    MODAL_PROFILE=... modal run bench/yolo/fhe_bench.py

Needs the integers exported by split_quant.py on the volume. Builds this
repo's wasm/ crate natively in the image, runs its tests, then
wasm/examples/yolo_split_bench.rs for each model — with all 80 COCO classes
and with only the first 30.
"""
import json
from pathlib import Path

import modal

from modal_common import VOL, rust_image, volume

app = modal.App("splitai-yolo-fhe")
THREADS = 8


@app.function(image=rust_image, volumes={VOL: volume}, cpu=THREADS, memory=4096, timeout=1800)
def bench(models: list[str]) -> dict:
    import os
    import subprocess

    env = dict(os.environ, RAYON_NUM_THREADS=str(THREADS), PATH="/root/.cargo/bin:" + os.environ["PATH"])
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    res = {"cpu": cpu, "threads": THREADS, "runs": []}

    t = subprocess.run(["cargo", "test", "--locked", "--profile", "fhe-bench"], cwd="/src/wasm", env=env,
                       capture_output=True, text=True)
    res["cargo_test_exit"] = t.returncode
    res["cargo_test"] = [l for l in t.stdout.splitlines() if l.startswith("test ")]
    print(t.stdout[-3000:], t.stderr[-1500:])

    exe = "/src/wasm/target/fhe-bench/examples/yolo_split_bench"
    for name in models:
        for classes in (None, 30):
            cmd = [exe, f"{VOL}/fhe/{name}"] + (["--classes", str(classes)] if classes else [])
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            print(r.stdout, r.stderr[-2000:])
            run = json.loads(r.stdout) if r.returncode == 0 else {"error": r.stderr[-2000:], "stdout": r.stdout}
            run["exit"] = r.returncode
            res["runs"].append(run)
    return res


@app.local_entrypoint()
def main(models: str = "yolo11n,yolo11m"):
    res = bench.remote(models.split(","))
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "fhe_bench.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
