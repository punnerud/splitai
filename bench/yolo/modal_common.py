"""Shared Modal setup for the YOLO experiments (images, cache volume)."""
from pathlib import Path

import modal

# (inside the container this file sits in /root and the path is not used)
WASM = Path(__file__).resolve().parent / ".." / ".." / "wasm"

# Pretrained YOLO + validation. CPU is enough; nothing is trained.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install("ultralytics==8.3.240")
    .add_local_python_source("modal_common")
)

# Rust + this repo's wasm/ crate, built natively. The dependencies (tfhe-rs) are
# compiled in their own layer, so editing our sources only rebuilds our crate.
_CARGO = "export PATH=/root/.cargo/bin:$PATH && cd /src/wasm && "
rust_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "build-essential")
    .run_commands("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .add_local_file(WASM / "Cargo.toml", "/src/wasm/Cargo.toml", copy=True)
    .add_local_file(WASM / "Cargo.lock", "/src/wasm/Cargo.lock", copy=True)
    .run_commands(
        "mkdir -p /src/wasm/src && touch /src/wasm/src/lib.rs && "
        + _CARGO
        + "cargo build --locked --profile fhe-bench --lib"
    )
    .add_local_dir(WASM, "/src/wasm", copy=True, ignore=["target"])
    .run_commands(
        _CARGO
        + "touch src/*.rs examples/*.rs"
        + " && cargo build --locked --profile fhe-bench --example yolo_split_bench"
        + " && cargo test --locked --profile fhe-bench --no-run"
    )
    .add_local_python_source("modal_common")
)

# Pretrained weights, the dataset and the exported integers are kept between runs.
volume = modal.Volume.from_name("splitai-yolo", create_if_missing=True)
VOL = "/vol"
