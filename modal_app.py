"""Modal execution layer for masked-autoencoder: a thin wrapper around ``train.py``.

Modes:

    modal run modal_app.py::preflight                              # no GPU: imports, versions, volume
    modal run modal_app.py::smoke                     # tiny pretrain + commit/reload check
    modal run modal_app.py::bench --steps 20 --mode finetune   # measured s/step and projected cost
    modal run modal_app.py::train --mode pretrain --epochs 200 --time-budget-hours 6
    modal run modal_app.py::evaluate --mode finetune --pretrained /vol/runs/mae/pretrain.pt
    modal run modal_app.py::visualize                 # no GPU: reconstructions from the pretrain checkpoint

Checkpoints are made durable by committing the Volume
every 5 minutes while a job runs and again when it ends; readers call volume.reload() first.
"""

import os
import subprocess
import sys
import time

import modal

VOL_MOUNT = "/vol"
VOL_NAME = "masked-autoencoder"
GPU = os.environ.get("MODAL_GPU", "L4")  # e.g. MODAL_GPU=A100 modal run ...


def _git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


app = modal.App("masked-autoencoder")
volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.6.0", "torchvision==0.21.0",
                 index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy", "pillow")
    .env({"GIT_SHA": _git_sha()})
    .add_local_python_source("train", "model", "process", "sampler", "utils")
)

CACHE_ENV = {"TORCH_HOME": f"{VOL_MOUNT}/cache/torch", "HF_HOME": f"{VOL_MOUNT}/cache/hf"}


def _run(cmd, timeout_s, commit_every=300):
    """Run ``cmd``; commit the Volume every ``commit_every`` s so checkpoints survive preemption.
    Raises RuntimeError (with the exit code) when the command fails or times out."""
    print("+ " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd)
    start = time.time()
    try:
        while True:
            try:
                rc = p.wait(timeout=commit_every)
                break
            except subprocess.TimeoutExpired:
                if time.time() - start > timeout_s:
                    p.kill()
                    raise RuntimeError(f"command timed out after {timeout_s}s: {' '.join(cmd)}")
                try:
                    volume.commit()
                except Exception as e:  # keep training; the final commit still runs
                    print(f"[warn] periodic volume.commit failed: {e}", flush=True)
    except BaseException:
        if p.poll() is None:
            p.kill()
        raise
    if rc != 0:
        raise RuntimeError(f"command failed ({rc}): {' '.join(cmd)}")


@app.function(image=image, volumes={VOL_MOUNT: volume}, timeout=3600)
def preflight():
    import torch
    import torchvision
    print(f"python={sys.version.split()[0]} torch={torch.__version__} torchvision={torchvision.__version__} "
          f"cuda_available={torch.cuda.is_available()} cuda={torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"gpu={torch.cuda.get_device_name(0)}")
    volume.reload()
    print(f"volume {VOL_NAME!r} mounted at {VOL_MOUNT}:", os.path.isdir(VOL_MOUNT))
    return {"torch": str(torch.__version__), "cuda": torch.cuda.is_available()}


def _column(csv_path, name):
    import csv
    with open(csv_path) as f:
        return [int(r[name]) for r in csv.DictReader(f)]


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=5400, env=CACHE_ENV)
def smoke(epochs: int = 1):
    # Run twice in a fresh folder: the second call must resume on the GPU, not start over.
    run_dir = f"{VOL_MOUNT}/smoke/{int(time.time())}"
    for n in (epochs, epochs + 1):
        _run([sys.executable, "train.py", "--mode", "pretrain", "--dataset", "fake", "--arch", "vit_tiny",
              "--depth", "4", "--decoder_depth", "2", "--epochs", str(n), "--batch_size", "64",
              "--num_workers", "0", "--sample_every", "1", "--eval_every", "1", "--eval_batches", "2",
              "--checkpoint", f"{run_dir}/pre.pt", "--sample_dir", f"{run_dir}/samples",
              "--metrics_csv", f"{run_dir}/pre.csv", "--data_root", f"{VOL_MOUNT}/data"], 3600)
        volume.commit()  # durable before the next run reads it
        volume.reload()
    assert os.path.exists(f"{run_dir}/pre.pt"), "checkpoint missing after commit+reload"
    seen = _column(f"{run_dir}/pre.csv", "epoch")
    assert seen == list(range(1, epochs + 2)), f"resume did not continue: epochs logged {seen}"
    print("smoke OK: checkpoint committed, reloaded and resumed")
    return {"checkpoint": f"{run_dir}/pre.pt"}


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=5400, env=CACHE_ENV)
def bench(steps: int = 20, mode: str = "pretrain"):
    _run([sys.executable, "train.py", "--bench", str(steps), "--mode", mode], 3600)
    volume.commit()
    return {"bench_steps": steps, "mode": mode}


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=86400, env=CACHE_ENV)
def train(mode: str = "pretrain", epochs: int = 0, dataset: str = "cifar10",
          time_budget_hours: float = 6.0, pretrained: str = ""):
    run_dir = f"{VOL_MOUNT}/runs/mae"
    extra = ["--epochs", str(epochs)] if epochs else []  # 0: train.py's recipe default for the mode
    if mode in ("finetune", "linprobe"):
        if not pretrained:
            raise ValueError(f"mode {mode!r} needs pretrained=<path to a pretrain checkpoint>")
        extra += ["--pretrained", pretrained]
    _run([sys.executable, "train.py", "--mode", mode, "--dataset", dataset, *extra,
          "--sample_every", "25", "--time_budget_hours", str(time_budget_hours),
          "--checkpoint", f"{run_dir}/{mode}.pt", "--sample_dir", f"{run_dir}/samples",
          "--metrics_csv", f"{run_dir}/{mode}.csv", "--data_root", f"{VOL_MOUNT}/data"],
         int(time_budget_hours * 3600) + 1800)
    volume.commit()
    volume.reload()
    assert os.path.exists(f"{run_dir}/{mode}.pt")
    return {"checkpoint": f"{run_dir}/{mode}.pt"}


@app.function(image=image, volumes={VOL_MOUNT: volume}, gpu=GPU, timeout=14400, env=CACHE_ENV)
def evaluate(mode: str = "finetune", pretrained: str = f"{VOL_MOUNT}/runs/mae/pretrain.pt", epochs: int = 0,
             dataset: str = "cifar10"):
    volume.reload()
    run_dir = f"{VOL_MOUNT}/runs/mae"
    cmd = [sys.executable, "train.py", "--mode", mode,
           "--dataset", dataset, "--checkpoint", f"{run_dir}/{mode}.pt", "--metrics_csv", f"{run_dir}/{mode}.csv",
           "--data_root", f"{VOL_MOUNT}/data"]
    if epochs:  # 0: train.py's recipe default for the mode
        cmd += ["--epochs", str(epochs)]
    if mode in ("finetune", "linprobe"):
        cmd += ["--pretrained", pretrained]
    _run(cmd, 10800)
    volume.commit()
    return {"checkpoint": f"{run_dir}/{mode}.pt"}


@app.function(image=image, volumes={VOL_MOUNT: volume}, cpu=4.0, memory=8192, timeout=1800, env=CACHE_ENV)
def visualize(checkpoint: str = f"{VOL_MOUNT}/runs/mae/pretrain.pt", ratios: str = "0.5,0.75,0.9"):
    volume.reload()
    out = f"{os.path.dirname(checkpoint)}/viz_ratios"
    _run([sys.executable, "train.py", "--mode", "visualize", "--checkpoint", checkpoint, "--viz_mask_ratios", ratios,
          "--sample_dir", out, "--data_root", f"{VOL_MOUNT}/data"], 1500)
    volume.commit()
    return {"sample_dir": out}
