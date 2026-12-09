"""Train the steering model on an existing or newly rented Vast.ai instance."""
import argparse
import hashlib
import shutil
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

from vast_instance import rental, wait_for_ssh

CLI_DIR = Path(__file__).resolve().parent
ROOT = CLI_DIR.parent
MODEL = "basic_augmented_nvidia_model.keras"


def upload_inputs(ssh, remote, inputs):
    print(f"Uploading training inputs to {remote}", flush=True)
    with subprocess.Popen([*ssh, f"mkdir -p {remote} && tar -xf - -C {remote}"],
                          stdin=subprocess.PIPE) as upload:
        with upload.stdin, tarfile.open(fileobj=upload.stdin, mode="w|") as archive:
            for path in inputs:
                archive.add(path, arcname=path.relative_to(ROOT))
        if upload.wait():
            raise RuntimeError("Training data upload failed")


def run_training(ssh, remote, log_path):
    print(f"Training log: {log_path}", flush=True)
    with log_path.open("wb") as log, subprocess.Popen(
        [*ssh, f"cd {remote} && bash -se"], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ) as job:
        with job.stdin:
            job.stdin.write((CLI_DIR / "remote_train.sh").read_bytes())
        for chunk in iter(lambda: job.stdout.read1(65536), b""):
            log.write(chunk)
            log.flush()
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
        if job.wait():
            raise RuntimeError(f"Remote training failed. See {log_path}")


def download_file(ssh, remote, folder, name):
    output = folder / name
    output.parent.mkdir(exist_ok=True, parents=True)
    remote_path = shlex.quote(f"{remote}/{name}")
    partial = output.with_suffix(output.suffix + ".part")
    with partial.open("wb") as out:
        subprocess.run([*ssh, f"cat -- {remote_path}"], stdout=out, check=True)
    checksum = subprocess.check_output([*ssh, f"sha256sum -- {remote_path}"], text=True)
    with partial.open("rb") as model:
        digest = hashlib.file_digest(model, "sha256").hexdigest()
    if not partial.stat().st_size or checksum.split()[:1] != [digest]:
        raise RuntimeError(f"Checksum verification failed for {name}")
    partial.rename(output)


def train(ssh, folder, inputs):
    remote = f"/workspace/CA2_SmartTech/runs/{folder.name}"
    upload_inputs(ssh, remote, inputs)
    run_training(ssh, remote, folder / "training.log")
    download_file(ssh, remote, folder, MODEL)
    print(f"Trained model: {folder / MODEL}", flush=True)
    names = subprocess.check_output(
        [*ssh, f"cd {remote}/plots && find . -maxdepth 1 -type f -name '*.png' -printf '%f\\0'"]
    )
    for entry in names.split(b"\0"):
        if entry:
            name = entry.decode()
            if Path(name).name != name or not name.endswith(".png"):
                raise ValueError(f"Unexpected plot filename: {name!r}")
            download_file(ssh, remote, folder, f"plots/{name}")
    print(f"Plots: {folder / 'plots'}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--instance", type=int, metavar="INSTANCE_ID",
                       help="wait for an existing Ubuntu rental and train on it; leave it running")
    modes.add_argument("--create", type=int, metavar="OFFER_ID",
                        help="rent this offer with 40 GB of disk and destroy it on exit")
    parser.add_argument("destination", nargs="?", metavar="USER@HOST")
    parser.add_argument("port", type=int, nargs="?")
    args = parser.parse_args()
    if args.create is None and args.instance is None:
        if not args.destination or not args.port or not 1 <= args.port <= 65535:
            parser.error("supply USER@HOST PORT or --create OFFER_ID or --instance INSTANCE_ID")
    elif (args.create if args.instance is None else args.instance) < 1 or args.destination or args.port is not None:
        parser.error("supply a positive ID without a separate SSH destination")

    return args


def main():
    args = parse_args()
    key = Path.home() / ".ssh/vast_ai"
    if not key.is_file():
        raise ValueError(f"Missing SSH key: {key}")
    inputs = [*sorted((ROOT / "src").glob("*.py")), ROOT / "pyproject.toml", ROOT / "uv.lock",
              ROOT / "data/driving_log.csv", ROOT / "data/IMG"]
    if not all(path.exists() for path in inputs) or not (ROOT / "src/main.py").is_file():
        raise ValueError("Missing training code, data, or dependency files")

    ssh = ["ssh", "-T", "-i", str(key), "-o", "IdentitiesOnly=yes", "-o", "ForwardAgent=no",
           "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30"]
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=time.strftime("vast-%Y%m%dT%H%M%SZ-", time.gmtime()), dir=runs))
    if args.create is None and args.instance is None:
        train([*ssh, "-p", str(args.port), "--", args.destination], folder, inputs)
        return

    cli = ["vastai"] if shutil.which("vastai") else ["uvx", "vastai"]
    if not shutil.which(cli[0]):
        raise ValueError("Install vastai or uvx to rent an instance")
    lifecycle = nullcontext(str(args.instance)) if args.instance else rental(cli, args.create, folder)
    with lifecycle as instance:
        ssh.extend(["-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={folder}/known_hosts"])
        connection = wait_for_ssh(cli, instance, ssh)
        subprocess.run([*connection, "export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && "
                        "apt-get install -y python3-venv libgl1 libglib2.0-0t64 libsm6 libxrender1 "
                        "libxext6 ca-certificates"], check=True)
        train(connection, folder, inputs)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
