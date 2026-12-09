"""Manage the lifetime and SSH readiness of a Vast.ai rental."""
import json
import re
import subprocess
import sys
import time
from contextlib import contextmanager

# remote_train.sh installs the CUDA libraries matched to the locked TensorFlow build.
IMAGE = "ubuntu:24.04"


def instance_info(cli, instance):
    """Return CLI status JSON, or an empty dict if the lookup was inconclusive."""
    result = subprocess.run([*cli, "show", "instance", instance, "--raw"],
                            capture_output=True, text=True)
    if result.returncode == 0:
        try:
            row = json.loads(result.stdout)
        except ValueError:
            return {}
        if isinstance(row, dict):
            return row
    return {}


def destroy_rental(cli, instance):
    print(f"Destroying instance {instance}", flush=True)
    for _ in range(3):
        subprocess.run([*cli, "destroy", "instance", instance, "--yes"],
                       stdin=subprocess.DEVNULL)
        for _ in range(3):
            info = instance_info(cli, instance)
            if info == {"instances": None} or info.get("actual_status") == "destroyed":
                print(f"Confirmed removal of instance {instance}", flush=True)
                return
            time.sleep(2)
    raise RuntimeError(f"Cleanup unconfirmed. Check: uvx vastai show instance {instance}")


@contextmanager
def rental(cli, offer, folder):
    label = folder.name
    print(f"Renting offer {offer} with label {label}", flush=True)
    receipt = folder / "create.json"
    try:
        result = subprocess.run(
            [*cli, "create", "instance", str(offer), "--ssh", "--disk", "40",
             "--label", label, "--image", IMAGE, "--raw"],
            stdout=subprocess.PIPE, text=True,
        )
        response = json.loads(result.stdout)
        instance = str(response["new_contract"])
        receipt.write_text(json.dumps({"new_contract": instance, "success": response.get("success")}))
        if not re.fullmatch(r"[1-9][0-9]*", instance):
            raise ValueError("Invalid instance ID")
    except BaseException:
        print(f"Creation unconfirmed. Check Vast.ai for label {label} before retrying.", file=sys.stderr)
        raise
    try:
        if response.get("success") is False or result.returncode:
            print(f"Creation unconfirmed for contract {instance}. Checking Vast.ai...", flush=True)
            for _ in range(12):
                if str(instance_info(cli, instance).get("id")) == instance:
                    break
                time.sleep(5)
            else:
                raise RuntimeError(f"Vast.ai did not confirm contract {instance} for offer {offer}.")
        print(f"Created instance {instance}. Waiting for SSH.", flush=True)
        yield instance
    finally:
        destroy_rental(cli, instance)


def wait_for_ssh(cli, instance, ssh):
    deadline = time.monotonic() + 900
    last_status = ""
    while time.monotonic() < deadline:
        info = instance_info(cli, instance)
        if info:
            state = info.get("actual_status")
            message = str(info.get("status_msg") or "")
            summary = f"{state or 'pending'} {message}".strip()
            if summary != last_status:
                print(f"Instance {instance}: {summary}", flush=True)
                last_status = summary
            if state in ("exited", "offline", "error") or any(
                reason in message.lower() for reason in ("manifest unknown", "pull access denied")
            ):
                raise RuntimeError(f"Instance startup failed: {summary}")
        url = subprocess.run([*cli, "ssh-url", instance], capture_output=True, text=True)
        match = re.fullmatch(r"ssh://(root@[\w.-]+):([0-9]+)/?", url.stdout.strip())
        if url.returncode == 0 and match:
            connection = [*ssh, "-p", match[2], "--", match[1]]
            if subprocess.run([*connection, "true"], stderr=subprocess.DEVNULL).returncode == 0:
                return connection
        time.sleep(10)
    raise RuntimeError(f"SSH timed out for instance {instance}. Last Vast.ai status: {last_status or 'unknown'}")
