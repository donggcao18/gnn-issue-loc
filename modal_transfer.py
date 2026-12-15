"""Transfer or verify the files selected by the training notebook."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import shutil
import os
import json
import time
from pathlib import Path
import modal

app = modal.App("grepo-selective-transfer")
volume_name = os.environ.get("GREPO_DATA_VOLUME", "grepo-data-selective")
volume = modal.Volume.from_name(volume_name, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install("requests").env({
    "GREPO_DATA_VOLUME": volume_name,
})


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def output_path(root, key):
    dest = root / key
    if not dest.resolve().is_relative_to(root.resolve()):
        raise ValueError(key)
    return dest


def verify(root, row):
    key, size, sha = row
    dest = output_path(root, key)
    if not dest.is_file():
        raise FileNotFoundError(f"Missing file {key}")
    actual = dest.stat().st_size
    if actual != size:
        raise ValueError(f"Size mismatch for {key} (expected {size}, found {actual})")
    if digest(dest) != sha:
        raise ValueError(f"SHA-256 mismatch for {key}")


def fetch(client, api, root, row):
    key, size, sha = row
    dest = output_path(root, key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size and digest(dest) == sha:
        return "verified existing"
    part = dest.with_name(dest.name + ".part")
    cached = root / ".git" / "lfs" / "objects" / sha[:2] / sha[2:4] / sha
    if cached.is_file() and cached.stat().st_size == size and digest(cached) == sha:
        shutil.copyfile(cached, part)
        part.replace(dest)
        return "restored from Git LFS cache"
    for attempt in range(6):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset >= size:
                if offset == size and digest(part) == sha:
                    part.replace(dest)
                    return "recovered"
                part.unlink()
                offset = 0
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with client.get(api, params={"Revision": "master", "FilePath": key},
                            stream=True, headers=headers, timeout=(20, 120)) as reply:
                if reply.status_code == 416 and offset:
                    part.unlink()
                    continue
                reply.raise_for_status()
                if reply.status_code == 206:
                    if reply.headers.get("Content-Range") != f"bytes {offset}-{size-1}/{size}":
                        raise ValueError("Unexpected byte range")
                elif reply.status_code == 200:
                    offset = 0
                else:
                    raise ValueError("Unexpected HTTP status")
                with part.open("ab" if offset else "wb") as out:
                    for chunk in reply.iter_content(4 * 1024 * 1024):
                        if out.tell() + len(chunk) > size:
                            raise ValueError("Oversized response")
                        out.write(chunk)
            if part.stat().st_size != size:
                raise IOError("Incomplete transfer")
            if digest(part) != sha:
                part.unlink()
                raise ValueError("SHA-256 mismatch")
            part.replace(dest)
            return "downloaded"
        except (OSError, ValueError) as exc:
            print(key, "attempt", attempt + 1, type(exc).__name__, flush=True)
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    raise IOError(key)


@app.function(image=image, volumes={"/data": volume}, timeout=86400, cpu=1, memory=2048)
def transfer(spec):
    import requests
    volume.reload()
    label = spec["repo"]
    failures = []
    root = Path(spec["root"])
    verify_only = spec["verify_only"]
    with requests.Session() as client:
        try:
            for i, row in enumerate(spec["files"], 1):
                print(label, i, "/", len(spec["files"]), row[0], flush=True)
                try:
                    if verify_only:
                        verify(root, row)
                        print(label, "verified", row[0], flush=True)
                        continue
                    status = fetch(client, spec["api"], root, row)
                except (OSError, ValueError) as exc:
                    print(label, "failed", row[0], str(exc), flush=True)
                    failures.append(row[0])
                    continue
                if status != "verified existing":
                    volume.commit()
                print(label, status, row[0], flush=True)
        finally:
            if not verify_only:
                volume.commit()
    if failures:
        raise RuntimeError(f"{label} failed files {failures}")
    return len(spec["files"])


@app.local_entrypoint()
def main(plan_file: str, verify_only: bool = False):
    plan = json.loads(Path(plan_file).read_text(encoding="utf8"))
    jobs = [dict(repo=group["repo"], files=group["files"], root=plan["root"],
                 api=plan["api"], verify_only=verify_only)
            for group in plan["groups"]]
    paths = [row[0] for job in jobs for row in job["files"]]
    if len(paths) != len(set(paths)) or sorted(paths) != sorted(row[0] for row in plan["files"]):
        raise ValueError("Each selected file must belong to exactly one repository.")
    with ThreadPoolExecutor(max_workers=plan["workers"]) as pool:
        pending = [(job, pool.submit(transfer.remote, job)) for job in jobs]
        failed = []
        for job, future in pending:
            try:
                if future.result() != len(job["files"]):
                    raise RuntimeError("Incomplete file count")
            except Exception as exc:
                print(job["repo"], "failed", exc, flush=True)
                failed.append(job["repo"])
    if failed:
        raise RuntimeError(f"Selected files are incomplete or could not be checked for {failed}.")
