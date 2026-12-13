"""Line-oriented progress for Modal logs, including slow individual items."""

from threading import Event, Thread
from time import monotonic


def _duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def progress(items, stage, *, unit="issues", repo_of=None, device=None, metrics=None, interval=30):
    """Yield items unchanged. Count an item only after the caller finishes it."""
    total = len(items)
    if not total:
        print(f"{stage} | 0 {unit}", flush=True)
        return

    repos = {repo_of(item) for item in items} if repo_of else set()
    seen = set()
    stopped = Event()
    started = monotonic()
    snapshot = (0, "", "")

    def report():
        done, current, stats = snapshot
        elapsed = monotonic() - started
        speed = done / elapsed if elapsed else 0
        eta = _duration((total - done) / speed) if speed else "--:--:--"
        if done == total:
            eta = "00:00:00"
        filled = 20 * done // total
        bar = "#" * filled + "-" * (20 - filled)
        gpu = ""
        if device is not None and device.type == "cuda":
            import torch

            allocated = torch.cuda.memory_allocated(device) / 2**30
            capacity = torch.cuda.get_device_properties(device).total_memory / 2**30
            gpu = f" | GPU allocated {allocated:.2f}/{capacity:.2f} GiB"
        print(
            f"{stage}{current} | [{bar}] {done / total:.1%} | {done}/{total} {unit}"
            f"{stats} | {speed:.2f} {unit}/s | elapsed {_duration(elapsed)} | ETA {eta}{gpu}",
            flush=True,
        )

    def heartbeat():
        while not stopped.wait(interval):
            report()

    timer = Thread(target=heartbeat, daemon=True)
    timer.start()
    try:
        for index, item in enumerate(items):
            current = ""
            if repo_of:
                repo = repo_of(item)
                seen.add(repo)
                current = f" | repo {len(seen)}/{len(repos)} {repo}"
            snapshot = (index, current, metrics(index) if metrics else "")
            if index == 0:
                report()
            yield item
    finally:
        stopped.set()
        timer.join()
    snapshot = (total, current, metrics(total) if metrics else "")
    report()
