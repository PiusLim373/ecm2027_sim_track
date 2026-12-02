"""Download part of a Hugging Face repo into a local mirror, resumably, then check file sizes.

usage: python fetch.py CONFIG.json
CONFIG keys: repo_id, repo_type, allow_patterns (list), verify_prefix, local_dir,
             max_workers (default 8), retries (default 20), report (path for the summary JSON).
Standalone on purpose (huggingface_hub only), so it can run from any folder.
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def tree_bytes(root: Path) -> int:
    total = 0
    for dirpath, _, files in os.walk(root):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total


def progress(root: Path, stop: threading.Event, every_s: int = 120):
    t0 = time.time()
    while not stop.wait(every_s):
        gb = tree_bytes(root) / 1e9
        print(f"[fetch] {gb:8.1f} GB on disk after {(time.time() - t0) / 60:6.1f} min", flush=True)


def verify(cfg, local_dir: Path):
    remote = [f for f in HfApi().list_repo_tree(cfg["repo_id"], repo_type=cfg.get("repo_type", "dataset"),
                                                path_in_repo=cfg["verify_prefix"], recursive=True)
              if getattr(f, "size", None) is not None]
    missing, mismatch = [], []
    for f in remote:
        p = local_dir / f.path
        if not p.exists():
            missing.append(f.path)
        elif p.stat().st_size != f.size:
            mismatch.append(f.path)
    return {"files": len(remote), "bytes": sum(f.size for f in remote),
            "missing": missing, "size_mismatch": mismatch}


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text())
    local_dir = Path(cfg["local_dir"])
    local_dir.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    threading.Thread(target=progress, args=(local_dir, stop), daemon=True).start()

    t0 = time.time()
    for attempt in range(1, cfg.get("retries", 20) + 1):
        try:
            snapshot_download(repo_id=cfg["repo_id"], repo_type=cfg.get("repo_type", "dataset"),
                              allow_patterns=cfg["allow_patterns"], local_dir=str(local_dir),
                              max_workers=cfg.get("max_workers", 8))
            break
        except Exception as error:  # network hiccups: completed files are kept and skipped on retry
            print(f"[fetch] attempt {attempt} failed: {type(error).__name__}: {error}", flush=True)
            time.sleep(min(60 * attempt, 600))
    else:
        stop.set()
        sys.exit("[fetch] giving up after all retries")
    stop.set()

    summary = verify(cfg, local_dir)
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    ok = not summary["missing"] and not summary["size_mismatch"]
    summary["ok"] = ok
    Path(cfg["report"]).write_text(json.dumps(summary, indent=1))
    print(f"[fetch] {'OK' if ok else 'INCOMPLETE'}: {summary['files']} files, {summary['bytes'] / 1e9:.1f} GB, "
          f"{len(summary['missing'])} missing, {len(summary['size_mismatch'])} size mismatches, "
          f"{summary['minutes']} min", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
