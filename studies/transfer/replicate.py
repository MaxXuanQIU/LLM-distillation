"""Run two additional full-length off-policy seeds with immutable parent inputs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    seed = int(sys.argv[1])
    assert seed in (20261118, 20261119)
    cfg = json.loads((ROOT / "config.json").read_text())
    cfg["seed"] = seed
    audit = json.loads((ROOT / "data/audit.json").read_text())
    for key in ("data/train.jsonl", "data/validation.jsonl", "data/arc.jsonl", "data/ifeval.jsonl"):
        assert hashlib.sha256((ROOT / key).read_bytes()).hexdigest() == audit["data_sha256"][key]
    work = ROOT / "runs/transfer" / f"broad-{seed}"
    work.mkdir(parents=True, exist_ok=True)
    target = work / "data"
    if not target.exists():
        target.symlink_to(ROOT / "data", target_is_directory=True)
    assert target.resolve() == ROOT / "data"
    (work / "config.json").write_text(json.dumps(cfg, indent=2))
    if not (work / "runs/E2/summary.json").is_file():
        subprocess.run([sys.executable, "-m", "kd.train", "--experiment", "E2", "--resume"],
                       cwd=work, env={**os.environ, "PYTHONPATH": str(ROOT)}, check=True)


if __name__ == "__main__":
    main()
