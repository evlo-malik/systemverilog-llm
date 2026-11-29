"""Prepare specification-to-RTL examples from the fixed EquivSVA release."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATASET = "aditigupta/EquivSVA"
REVISION = "fe2158ac0ea3733e8696a2bd2a31025bab8ec60f"
MODEL = "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
MODEL_REVISION = "019cc73c45c770444708a6dd8690c66243cc5c80"
WEIGHT_SHA256 = "56a3d94706833f753e6c6b47ea57af8ef638cd8cc1d74eca1142ba640b26060e"
HASHES = {
    "train": "b862e5c0759c978a3c376c293fb2af76b43fbd3f2ed4fcdf88e997dfa91cd0ea",
    "dev": "b552b055dd71018d439f7822a205c06a6ff53d1fc66c3891180aa0e2995649b0",
    "test": "f67b9ad59dedf521f418a377e61bb09d2d421e4326bf1a0b53b1c1652d07108c",
}


def read_rows(split):
    path = ROOT / "data" / "upstream" / f"{split}.jsonl"
    if not path.exists():
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{split}.jsonl"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != HASHES[split]:
            raise ValueError(f"Download checksum mismatch for {split}")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[split]:
        raise ValueError(f"Local checksum mismatch for {split}")
    return [json.loads(line) for line in data.splitlines()]


def canonical(split):
    return [r for r in read_rows(split) if r["rtl_variant"].startswith("canonical_")]


def messages(row):
    spec = json.loads(row["spec_json"])
    # Interface and ordered behavioral rules are inputs. Implementation, mutants and
    # assertions are withheld. The canonical RTL body appears only in the answer.
    fields = ("clock", "reset", "states", "state_outputs", "transitions",
              "signal_widths", "registers", "derived_outputs", "update_rules")
    behavior = {key: spec[key] for key in fields if key in spec}
    header, separator, _ = row["rtl"].partition(");")
    if not separator:
        raise ValueError(f"Missing module header for {row['family_id']}")
    prompt = (
        "Implement the following synchronous circuit in synthesizable SystemVerilog. "
        "Return just the complete module. Preserve this exact interface. "
        "For each state or register, apply the listed rules in order; first match wins.\n\n"
        + row["description"] + "\n" + header + separator + "\n"
        + json.dumps(behavior, separators=(",", ":"))
    )
    return [{"role": "user", "content": prompt},
            {"role": "assistant", "content": row["rtl"].strip()}]


def prepare():
    groups = {}
    for split, name in (("train", "train"), ("dev", "valid"), ("test", "test")):
        rows = canonical(split)
        ids = {r["family_id"] for r in rows}
        if len(ids) != len(rows) or any(ids & other for other in groups.values()):
            raise ValueError("Duplicate canonical family across examples")
        groups[split] = ids
        target = ROOT / "data" / "sft" / f"{name}.jsonl"
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("w") as out:
            for row in rows:
                print(json.dumps({"messages": messages(row)}), file=out)
        print(f"{split}: {len(rows)} canonical families")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="store_true", help="Also download the pinned model")
    if parser.parse_args().model:
        from huggingface_hub import snapshot_download
        dest = ROOT / ".models" / "qwen"
        snapshot_download(MODEL, revision=MODEL_REVISION, local_dir=dest)
        with (dest / "model.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHT_SHA256:
                raise ValueError("Base weight checksum mismatch")
    prepare()
