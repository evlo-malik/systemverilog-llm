"""Replay twelve interleaved RTL design requests under fixed prefix-cache budgets."""
import argparse
import hashlib
import json
import random
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from prepare import DATASET, HASHES, REVISION, canonical, messages


# Each session supplies two worked, related training examples. Three different
# development specifications follow them. No test families enter this workload.
TOPICS = {
    "buffer_flow": ("fifo_control", "handshake"),
    "bounded_counting": ("counter", "saturating_arithmetic"),
    "event_signaling": ("interrupt_control", "pulse_event"),
    "controller_modes": ("protocol_controller", "mode_controller"),
}
# Three visits per session, with different reuse distances. The seed permutes
# which topic occupies each slot as well as which examples appear within it.
VISITS = (0, 1, 0, 2, 3, 1, 0, 2, 1, 3, 2, 3)


def tokenize(tokenizer, chat, *, generation):
    return tuple(tokenizer.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=generation, return_dict=False
    ))


def token_digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def trace(tokenizer, seed):
    rng = random.Random(seed)
    partitions = {}
    for split in ("train", "dev"):
        groups = defaultdict(list)
        for row in sorted(canonical(split), key=lambda r: r["family_id"]):
            groups[row["category"]].append(row)
        partitions[split] = groups
    workloads = {}
    prefix_names = {}
    metadata = {}
    for topic, categories in TOPICS.items():
        examples = [rng.choice(partitions["train"][c]) for c in categories]
        candidates = [r for c in categories for r in partitions["dev"][c]]
        selected = rng.sample(candidates, 3)
        context = [turn for example in examples for turn in messages(example)]
        prefix = tokenize(tokenizer, context, generation=False)
        if not prefix or any(prefix[:len(key)] == key or key[:len(prefix)] == prefix for key in prefix_names):
            raise ValueError("Sessions need nonempty, independent token prefixes")
        prefix_names[prefix] = topic
        workload = []
        for row in selected:
            chat = context + messages(row)[:1]
            tokens = tokenize(tokenizer, chat, generation=True)
            if len(tokens) <= len(prefix) or tokens[:len(prefix)] != prefix:
                raise ValueError("Worked examples must end at a stable chat token boundary")
            workload.append({
                "topic": topic, "case": row["family_id"], "chat": chat,
                "prefix": prefix, "prompt_tokens": len(tokens), "prompt_sha256": token_digest(tokens),
            })
        workloads[topic] = iter(workload)
        metadata[topic] = {
            "training_examples": [r["family_id"] for r in examples], "categories": list(categories),
            "prefix_tokens": len(prefix), "prefix_sha256": token_digest(prefix),
        }
    topics = list(TOPICS)
    rng.shuffle(topics)
    requests = [next(workloads[topics[i]]) for i in VISITS]
    if len({r["case"] for r in requests}) != len(requests):
        raise ValueError("Each development request must occur once")
    return requests, prefix_names, {
        "dataset": DATASET, "dataset_revision": REVISION,
        "split_sha256": {split: HASHES[split] for split in ("train", "dev")}, "seed": seed,
        "sessions": metadata, "requests": [
            {k: r[k] for k in ("topic", "case", "prompt_tokens", "prompt_sha256")} for r in requests
        ],
    }


def measure(engine, cache, requests, prefix_names):
    """Replay in arrival order, observing the runtime's actual LRU contents."""
    engine.prefixes = cache
    if cache.entries:
        raise ValueError("A measurement must start with empty prefix storage")
    trials = []
    for sequence, req in enumerate(requests):
        before = set(cache.entries)
        start = perf_counter()
        tokens = tokenize(engine.tokenizer, req["chat"], generation=True)
        tokenized = perf_counter()
        result = engine.generate(tokens, 1, prefix_length=len(req["prefix"]))
        completed = perf_counter()

        # Include tokenization, lookup, encoding, admission, eviction and prefill.
        # The engine's timer ends as soon as its first predicted ID is available.
        tokenizer_s = tokenized - start
        first_s = tokenizer_s + result["ttft_s"]
        after = set(cache.entries)
        prefix = req["prefix"]
        reused = result["reused_tokens"]
        if reused != (len(prefix) if prefix in before else 0):
            raise RuntimeError("Lookup result differs from the retained session prefixes")
        if token_digest(tokens) != req["prompt_sha256"]:
            raise RuntimeError("Tokenized request differs from the declared trace")
        if cache.payload_bytes + cache.codec.table_bytes > cache.budget:
            raise RuntimeError("Observed prefix storage exceeded the assigned byte budget")
        trials.append({
            "sequence": sequence, "topic": req["topic"], "case": req["case"],
            "prompt_tokens": len(tokens), "requested_prefix_tokens": len(prefix),
            "reused_tokens": reused, "hit": bool(reused), "first_emitted_ids": result["tokens"],
            "tokenizer_s": tokenizer_s, "engine_ttft_s": result["ttft_s"], "ttft_s": first_s,
            "request_wall_s": completed - start, "admitted": prefix in after - before,
            "admission_rejected": cache.budget > 0 and not reused and prefix not in after,
            "evicted": sorted(prefix_names[key] for key in before - after),
            "retained_bytes_by_session": {prefix_names[key]: snap.nbytes for key, snap in cache.entries.items()},
            "retained_lru_to_mru": [prefix_names[key] for key in cache.entries],
            "payload_bytes": cache.payload_bytes, "codec_table_bytes": cache.codec.table_bytes,
        })
    return trials


def aggregate(trials):
    hits = sum(r["hit"] for r in trials)
    reused = sum(r["reused_tokens"] for r in trials)
    total = sum(r["prompt_tokens"] for r in trials)
    times = [r["ttft_s"] for r in trials]
    return {
        "requests": len(trials), "hits": hits, "hit_fraction": hits / len(trials),
        "prompt_tokens": total, "reused_tokens": reused, "reused_fraction_of_all_prompt_tokens": reused / total,
        "admissions": sum(r["admitted"] for r in trials),
        "rejections": sum(r["admission_rejected"] for r in trials),
        "evictions": sum(len(r["evicted"]) for r in trials),
        "peak_retained_bytes_including_table": max(r["payload_bytes"] + r["codec_table_bytes"] for r in trials),
        "total_ttft_s": sum(times), "mean_ttft_ms": 1000 * statistics.mean(times),
        "median_ttft_ms": 1000 * statistics.median(times), "max_ttft_ms": 1000 * max(times),
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(args):
    # Trace inspection uses only a local tokenizer. Defer MLX until a real run.
    from mlx import core as mx
    from engine import Engine
    from prefix_cache import Dense, PrefixCache, Rotated3

    engine = Engine(args.model, str(args.adapter) if args.adapter else None)
    requests, prefix_names, description = trace(engine.tokenizer, args.seed)
    args_model = engine.model.args
    codecs = {"dense": Dense(), "rotated3": Rotated3(args_model.hidden_size // args_model.num_attention_heads)}
    if max(r["prompt_tokens"] + 1 for r in requests) > engine.max_context:
        raise ValueError("Trace exceeds the model's supported context")

    # Warm both miss/admission and hit/reconstruction code paths. Release these
    # entries before measurement. The single model and its adapter stay resident.
    first = requests[0]
    warm_tokens = tokenize(engine.tokenizer, first["chat"], generation=True)
    for codec in codecs.values():
        engine.prefixes = PrefixCache(512 * 2**20, codec)
        for expected in (0, len(first["prefix"])):
            response = engine.generate(warm_tokens, 1, prefix_length=len(first["prefix"]))
            if response["reused_tokens"] != expected:
                raise RuntimeError("Codec warmup failed to exercise the expected cache path")

    conditions = [("dense", 0)] + [(name, size) for size in args.budgets_mib for name in codecs]
    random.Random(args.seed + 1).shuffle(conditions)
    measurements = []
    for name, size in conditions:
        cache = PrefixCache(size * 2**20, codecs[name])
        samples = measure(engine, cache, requests, prefix_names)
        summary = aggregate(samples)
        measurements.append({"codec": name, "budget_mib": size, "summary": summary, "samples": samples})
        print(f"{name:8} {size:3} MiB  hits {summary['hits']:2}/{len(samples)}  "
              f"evictions {summary['evictions']:2}  total TTFT {summary['total_ttft_s']:.2f} s", flush=True)

    cold = next(m for m in measurements if m["budget_mib"] == 0)
    for m in measurements:
        m["summary"]["cold_total_ttft_over_condition_total_ttft"] = (
            cold["summary"]["total_ttft_s"] / m["summary"]["total_ttft_s"]
        )
        m["summary"]["first_emitted_ids_matching_cold"] = sum(
            a["first_emitted_ids"] == b["first_emitted_ids"] for a, b in zip(m["samples"], cold["samples"])
        )
    return {
        "completed_utc": datetime.now(timezone.utc).isoformat(), "device": mx.device_info()["device_name"],
        "runtime_versions": {pkg: version(pkg) for pkg in ("mlx", "mlx-lm", "transformers")},
        "model_weights_sha256": digest(args.model / "model.safetensors"),
        "adapter_weights_sha256": digest(args.adapter / "adapters.safetensors") if args.adapter else None,
        "prefill_chunk_tokens": engine.chunk, "max_new_tokens": 1, "warmup_requests_per_codec": 2,
        "condition_order_seed": args.seed + 1, "trace": description, "conditions": measurements,
        "scope": ("One deterministic 12-request development trace, one visit per condition. Timings include "
                  "live tokenization, lookup, admissions, evictions, and first-token computation after kernel warmup. "
                  "Budgets count retained KV tensor payload plus the active codec tables. Active attention KV, "
                  "codec scratch space, model weights, allocator reservations and Python metadata are external "
                  "to that budget. The output comparison covers one emitted token per request."),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(".models/qwen"))
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--budgets-mib", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results/working-set.json"))
    parser.add_argument("--trace-only", action="store_true", help="Print the tokenized workload on CPU and exit")
    args = parser.parse_args()
    if len(set(args.budgets_mib)) != len(args.budgets_mib) or min(args.budgets_mib) <= 0:
        parser.error("Budget sizes must be distinct positive MiB values (a cold zero-budget control is automatic)")
    if args.trace_only:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        _, _, plan = trace(tokenizer, args.seed)
        print(json.dumps(plan, indent=2))
        return
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.out)


if __name__ == "__main__":
    main()
