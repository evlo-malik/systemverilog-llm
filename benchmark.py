"""Compare prefix policies on identical few-shot engineering prompts."""
import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import stream_generate

from engine import Engine
from prefix_cache import Dense, PrefixCache, Rotated3
from prepare import canonical, messages


def chat_tokens(tokenizer, chat):
    return tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_dict=False)


def common_prefix(sequences):
    return next((i for i, col in enumerate(zip(*sequences)) if len(set(col)) != 1),
                min(map(len, sequences)))


def teacher_loss(engine, prompt, target, skip=0):
    """Accumulate conditional loss after the supplied interface, in bounded chunks."""
    if not 0 <= skip < len(target):
        raise ValueError("Need at least one scored target")
    logits, cache, reused = engine._start(prompt, 0)
    total = 0.0
    for start in range(0, len(target), 128):
        end = min(start + 128, len(target))
        block = target[start:end]
        if len(block) > 1:
            following = engine.model(mx.array([block[:-1]]), cache=cache)
            predictions = mx.concatenate([logits[:, None, :], following], axis=1)
        else:
            predictions = logits[:, None, :]
        omit = max(0, skip - start)
        if omit < len(block):
            losses = nn.losses.cross_entropy(predictions[:, omit:, :].astype(mx.float32),
                                              mx.array([block[omit:]]), reduction="sum")
            total += losses.item()
        if end < len(target):
            logits = engine.model(mx.array([[block[-1]]]), cache=cache)[:, -1, :]
    return total / (len(target) - skip), reused


def run(model_path, adapter, repeats):
    engine = Engine(model_path, adapter)
    examples = messages(canonical("train")[0])
    rows = []
    seen_categories = set()
    for row in sorted(canonical("dev"), key=lambda r: r["family_id"]):
        if row["category"] not in seen_categories:
            rows.append(row)
            seen_categories.add(row["category"])
        if len(rows) == 4:
            break
    prompts = [chat_tokens(engine.tokenizer, examples + messages(r)[:1]) for r in rows]
    prefix = common_prefix(prompts)
    targets = []
    header_lengths = []
    for row, prompt in zip(rows, prompts):
        chat = examples + messages(row)
        complete = engine.tokenizer.apply_chat_template(chat, tokenize=True, return_dict=False)
        assert complete[:len(prompt)] == prompt
        target = complete[len(prompt):]
        eos = next((j for j, token in enumerate(target) if token in engine.tokenizer.eos_token_ids), len(target))
        targets.append(target[:eos])
        # Skip through the token containing the end of the supplied module header.
        header_lengths.append(next(j for j in range(1, eos) if ");" in engine.tokenizer.decode(target[:j])))
    head_dim = engine.model.args.hidden_size // engine.model.args.num_attention_heads
    caches = {"cold": PrefixCache(0, Dense()), "dense": PrefixCache(256 * 2**20, Dense()),
              "rotated3": PrefixCache(256 * 2**20, Rotated3(head_dim))}
    # Warm model/kernel dispatch before recording any condition.
    engine.generate(prompts[0], 8)
    primes = {}
    for name in ("dense", "rotated3"):
        engine.prefixes = caches[name]
        priming = engine.generate(prompts[0], 1, prefix_length=prefix)
        primes[name] = priming["ttft_s"]
    records = []
    schedule = [(condition, i) for condition in caches for i in range(len(rows))] * repeats
    random.Random(42).shuffle(schedule)
    for name, i in schedule:
        engine.prefixes = caches[name]
        result = engine.generate(prompts[i], 16)
        assert result["reused_tokens"] == (0 if name == "cold" else prefix)
        records.append(dict(condition=name, case=rows[i]["family_id"],
                            token_ids=result["tokens"], ttft_s=result["ttft_s"],
                            generation_s=result["generation_s"], total_s=result["total_s"]))
    quality = []
    native = {}
    for i, (row, prompt, target) in enumerate(zip(rows, prompts, targets)):
        # MLX-LM's own greedy generator independently checks the custom loop.
        native_ids = [step.token for step in stream_generate(engine.model, engine.tokenizer, prompt=prompt, max_tokens=16)
                      if step.finish_reason != "stop"]
        native[row["family_id"]] = native_ids
        for name, cache in caches.items():
            engine.prefixes = cache
            loss, reused = teacher_loss(engine, prompt, target, skip=header_lengths[i])
            outputs = [r["token_ids"] for r in records if r["case"] == row["family_id"] and r["condition"] == name]
            quality.append(dict(condition=name, case=row["family_id"], target_tokens=len(target) - header_lengths[i], header_tokens_skipped=header_lengths[i],
                                target_nll=loss, reused_tokens=reused,
                                same_as_native=all(ids == native_ids for ids in outputs)))
    summary = {}
    for name, cache in caches.items():
        trials = [r for r in records if r["condition"] == name]
        checks = [r for r in quality if r["condition"] == name]
        summary[name] = dict(median_ttft_ms=1000 * statistics.median(r["ttft_s"] for r in trials),
                             median_decode_tokens_s=statistics.median((len(r["token_ids"]) - 1) / r["generation_s"] for r in trials),
                             packed_prefix_bytes=cache.payload_bytes, codec_table_bytes=cache.codec.table_bytes,
                             mean_target_nll=statistics.mean(r["target_nll"] for r in checks),
                             native_matching_continuations=sum(r["same_as_native"] for r in checks))
    with (Path(model_path) / "model.safetensors").open("rb") as weights:
        weight_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    return dict(device=mx.device_info()["device_name"], repeats=repeats,
                model_sha256=weight_hash,
                prefix_tokens=prefix, full_prompt_lengths=list(map(len, prompts)),
                prime_request_ttft_s=primes, summary=summary, quality=quality, native=native, trials=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=".models/qwen")
    parser.add_argument("--adapter", default="adapter")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="results/prefix.json", type=Path)
    args = parser.parse_args()
    report = run(args.model, args.adapter, args.repeats)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
