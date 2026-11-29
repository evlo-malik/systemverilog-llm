"""Single-stream greedy Qwen2 inference with request-scoped KV and shared prefixes."""
import argparse
import json
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from prefix_cache import Dense, PrefixCache, Rotated3


class Engine:
    def __init__(self, model_path, adapter_path=None, *, codec="dense", budget_mib=256, chunk=256):
        self.model, self.tokenizer = load(str(model_path), adapter_path=adapter_path)
        args = self.model.args
        if args.model_type != "qwen2":
            raise ValueError("This runtime supports Qwen2 checkpoints")
        if chunk < 1:
            raise ValueError("Prefill chunk must be positive")
        head_dim = args.hidden_size // args.num_attention_heads
        if codec not in ("dense", "rotated3"):
            raise ValueError(f"Unknown prefix format {codec}")
        self.prefixes = PrefixCache(int(budget_mib * 2**20), Dense() if codec == "dense" else Rotated3(head_dim))
        self.chunk = chunk
        self.max_context = args.max_position_embeddings

    def _prefill(self, tokens, start, end, cache):
        for pos in range(start, end, self.chunk):
            part = mx.array(tokens[pos:min(pos + self.chunk, end)])[None]
            self.model(part, cache=cache)
            mx.eval([layer.state for layer in cache])

    def _start(self, prompt_tokens, prefix_length):
        tokens = tuple(int(t) for t in prompt_tokens)
        if not tokens or not 0 <= prefix_length < len(tokens):
            raise ValueError("A request needs at least one token after the prefix")
        reused, cache = self.prefixes.lookup(tokens)
        if cache is None:
            cache = make_prompt_cache(self.model)
        pos = reused
        if pos < prefix_length and self.prefixes.budget > 0:
            self._prefill(tokens, pos, prefix_length, cache)
            self.prefixes.store(tokens[:prefix_length], cache)
            pos = prefix_length
        self._prefill(tokens, pos, len(tokens) - 1, cache)
        logits = self.model(mx.array([[tokens[-1]]]), cache=cache)[:, -1, :]
        return logits, cache, reused

    def generate(self, prompt_tokens, max_tokens=256, *, prefix_length=0):
        if max_tokens <= 0 or len(prompt_tokens) + max_tokens > self.max_context:
            raise ValueError("Requested generation exceeds the model context or has no output budget")
        started = perf_counter()
        logits, cache, reused = self._start(prompt_tokens, prefix_length)
        next_id = int(mx.argmax(logits, axis=-1).item())
        first = perf_counter()
        generated = []
        while next_id not in self.tokenizer.eos_token_ids and len(generated) < max_tokens:
            generated.append(next_id)
            if len(generated) == max_tokens:
                break
            logits = self.model(mx.array([[next_id]]), cache=cache)[:, -1, :]
            next_id = int(mx.argmax(logits, axis=-1).item())
        finished = perf_counter()
        return {"text": self.tokenizer.decode(generated), "tokens": generated,
                "prompt_tokens": len(prompt_tokens), "reused_tokens": reused,
                "ttft_s": first - started, "generation_s": finished - first,
                "total_s": finished - started, "prefix_payload_bytes": self.prefixes.payload_bytes}


def run_batch(engine, requests, default_max_tokens):
    """Run adjacent shared-prefix requests together, then restore input order."""
    prompts = []
    for row in requests:
        prompts.append(engine.tokenizer.apply_chat_template(
            row["messages"], tokenize=True, return_dict=False, add_generation_prompt=True))
    order = sorted(range(len(prompts)), key=prompts.__getitem__)
    replies = [None] * len(order)
    for pos, index in enumerate(order):
        ids = prompts[index]
        prefix = 0
        if pos + 1 < len(order):
            following = prompts[order[pos + 1]]
            for left, right in zip(ids[:-1], following[:-1]):
                if left != right:
                    break
                prefix += 1
        # Tiny common chat-template fragments rarely repay a snapshot.
        prefix = prefix if prefix >= 32 else 0
        reply = engine.generate(ids, max_tokens=requests[index].get("max_tokens", default_max_tokens),
                                prefix_length=prefix)
        replies[index] = {"id": requests[index].get("id", index), **reply}
    return replies


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--batch", help="JSON Lines of {id, messages, max_tokens?}")
    parser.add_argument("--model", default=".models/qwen")
    parser.add_argument("--adapter")
    parser.add_argument("--max-tokens", default=256, type=int)
    parser.add_argument("--codec", choices=("dense", "rotated3"), default="dense")
    parser.add_argument("--budget-mib", type=float, default=256)
    args = parser.parse_args()
    if (args.prompt is None) == (args.batch is None):
        parser.error("Supply a prompt or a batch file")
    engine = Engine(args.model, args.adapter, codec=args.codec, budget_mib=args.budget_mib)
    if args.batch:
        with open(args.batch) as batch:
            requests = [json.loads(line) for line in batch if line.strip()]
        for result in run_batch(engine, requests, args.max_tokens):
            print(json.dumps(result))
    else:
        messages = [{"role": "user", "content": args.prompt}]
        tokens = engine.tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True)
        print(json.dumps(engine.generate(tokens, args.max_tokens), indent=2))
