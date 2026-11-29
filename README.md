# Local SystemVerilog generation on Apple Silicon

This experiment asks two questions. Can a small adapter improve the functional correctness of a 7B code model on controller specifications? When several requests share a worked design, how much memory and first-token latency does reusing its attention keys and values save?

## Measured results

The adapted model passed **7 of 12** held-out Icarus tests. The frozen base passed **1 of 12**. Seven families improved and the tuned model lost the counter that the base had passed. In that case it assigned to a wire inside a procedural block, which Icarus rejected. Two other tuned generations reached the 768-token limit without completing a module. On the arbiter, the base asserted a grant before the first active clock edge. The tuned design delayed its first divergence until cycle 25. [Base outputs](results/evaluation-base.json) · [Tuned outputs](results/evaluation-tuned.json)

A supplementary Yosys check allows inputs and reset to change between clock edges. It found a specific failure in the one base-model counter that passed the original simulation. When reset rose during the high phase of cycle seven, the reference held its count while the generated counter cleared immediately. Icarus reproduced this counterexample. Across all 12 tasks, **zero base designs and seven tuned designs passed both Icarus and the phase-aware 12-cycle proof**. Yosys alone proved eight tuned designs, including the counter that Icarus rejected at elaboration. [Phase-check base report](results/phase-evaluation-base.json) · [Phase-check tuned report](results/phase-evaluation-tuned.json)

The adapter contains 360,448 trainable parameters. The native run completed all 72 updates. The largest kernel-reported process footprint observed during training was **8.01 GB** on a 24 GiB M4 Pro. The footprint monitor joined the run after training began and read the operating system's process-lifetime high-water counter every two seconds until exit. [Training log](results/training.log) · [Footprint samples](results/training-footprint.csv) · [Adapter](adapter)

For a 724-token shared prefix, the following measurements cover four development prompts and three timing repetitions per prompt. The first-token timings below exclude tokenization. Retained size includes codec tables.

| Prefix policy | Median first token | Median decode rate | Retained prefix | Mean body loss |
| --- | ---: | ---: | ---: | ---: |
| Recompute | 2,467 ms | 51.0 tokens/s | 0 MiB | 0.0371 |
| Dense reuse | 638 ms | 52.1 tokens/s | 39.59 MiB | 0.0371 |
| Three-bit reuse | 650 ms | 52.1 tokens/s | 7.80 MiB | 0.1217 |

Dense reuse cut median first-token latency by 74% on this repeated-prefix workload. Three-bit storage reduced retained bytes by a factor of 5.08 compared with dense storage. All four 16-token continuations matched native greedy generation under each policy. Those short continuations mostly reproduce supplied interfaces. Scoring the subsequent implementation bodies showed that compression raised the mean negative log likelihood in nats per token, with equal weight per design. Decode throughput changed little because the runtime reconstructs the prefix before ordinary attention. These timings come from one machine and one workload. [Per-request timing and quality data](results/prefix.json)

In the four-session replay, the 64 MiB dense cache hit on 2 of 12 requests and spent 50.09 seconds cumulatively reaching the first token. Under the same budget, three-bit storage hit on all eight revisits and needed 25.85 seconds. With a 128 MiB dense budget, the access order repeatedly evicted the next session's prefix. It hit on zero requests. The uncached replay took 54.87 seconds. This single trace includes the cost of populating, compressing and evicting entries. [Raw working-set sweep](results/working-set.json)

![Cumulative first-token latency and cache hits at four memory budgets](results/working-set.png)

## Model and task

The base checkpoint is Qwen2.5-Coder-7B-Instruct in the MLX Community 4-bit conversion, with group size 64. Its original parameters stay frozen. MLX-LM trains rank-eight low-rank adapters on the query and value projections in the final four transformer blocks. The training configuration uses one pass over 72 examples, one example per update, and masks prompt tokens in the loss. The split has another 24 development families and 24 test families. The public model and data revisions and SHA-256 checks are in [prepare.py](prepare.py). [Qwen technical report](https://arxiv.org/abs/2409.12186) · [4-bit checkpoint](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit/tree/019cc73c45c770444708a6dd8690c66243cc5c80) · [MLX-LM](https://github.com/ml-explore/mlx-lm)

The examples derive from FNU Aditi's EquivSVA dataset, licensed under CC BY 4.0. This adaptation uses one canonical implementation per behavior family. The model receives a description, module interface and ordered behavioral specification. It must generate the complete RTL, including its implementation. The reference body, assertions and mutants are withheld from the prompt. The fixed partitions have disjoint family IDs and contain related controller designs. This is a translation task for specified circuits, with much more information than a prose-only design request. [Upstream data](https://huggingface.co/datasets/aditigupta/EquivSVA/tree/fe2158ac0ea3733e8696a2bd2a31025bab8ec60f) · [Dataset paper](https://arxiv.org/abs/2609.26751) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Functional evaluation

The evaluation takes one eligible family per category in lexical order. Four official test families use reserved SystemVerilog words as unescaped port names in the reference and are ineligible. Both models get one greedy generation per selected family, with the same 768-token cap. Icarus Verilog checks the elaborated interface and runs differential cycle traces. Each bench drives every input word, holds inputs to exercise multi-cycle behavior, and then applies reproducible pseudorandom stimuli and resets. Outputs are checked before and after rising edges and after falling edges. Finite traces can miss behaviors, so the scores describe these tests. The evaluator preserves the raw generations and first counterexamples. [Evaluation code](evaluate.py) · [Reference and mutation controls](results/evaluation-controls.json)

A separate Yosys SAT miter compares all primary outputs for the first 12 rising clock edges. It assumes defined initial register values, a synchronous reset on the first edge and freely varying defined inputs thereafter. The same checker found counterexamples for all 36 supplied mutants and verified all 48 reference variants within this bound. A bounded proof covers every input sequence under these assumptions during that horizon. [SAT check](bounded_check.py) · [Bounded controls](results/bounded-controls.json)

The edge-only miter supports synchronous state elements. It marked every base generation unsupported because they included asynchronous reset flops. The supplementary check preserves that behavior with Yosys clk2fflogic, drives explicit low and high phases, then replays SAT counterexamples through Icarus. All 48 eligible reference variants passed and all 36 deliberately faulty variants yielded replayable counterexamples. [Supplementary checker](phase_check.py) · [Phase controls](results/phase-controls.json)

## Inference runtime

MLX-LM supplies the checkpoint loader, Qwen layers, attention kernels and incremental KV layout. The runtime in this project implements chunked prefill, greedy decoding, longest matching prefix lookup, a byte-limited least-recently-used snapshot store, and a JSON Lines batch runner that groups requests with common token prefixes. Requests extend independent copies of retained prefixes. Cache hits reprocess the suffix and the final prompt token. [Engine](engine.py) · [Cache](prefix_cache.py) · [Philip Kiely, Inference Engineering, chapter 5](https://www.baseten.co/inference-engineering/book/05-techniques/)

Two snapshot formats can be selected. Dense snapshots retain keys and values in the model's activation type. The experimental three-bit format implements the mean-squared-error stage of TurboQuant v1. It normalizes each head vector, applies a seeded orthogonal rotation, encodes coordinates using a Lloyd–Max codebook for the sphere's marginal density, and packs eight codes into three bytes. Each vector also stores a 16-bit norm. This implementation compresses **retained prefixes** and reconstructs them on reuse. Active attention and newly generated KV use native precision. The paper also describes a second, inner-product correction stage and long-context retrieval evaluations. Those results belong to the paper. [Zandieh et al., TurboQuant v1](https://arxiv.org/abs/2504.19874v1)

The performance benchmark uses four development requests with one shared worked training example. It interleaves cold-prefix, dense-hit and compressed-hit requests under a fixed randomized order, recording first-token and decoding times separately. A cold prefix means the model is already loaded and its kernels are warm. A cache hit assumes the prefix has already been computed. Priming times are recorded separately. Quality checks include native greedy generation and teacher-forced loss over implementation-body tokens after the supplied header. Retained bytes count tensor payload and codec tables. The process also consumes memory for model weights, active KV, reconstruction, temporary buffers and runtime metadata.

A second benchmark replays 12 requests across four sessions. Each session shares two worked training designs and asks about three distinct development designs. It sweeps the same retained-memory budgets for the dense and compressed cache, records admissions and evictions, and includes miss costs in the timings. Its first-token latency includes tokenization. [Working-set sweep](working_set.py)

## Reproduce

Use Python 3.13 on an Apple Silicon Mac and install Yosys and Icarus Verilog (including vvp). From this directory:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py --model
python -m unittest -v test_prefix_runtime
./run.sh
```

To run the saved adapter locally, download the pinned base weights with the preparation command, then supply a single request or a batch file.

```sh
python engine.py --adapter adapter --max-tokens 256 'Write a four-bit saturating up-counter with synchronous reset in SystemVerilog.'
python engine.py --adapter adapter --batch requests.jsonl --codec rotated3 --budget-mib 128
```

Each batch row contains an optional ID, a chat history in the messages field, and an optional maximum output length. Include shared design context in the chat histories to enable reuse. Results return in input order with token IDs, wall times and prefix reuse counts.

```json
{"id":"counter","messages":[{"role":"user","content":"Write a four-bit saturating up-counter in SystemVerilog."}],"max_tokens":256}
```

To rerender the working-set figure, run `python plot_working_set.py` in an environment with Matplotlib installed.
