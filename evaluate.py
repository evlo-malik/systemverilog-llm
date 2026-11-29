"""Score specification-to-RTL generation with reset-aware Icarus simulation.

python evaluate.py controls
python evaluate.py model --model .models/... --label base
python evaluate.py model --model .models/... --adapter adapters --label tuned

Each candidate runs separately from the reference. A pass means agreement on
the sampled traces, not a proof of equivalence. Only one complete module is
accepted. The runner preserves raw model text and every failed attempt.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import random
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MODULE = re.compile(r"\bmodule\s+([a-zA-Z_][\w$]*)\b")
SEED = 731
RANDOM_CYCLES = 384
HOLD_CYCLES = 12
UNSAFE = re.compile(r"[`\x22\\]|\b(?:import|export|extern|bind|force|primitive|program|config)\b")
PURE_FUNCTIONS = {"$bits", "$clog2", "$countones", "$isunknown", "$onehot", "$onehot0", "$signed", "$unsigned"}


class Rejected(Exception):
    """Generated output falls outside the single-module synthesis task."""


def digest(data):
    return sha256(data.encode()).hexdigest()


def extract(source, expected=None):
    # Accept a prose wrapper or code fence, but never stitch multiple blocks,
    # repair names, complete truncated output, or otherwise fix the logic.
    if len(source) > 48_000:
        raise Rejected("response exceeds source limit")
    source = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
    modules = list(MODULE.finditer(source))
    ends = list(re.finditer(r"\bendmodule\b", source))
    if len(modules) != 1 or len(ends) != 1 or ends[0].start() < modules[0].end():
        raise Rejected("expected one complete module")
    name = modules[0][1]
    if expected is not None and name != expected:
        raise Rejected(f"expected module {expected}, got {name}")
    code = source[modules[0].start():ends[0].end()]
    # Module contents go into their own file. Simulator directives, strings,
    # DPI, VPI tasks, delays, and cross-scope references have no role here.
    if UNSAFE.search(code) or re.search(r"#(?!\s*\()|\b[A-Za-z_]\w*\s*\.\s*[A-Za-z_]", code):
        raise Rejected("unsupported directive, string, timing or external construct")
    if set(re.findall(r"\$[\w$]+", code)) - PURE_FUNCTIONS:
        raise Rejected("unsupported system function or task")
    return name, code


def select_cases(rows, train, dev):
    test_ids = {r["family_id"] for r in rows}
    if test_ids & {r["family_id"] for r in itertools.chain(train, dev)}:
        raise ValueError("upstream split is not family-ID-disjoint")
    families = defaultdict(list)
    for row in rows:
        families[row["family_id"]].append(row)
    by_category = defaultdict(list)
    exclusions = {}
    for family, variants in sorted(families.items()):
        row = next(r for r in variants if r["rtl_variant"].startswith("canonical_"))
        spec = json.loads(row["spec_json"])
        reserved = {"release", "use"} & set(spec["inputs"] + spec["outputs"])
        if reserved:
            exclusions[family] = f"reference uses a reserved SystemVerilog keyword as a bare port: {sorted(reserved)}"
            continue
        by_category[row["category"]].append((row, variants))
    cases = [group[0] for _, group in sorted(by_category.items())]
    if len(cases) != 12:
        raise ValueError("expected 12 distinct categories")
    return cases, exclusions


def interface(spec):
    widths = spec.get("signal_widths", {})
    inputs = ["clk", "rst", *spec["inputs"]]
    if (spec["clock"]["name"], spec["clock"]["edge"]) != ("clk", "posedge"):
        raise ValueError("unsupported clock")
    if (spec["reset"]["name"], spec["reset"]["active"], spec["reset"]["synchronous"]) != ("rst", "high", True):
        raise ValueError("unsupported reset")
    return {name: ("INPUT" if name in inputs else "OUTPUT", widths.get(name, 1))
            for name in inputs + spec["outputs"]}


def stimuli(spec):
    ports = interface(spec)
    width = sum(ports[p][1] for p in spec["inputs"])
    # Enumerate complete input words, holding each long enough for counters
    # and watchdogs to advance repeatedly. Random transitions follow.
    values = list(range(1 << width))
    rng = random.Random(f"{SEED}:{spec['design_id']}")
    rng.shuffle(values)
    patterns = [(1, 0)]
    patterns.extend((0, word) for word in values for _ in range(HOLD_CYCLES))
    patterns.extend((int(i % 79 == 0), rng.randrange(1 << width)) for i in range(RANDOM_CYCLES))
    return [f"{rst}{word:0{width}b}" for rst, word in patterns]


def bench(spec, name, n):
    ports = interface(spec)
    lines = ["module evaluator_bench;"]
    for port, (direction, width) in ports.items():
        kind = "reg" if direction == "INPUT" else "wire"
        lines.append(f"  {kind} [{width-1}:0] {port};")
    conn = ", ".join(f".{p}({p})" for p in ports)
    inputs = ["rst"] + spec["inputs"]
    width = sum(ports[p][1] for p in inputs)
    output = "{" + ",".join(spec["outputs"]) + "}"
    input_bus = "{" + ",".join(inputs) + "}"
    lines.extend([
        f"  {name} candidate({conn});",
        f"  reg [{width-1}:0] vectors [0:{n-1}];",
        "  integer i;",
        "  initial begin",
        '    $readmemb("vectors.mem", vectors);',
        "    clk = 0;",
        f"    for (i=0; i<{n}; i=i+1) begin",
        f"      {input_bus} = vectors[i];",
        f'      #2; if (i != 0) $display("T %0d pre %b", i, {output});',
        f'      clk = 1; #2; $display("T %0d rise %b", i, {output});',
        f'      clk = 0; #2; $display("T %0d fall %b", i, {output});',
        "    end", "    $finish;", "  end", "endmodule",
    ])
    return "\n".join(lines)


def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (4, 5))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (768 << 20, 768 << 20))


def invoke(args, cwd):
    exe = shutil.which(args[0])
    if not exe:
        raise RuntimeError(f"{args[0]} executable required on PATH")
    args = [exe, *args[1:]]
    env = {"PATH": os.environ["PATH"], "TMPDIR": str(cwd), "LC_ALL": "C"}
    # The reference and the generated DUT are simulated in separate temporary
    # directories. On the project Mac, Seatbelt also confines all executable
    # file writes to that directory and denies network access.
    if sys.platform == "darwin":
        profile = f"""(version 1)(deny default)(allow process*)(allow sysctl-read)
(allow mach-lookup)(allow file-read*)(allow file-map-executable)
(deny file-read* (subpath "/Users") (subpath "/System/Volumes/Data/Users") (subpath "/Volumes"))
(allow file-write* (subpath "{cwd}") (literal "/dev/null"))"""
        args = ["/usr/bin/sandbox-exec", "-p", profile, *args]
    log = cwd / "command.log"
    with log.open("wb") as fd:
        proc = subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=fd, stderr=subprocess.STDOUT,
                                start_new_session=True, preexec_fn=limits)
        try:
            code = proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return -1, "wall-clock timeout"
    return code, log.read_text(errors="replace")[:600_000]


def simulate(spec, vectors, source, expected_name=None):
    try:
        name, code = extract(source, expected_name)
    except Rejected as error:
        return {"status": "rejected", "detail": str(error)}, []
    with tempfile.TemporaryDirectory() as temp:
        cwd = Path(temp).resolve()
        (cwd / "dut.sv").write_text(code + "\n")
        (cwd / "bench.sv").write_text(bench(spec, name, len(vectors)))
        (cwd / "vectors.mem").write_text("\n".join(vectors) + "\n")
        rc, log = invoke(["iverilog", "-g2012", "-s", "evaluator_bench", "-o", "model", "dut.sv", "bench.sv"], cwd)
        if rc:
            return {"status": "compile_error", "detail": log[:700]}, []
        # Icarus exposes elaborated name, direction and width in its VVP
        # output. Named binding alone silently pads widths and allows extras.
        netlist = (cwd / "model").read_text()
        ports = {p: (kind, int(w)) for kind, w, p in re.findall(
            r'\.port_info \d+ /(\w+) (\d+) "(\w+)";', netlist)}
        if ports != interface(spec):
            return {"status": "interface_error", "elaborated_ports": ports}, []
        rc, log = invoke(["vvp", "-n", "model"], cwd)
        if rc:
            return {"status": "simulation_error", "detail": log[:700]}, []
    trace = re.findall(r"^T (\d+) (pre|rise|fall) ([01xz]+)$", log, re.M)
    if len(trace) != 3 * len(vectors) - 1:
        return {"status": "simulation_error", "detail": "incomplete trace"}, []
    return {"status": "compiled"}, trace


def check(spec, vectors, src, gold, expected_name=None):
    outcome, trace = simulate(spec, vectors, src, expected_name)
    if outcome["status"] != "compiled":
        return outcome
    for expected, actual in zip(gold, trace, strict=True):
        if expected != actual:
            cycle, phase, bits = expected
            return {"status": "mismatch", "cycle": int(cycle), "phase": phase,
                    "inputs_reset_first": vectors[int(cycle)],
                    "expected_output_bits": bits, "actual_output_bits": actual[2]}
    return {"status": "pass", "samples": len(trace)}


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["controls", "model"])
    parser.add_argument("--model")
    parser.add_argument("--adapter")
    parser.add_argument("--label")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "model" and (not args.model or not args.label):
        parser.error("model mode requires --model and --label")
    from prepare import messages, read_rows

    cases, exclusions = select_cases(*[list(read_rows(s)) for s in ("test", "train", "dev")])
    engine = None
    if args.mode == "model":
        from engine import Engine
        engine = Engine(args.model, adapter_path=args.adapter)
    path = args.out or ROOT / "results" / f"evaluation-{args.label or 'controls'}.json"
    report = {
        "mode": args.mode, "label": args.label, "model": args.model, "adapter": args.adapter,
        "generation_token_cap": args.max_tokens if engine else None,
        "selection": "first family ID lexicographically in each official test category with legal ports",
        "reserved_port_exclusions": exclusions, "seed": SEED, "hold_cycles_per_word": HOLD_CYCLES,
        "random_cycles": RANDOM_CYCLES, "iverilog": subprocess.run(
            ["iverilog", "-V"], capture_output=True, text=True, check=True).stdout.splitlines()[0],
        "cases_planned": len(cases), "cases": [], "complete": False,
    }
    for row, variants in cases:
        spec = json.loads(row["spec_json"])
        vectors = stimuli(spec)
        name, _ = extract(row["rtl"])
        status, gold = simulate(spec, vectors, row["rtl"])
        if status["status"] != "compiled" or any(set(b) - set("01") for _, _, b in gold):
            raise RuntimeError(f"invalid gold for {row['family_id']}: {status}")
        case = {
            "family_id": row["family_id"], "category": row["category"],
            "module": name, "input_order": ["rst", *spec["inputs"]], "output_order": spec["outputs"],
            "cycles": len(vectors), "samples": len(gold), "reference_sha256": digest(row["rtl"]),
            "vectors_sha256": digest("\n".join(vectors)), "gold_trace_sha256": digest(str(gold)),
        }
        if engine is None:
            case["references"] = {r["rtl_variant"]: check(spec, vectors, r["rtl"], gold) for r in variants}
            case["mutants"] = {name: check(spec, vectors, src, gold)
                               for name, src in sorted(json.loads(row["mutants_json"]).items())}
        else:
            prompt = messages(row)[:-1]
            tokens = engine.tokenizer.apply_chat_template(
                prompt, tokenize=True, add_generation_prompt=True, return_dict=False)
            generation = engine.generate(tokens, max_tokens=args.max_tokens)
            case.update({"prompt_messages": prompt, "prompt_tokens": len(tokens), "raw_text": generation["text"],
                         "generated_token_ids": list(generation["tokens"]),
                         "result": check(spec, vectors, generation["text"], gold, name)})
        report["cases"].append(case)
        save_report(path, report)
        print(row["family_id"], case["result"]["status"] if engine else "controls evaluated", flush=True)
    if engine is None:
        report["reference_counts"] = dict(Counter(
            trial["status"] for case in report["cases"] for trial in case["references"].values()))
        report["mutant_counts"] = dict(Counter(
            trial["status"] for case in report["cases"] for trial in case["mutants"].values()))
    else:
        report["result_counts"] = dict(Counter(case["result"]["status"] for case in report["cases"]))
    report["complete"] = True
    save_report(path, report)
    print(path)


if __name__ == "__main__":
    main()
