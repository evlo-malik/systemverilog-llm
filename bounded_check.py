"""Bounded sequential equivalence for the held-out specification-to-RTL tasks.

    python bounded_check.py controls
    python bounded_check.py results/evaluation-base.json
    python bounded_check.py results/evaluation-tuned.json

Requires Yosys with the built-in SAT pass. The first active edge sees reset=1.
The outputs must match after each of 12 rising edges, for all defined primary
input sequences and all defined initial register states. The reset input may be
reasserted after the first edge. This is a finite-horizon, clocked-RTL result.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import tempfile

from evaluate import MODULE, ROOT, Rejected, digest, extract, interface, invoke, save_report, select_cases
from prepare import REVISION, read_rows

EDGES = 12
SUCCESS = "SAT proof finished - no model found: SUCCESS!"
FAILURE = "SAT proof finished - model found: FAIL!"


def synthesize(raw, expected, alias, spec, cwd):
    # Compile each side independently. A generated design cannot call the gold
    # module. Only the top module name is changed, so both can coexist later.
    try:
        _, src = extract(raw, expected)
    except Rejected as error:
        return {"status": "rejected", "detail": str(error)}
    if re.search(r"\(\*\s*[A-Za-z_]", src):
        return {"status": "unsupported", "detail": "RTL synthesis attributes are outside this task"}
    src = MODULE.sub(f"module {alias}", src, count=1)
    (cwd / f"{alias}.sv").write_text(src)
    script = (f"read_verilog -noautowire -sv {alias}.sv; hierarchy -check -top {alias}; "
              f"proc; check -assert; write_json {alias}.json")
    rc, log = invoke(["yosys", "-T", "-Q", "-p", script], cwd)
    if rc:
        return {"status": "synthesis_error", "returncode": rc, "detail": log[-1300:]}
    modules = json.loads((cwd / f"{alias}.json").read_text())["modules"]
    if set(modules) != {alias}:
        return {"status": "unsupported", "detail": "expected one self-contained module"}
    module = modules[alias]
    ports = {p: (v["direction"].upper(), len(v["bits"])) for p, v in module["ports"].items()}
    if ports != interface(spec):
        return {"status": "interface_error", "ports": ports}
    clk = module["ports"]["clk"]["bits"]
    for net in module["netnames"].values():
        if "init" in net.get("attributes", {}):
            return {"status": "unsupported", "detail": "explicit initialization constrains the arbitrary initial state"}
    # The Yosys SAT pass advances every DFF one step. Verify that this
    # abstraction really denotes the same rising clock edge in both designs.
    for cell in module["cells"].values():
        kind, wires = cell["type"], cell["connections"]
        if kind == "$dff":
            if wires["CLK"] != clk or int(cell["parameters"]["CLK_POLARITY"], 2) != 1:
                return {"status": "unsupported", "detail": "state element has a different clock or edge"}
        elif (not kind.startswith("$") or
              kind.startswith(("$dff", "$sdff", "$adff", "$aldff", "$dlatch", "$adlatch",
                               "$ff", "$sr", "$mem", "$any", "$all", "$assert", "$assume", "$cover"))):
            return {"status": "unsupported", "detail": f"unsupported state or formal cell {kind}"}
        for port, bits in wires.items():
            if clk[0] in bits and (kind, port) != ("$dff", "CLK"):
                return {"status": "unsupported", "detail": "clock also used as data"}
    if any(clk[0] in p["bits"] for p in module["ports"].values() if p["direction"] == "output"):
        return {"status": "unsupported", "detail": "clock directly drives an output"}
    return None


def miter(spec):
    ports = interface(spec)
    inputs = [p for p in ports if ports[p][0] == "INPUT"]
    outputs = spec["outputs"]
    width = sum(ports[p][1] for p in outputs)
    declarations = [f"input [{ports[p][1]-1}:0] {p}" for p in inputs]
    declarations.extend([f"output [{width-1}:0] gold_output, dut_output", "output equal_output"])
    lines = ["module compare(" + ", ".join(declarations) + ");"]
    for alias in ("gold", "dut"):
        conns = [f".{p}({p})" for p in inputs]
        for p in outputs:
            lines.append(f"wire [{ports[p][1]-1}:0] {alias}_{p};")
            conns.append(f".{p}({alias}_{p})")
        lines.append(f"{alias} u_{alias}(" + ", ".join(conns) + ");")
        lines.append(f"assign {alias}_output = {{" + ", ".join(f"{alias}_{p}" for p in outputs) + "};")
    return "\n".join(lines + ["assign equal_output = gold_output == dut_output;", "endmodule"])


def check(spec, reference, candidate, expected_name=None):
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp).resolve()
        invalid_gold = synthesize(reference, None, "gold", spec, cwd)
        if invalid_gold:
            raise ValueError(f"{spec['design_id']} invalid reference: {invalid_gold}")
        failure = synthesize(candidate, expected_name, "dut", spec, cwd)
        if failure:
            return failure
        (cwd / "compare.sv").write_text(miter(spec))
        # State at SAT step 1 precedes the reset edge. At step 2 we observe
        # the reset result. Step EDGES+1 observes the last edge in scope.
        script = (
            "read_json gold.json; read_json dut.json; read_verilog compare.sv; "
            "hierarchy -check -top compare; prep -flatten -top compare; check -assert; "
            f"sat -seq {EDGES+1} -set-def-inputs -set-init-def -set-at 1 rst 1 "
            "-prove-skip 1 -prove equal_output 1 -show-ports -dump_json witness.json -timeout 3"
        )
        rc, log = invoke(["yosys", "-Q", "-T", "-p", script], cwd)
        witness = cwd / "witness.json"
        if rc == 0 and log.count(SUCCESS) == 1 and FAILURE not in log and not witness.exists():
            return {"status": "proved_bounded", "yosys_verdict": SUCCESS}
        if rc == 0 and log.count(FAILURE) == 1 and SUCCESS not in log and witness.is_file():
            signals = {}
            for step, port, value in re.findall(r"^\s*(\d+)\s+\\(\w+)\s+\S+\s+\S+\s+([01xz]+)\s*$", log, re.M):
                signals.setdefault(int(step), {})[port] = value
            for step, words in sorted(signals.items()):
                if step < 2 or words.get("equal_output") == "1":
                    continue
                gold, dut = words["gold_output"], words["dut_output"]
                if gold == dut:
                    continue
                return {
                    "status": "counterexample" if set(gold + dut) <= {"0", "1"} else "undefined_output",
                    "yosys_verdict": FAILURE, "first_different_edge_in_witness": step - 1,
                    "gold_output": gold, "dut_output": dut, "wavejson": json.loads(witness.read_text()),
                }
        return {"status": "inconclusive", "returncode": rc, "detail": log[-1600:]}


def read_trials(path, cases):
    report = json.loads(path.read_text())
    if report["mode"] != "model" or not report["complete"]:
        raise ValueError("expected a completed model evaluation")
    trials = {c["family_id"]: c for c in report["cases"]}
    ids = {row["family_id"] for row, _ in cases}
    if set(trials) != ids or len(report["cases"]) != len(ids):
        raise ValueError("model evaluation case list differs from the preselected cases")
    for row, _ in cases:
        if trials[row["family_id"]]["reference_sha256"] != digest(row["rtl"]):
            raise ValueError("evaluation and bounded check use different gold RTL")
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="'controls' or a completed model evaluation JSON")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cases, exclusions = select_cases(*[read_rows(s) for s in ("test", "train", "dev")])
    controls = args.input == "controls"
    version = subprocess.check_output(["yosys", "-V"], text=True).strip()
    path = None if controls else Path(args.input)
    trials = {} if controls else read_trials(path, cases)
    out = args.out or ROOT / "results" / ("bounded-controls.json" if controls else f"bounded-{path.stem}.json")
    report = {
        "complete": False, "mode": "controls" if controls else "generated",
        "source_file": None if controls else path.name,
        "source_sha256": None if controls else digest(path.read_text()),
        "dataset_revision": REVISION, "yosys_version": version, "rising_edges": EDGES,
        "assumptions": "Arbitrary defined initial registers. Reset high at the first edge. "
                       "Defined data inputs vary freely. Reset may vary freely after the first edge. "
                       "Check every output at edges 1 through 12. Single positive-edge clock.",
        "reserved_port_exclusions": exclusions, "cases": [],
    }
    for row, variants in cases:
        rtl = row["rtl"]
        name = extract(rtl)[0]
        spec = json.loads(row["spec_json"])
        case = {"family_id": row["family_id"], "category": row["category"], "reference_sha256": digest(rtl),
                "output_bit_order_msb_first": spec["outputs"]}
        if controls:
            case["references"] = {r["rtl_variant"]: check(spec, rtl, r["rtl"]) for r in variants}
            case["mutants"] = {key: check(spec, rtl, src)
                               for key, src in sorted(json.loads(row["mutants_json"]).items())}
        else:
            raw = trials[row["family_id"]]["raw_text"]
            case["source_sha256"] = digest(raw)
            case["result"] = check(spec, rtl, raw, name)
        report["cases"].append(case)
        save_report(out, report)
        print(row["family_id"], "checked controls" if controls else case["result"]["status"], flush=True)
    if controls:
        for group in ("references", "mutants"):
            report[group + "_counts"] = dict(Counter(
                t["status"] for case in report["cases"] for t in case[group].values()))
    else:
        report["result_counts"] = dict(Counter(case["result"]["status"] for case in report["cases"]))
    report["complete"] = True
    save_report(out, report)
    print(out)
    if controls and (report["references_counts"] != {"proved_bounded": 48}
                     or report["mutants_counts"] != {"counterexample": 36}):
        raise SystemExit("Inspect bounded controls before interpreting generated results")


if __name__ == "__main__":
    main()
