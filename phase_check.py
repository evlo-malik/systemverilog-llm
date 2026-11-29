"""Supplementary Yosys SAT check with explicit clock and input-change phases.

    python phase_check.py controls
    python phase_check.py results/evaluation-base.json
    python phase_check.py results/evaluation-tuned.json

clk2fflogic retains asynchronous resets. Inputs, including rst, can change
independently at low setup and at high hold. They are stable through both edges.
Compare all settled phases from the initial reset edge through falling edge 12.
"""
from collections import Counter
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

from bounded_check import EDGES, FAILURE, SUCCESS, miter, read_trials, synthesize
from evaluate import ROOT, digest, extract, interface, invoke, save_report, select_cases
from prepare import REVISION, read_rows

PHASES = ("low_setup", "post_rise", "high_drive", "post_fall")
LEVELS = (0, 1, 1, 0)
COMBINATIONAL = {
    "$add", "$sub", "$and", "$or", "$xor", "$xnor", "$not", "$neg", "$pos",
    "$reduce_and", "$reduce_or", "$reduce_xor", "$reduce_xnor", "$reduce_bool",
    "$logic_and", "$logic_or", "$logic_not", "$eq", "$eqx", "$ne", "$nex",
    "$lt", "$le", "$gt", "$ge", "$mux", "$pmux", "$bmux", "$bwmux",
    "$shl", "$shr", "$sshl", "$sshr", "$shift", "$shiftx",
}


def compile_side(src, expected, alias, spec, cwd):
    result = synthesize(src, expected, alias, spec, cwd)
    if result and result != {"status": "unsupported", "detail": "unsupported state or formal cell $adff"}:
        return result
    # The earlier positive-edge-only checker rejects $adff. Inspect *all*
    # elaborated cells even if it returned early at the first such cell.
    module = json.loads((cwd / f"{alias}.json").read_text())["modules"][alias]
    ports = module["ports"]
    if set(ports["clk"]["bits"]) & {b for p in ports.values() if p["direction"] == "output" for b in p["bits"]}:
        return {"status": "unsupported", "detail": "clock directly used as output"}
    for cell in module["cells"].values():
        kind, args, wires = cell["type"], cell["parameters"], cell["connections"]
        if kind in ("$dff", "$adff"):
            if wires["CLK"] != ports["clk"]["bits"] or int(args["CLK_POLARITY"], 2) != 1:
                return {"status": "unsupported", "detail": "different clock or edge"}
            if kind == "$adff" and (wires["ARST"] != ports["rst"]["bits"] or int(args["ARST_POLARITY"], 2) != 1):
                return {"status": "unsupported", "detail": "different asynchronous reset or polarity"}
        elif kind not in COMBINATIONAL:
            return {"status": "unsupported", "detail": f"cell outside the checked subset: {kind}"}
        if any(ports["clk"]["bits"][0] in bits for port, bits in wires.items() if port != "CLK"):
            return {"status": "unsupported", "detail": "clock used as data"}
    return None


def make_harness(spec):
    # The history register uses Yosys's formal microstep clock. It imposes
    # setup/hold at real edges without constraining either side's RTL state.
    src = miter(spec).replace("output equal_output", "output equal_output, output held")
    signals = ["rst", *spec["inputs"]]
    width = sum(interface(spec)[p][1] for p in signals)
    bus = "{" + ", ".join(signals) + "}"
    return src.removesuffix("endmodule") + f"""
reg [{width-1}:0] previous_inputs;
always @($global_clock) previous_inputs <= {bus};
assign held = ({bus} == previous_inputs);
endmodule
"""


def sat_command():
    constraints = []
    for index in range(4 * EDGES):
        phase = index % 4
        constraints.append(f"-set-at {index+1} clk {LEVELS[phase]}")
        if phase in (1, 3):
            constraints.append(f"-set-at {index+1} held 1")
    return ("read_json gold.json; read_json dut.json; read_verilog -formal compare.sv; "
            "hierarchy -check -top compare; prep -flatten -top compare; "
            "clk2fflogic -nopeepopt; opt_clean; check -assert; "
            f"sat -seq {4*EDGES} -set-def-inputs -set-init-def -set-at 1 rst 1 "
            + " ".join(constraints)
            + " -prove-skip 1 -prove equal_output 1 -show-ports -dump_json witness.json -timeout 3")


def read_witness(log, spec):
    per_step = {}
    matches = re.findall(r"^\s*(\d+)\s+\\(\w+)\s+\S+\s+\S+\s+([01xz]+)\s*$", log, re.M)
    for step, signal, value in matches:
        per_step.setdefault(int(step), {})[signal] = value
    records = []
    signal_order = ["clk", "rst", *spec["inputs"]]
    previous_word = None
    for step in range(1, 4 * EDGES + 1):
        ports = per_step[step]
        word = "".join(ports[n] for n in signal_order)
        phase = (step - 1) % 4
        if (set(word) - {"0", "1"} or int(word[0]) != LEVELS[phase]
            or (step == 1 and word[1] != "1")
            or (phase in (1, 3) and previous_word[1:] != word[1:])):
            raise ValueError("SAT witness violated the declared stimulus constraints")
        previous_word = word
        rec = {"step": step, "cycle": (step - 1) // 4 + 1, "phase": PHASES[phase], "inputs": word,
               "gold": ports["gold_output"], "dut": ports["dut_output"]}
        records.append(rec)
        if step >= 2 and ports["equal_output"] != "1" and rec["dut"] != rec["gold"]:
            return records
    raise ValueError("no differing observed outputs in SAT witness")


def replay(spec, steps, cwd):
    # Reference and candidate were compiled independently above. Their only
    # source change was an internal top-name alias. Drive the SAT witness in
    # Icarus and verify both concrete values at the reported divergence.
    decl = []
    ports = interface(spec)
    inputs = [p for p in ports if ports[p][0] == "INPUT"]
    for p in inputs:
        decl.append(f"reg [{ports[p][1]-1}:0] {p};")
    for alias in ("gold", "dut"):
        conns = [f".{p}({p})" for p in inputs]
        for p in spec["outputs"]:
            decl.append(f"wire [{ports[p][1]-1}:0] {alias}_{p};")
            conns.append(f".{p}({alias}_{p})")
        decl.append(f"{alias} u_{alias}(" + ",".join(conns) + ");")
    bus = "{" + ",".join(inputs) + "}"
    out = ["{" + ",".join(f"{alias}_{p}" for p in spec["outputs"]) + "}" for alias in ("gold", "dut")]
    body = []
    for sample in steps:
        word = sample["inputs"]
        body.append(f"{bus} = {len(word)}'b{word}; #2;")
    body.append('$display("W %b %b",' + ",".join(out) + "); $finish;")
    (cwd / "replay.sv").write_text("module witness_replay;\n" + "\n".join(decl) + "\ninitial begin\n" +
                                   "\n".join(body) + "\nend\nendmodule")
    rc, log = invoke(["iverilog", "-g2012", "-s", "witness_replay", "-o", "replay",
                      "gold.sv", "dut.sv", "replay.sv"], cwd)
    if rc:
        return {"status": "compile_error", "detail": log[-350:]}
    rc, log = invoke(["vvp", "-n", "replay"], cwd)
    observed = re.search(r"^W ([01xz]+) ([01xz]+)$", log, re.M)
    if rc or observed is None:
        return {"status": "simulation_error", "detail": log[-350:]}
    last = steps[-1]
    return {"status": "confirmed" if observed.groups() == (last["gold"], last["dut"]) else "unconfirmed",
            "gold": observed[1], "dut": observed[2]}


def check(spec, gold, dut, expected=None):
    with tempfile.TemporaryDirectory() as t:
        cwd = Path(t).resolve()
        ref_issue = compile_side(gold, None, "gold", spec, cwd)
        if ref_issue:
            raise ValueError(f"invalid reference: {ref_issue}")
        problem = compile_side(dut, expected, "dut", spec, cwd)
        if problem:
            return problem
        (cwd / "compare.sv").write_text(make_harness(spec))
        rc, log = invoke(["yosys", "-Q", "-T", "-p", sat_command()], cwd)
        witness = cwd / "witness.json"
        if rc == 0 and log.count(SUCCESS) == 1 and FAILURE not in log and not witness.exists():
            return {"status": "proved_bounded", "yosys_verdict": SUCCESS}
        if rc == 0 and log.count(FAILURE) == 1 and SUCCESS not in log and witness.is_file():
            records = read_witness(log, spec)
            return {"status": "counterexample", "yosys_verdict": FAILURE,
                    "first_divergence_in_witness": records[-1], "input_trace_to_divergence": [x["inputs"] for x in records],
                    "icarus_witness_replay": replay(spec, records, cwd)}
        return {"status": "inconclusive", "returncode": rc, "detail": log[-900:]}


def reset_fixture():
    spec = {"inputs": ["d"], "outputs": ["q"], "clock": {"name": "clk", "edge": "posedge"},
            "reset": {"name": "rst", "active": "high", "synchronous": True}}
    sync = ("module sample(input clk, rst, d, output reg q); "
            "always @(posedge clk) if (rst) q <= 0; else q <= d; endmodule")
    asynchronous = sync.replace("posedge clk)", "posedge clk or posedge rst)")
    a = check(spec, sync, asynchronous)
    b = check(spec, asynchronous, asynchronous.replace("q <= d", "q <= ~~d"))
    verified = (a["status"] == "counterexample" and a["icarus_witness_replay"]["status"] == "confirmed"
                and a["first_divergence_in_witness"]["phase"] in ("low_setup", "high_drive")
                and b["status"] == "proved_bounded")
    return {"input_order_msb_first": ["clk", "rst", "d"], "sync_vs_async": a,
            "equivalent_async_variants": b, "passed": verified}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="'controls' or completed model evaluation JSON")
    args = parser.parse_args()
    cases, exclusions = select_cases(*[read_rows(s) for s in ("test", "train", "dev")])
    controls = args.input == "controls"
    path = None if controls else Path(args.input)
    trials = {} if controls else read_trials(path, cases)
    report = {"complete": False, "mode": "controls" if controls else "generated",
              "source_sha256": None if controls else digest(path.read_text()), "dataset_revision": REVISION,
              "yosys": subprocess.check_output(["yosys", "-V"], text=True).strip(), "rising_edges": EDGES,
              "phases": PHASES, "assumptions": "Reset high at first rising edge. Freely chosen defined inputs and reset at each low-setup and high-drive phase. All inputs held stable across both edges. Compare every phase from first reset edge to twelfth falling edge.",
              "initial_state": "Arbitrary defined register state before first reset edge.",
              "reserved_port_exclusions": exclusions, "cases": []}
    destination = ROOT / "results" / ("phase-controls.json" if controls else f"phase-{path.stem}.json")
    if controls:
        report["reset_fixture"] = reset_fixture()
        if not report["reset_fixture"]["passed"]:
            save_report(destination, report)
            raise ValueError("Native async/reset semantics fixture failed")
    for row, variants in cases:
        rtl, spec = row["rtl"], json.loads(row["spec_json"])
        case = {"family_id": row["family_id"], "reference_sha256": digest(rtl),
                "input_order_msb_first": ["clk", "rst", *spec["inputs"]], "output_order_msb_first": spec["outputs"]}
        if controls:
            case["references"] = {v["rtl_variant"]: check(spec, rtl, v["rtl"]) for v in variants}
            case["mutants"] = {k: check(spec, rtl, src) for k, src in sorted(json.loads(row["mutants_json"]).items())}
        else:
            trial = trials[row["family_id"]]
            case["simulation_outcome"] = trial["result"]["status"]
            case["source_sha256"] = digest(trial["raw_text"])
            case["result"] = check(spec, rtl, trial["raw_text"], extract(rtl)[0])
        report["cases"].append(case)
        save_report(destination, report)
        print(case["family_id"], "controls" if controls else case["result"]["status"], flush=True)
    if controls:
        for group in ("references", "mutants"):
            report[group + "_counts"] = dict(Counter(t["status"] for c in report["cases"] for t in c[group].values()))
        report["confirmed_mutant_witnesses"] = sum(t.get("icarus_witness_replay", {}).get("status") == "confirmed"
                                                  for c in report["cases"] for t in c["mutants"].values())
    else:
        report["result_counts"] = dict(Counter(c["result"]["status"] for c in report["cases"]))
        report["joint_simulation_pass_and_proof"] = sum(c["simulation_outcome"] == "pass" and
                                                         c["result"]["status"] == "proved_bounded" for c in report["cases"])
    report["complete"] = True
    save_report(destination, report)
    if controls and (report["references_counts"] != {"proved_bounded": 48} or report["confirmed_mutant_witnesses"] != 36):
        raise SystemExit("Inspect supplementary controls before interpreting generated results")


if __name__ == "__main__":
    main()
