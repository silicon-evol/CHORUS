"""Replay external recorded OPD exchanges and evaluator outputs without services.

Run baseline and current in separate CPU-only processes, then compare reports.
Historical payloads and reports belong outside the source repository.
"""
import argparse
import ast
import gzip
import hashlib
import importlib
import json
import logging
import math
import os
import re
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any
from types import SimpleNamespace

from chorus.replay import RecordedExchange, checked_files, digest


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def semantic(value):
    import numpy as np
    if isinstance(value, dict):
        return {k: semantic(v) for k, v in sorted(value.items())
                if k != "_opd_client_timing"}
    if isinstance(value, (list, tuple)):
        if value:
            try:
                array = np.asarray(value)
            except (ValueError, TypeError):
                array = None
            if array is not None and array.dtype.kind in "biuf":
                return {"shape": list(array.shape), "dtype": str(array.dtype),
                        "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
        return [semantic(v) for v in value]
    return value


def source_aggregator(path, cov_result_type):
    """Execute the pinned evaluator's own pure aggregation block."""
    tree = ast.parse(path.read_text())
    helpers = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name in {"_metric_kind", "_score_group"}]
    main = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "main")
    start = next(i for i, n in enumerate(main.body) if isinstance(n, ast.Assign)
                 and isinstance(n.value, ast.Call)
                 and isinstance(n.value.func, ast.Name) and n.value.func.id == "_score_group")
    end = next(i for i, n in enumerate(main.body) if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
                       and t.value.id == "metrics_summary" and isinstance(t.slice, ast.Constant)
                       and t.slice.value == "mean_sim_pass_cov" for t in n.targets))
    body = main.body[start:end+1]
    body += ast.parse("return metrics_summary, metrics_per_task, pass_targets_non_agentic, pass_targets_agentic").body
    fn = ast.FunctionDef(name="aggregate", args=ast.arguments(
        posonlyargs=[], args=[ast.arg(arg=name) for name in ["grouped", "pass_k", "samples_output",
                  "pad_missing_runs", "items", "results", "args", "contexts"]],
        vararg=None, kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]),
        body=body, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=helpers+[fn], type_ignores=[]))
    namespace = {"Any": Any, "CovResult": cov_result_type}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["aggregate"]


def replay_eval(path, aggregator, cov_result_type):
    data = json.loads(path.read_text())
    metadata = json.loads(path.with_suffix(".replay.json").read_text())
    grouped = {}
    items, results = [], []
    seen = set()
    for sample in data["samples"]:
        key = (sample["context_id"], sample["repeat_index"])
        if key in seen:
            raise ValueError("Duplicate recorded evaluation sample")
        seen.add(key)
        if not isinstance(sample.get("eval_result"), dict):
            raise ValueError("Missing recorded evaluation result; cannot infer it")
        result = cov_result_type.model_validate(sample["eval_result"])
        grouped.setdefault(sample["context_id"], []).append(result)
        items.append(SimpleNamespace(context=SimpleNamespace(id=sample["context_id"]),
                                     repeat_index=sample["repeat_index"]))
        results.append(SimpleNamespace(ok=sample["ok"], value={"eval_result": result}))
    summary, per_task, non_agentic, agentic = aggregator(
        grouped, data["summary"]["pass_k"], data["samples"], metadata["pad_missing_runs"],
        items, results, Namespace(n_samples=metadata["n_samples"]),
        [SimpleNamespace(id=key) for key in grouped])
    expected = data["summary"]
    for metric, values in summary.items():
        for k, value in values.items():
            if not math.isclose(value, expected["metrics"][metric][k], abs_tol=1e-12, rel_tol=1e-12):
                raise AssertionError("Historical evaluator aggregate mismatch")
    for name, value in [("pass_targets_non_agentic", non_agentic), ("pass_targets_agentic", agentic)]:
        if value != expected[name]:
            raise AssertionError("Historical evaluator partition mismatch")
    if per_task != data["per_task"]:
        raise AssertionError("Historical per-task metrics mismatch")
    return {"tasks": len(grouped), "samples": len(seen), "metrics": summary,
            "per_task_sha256": digest(per_task), "historical_match": True}


def replay_scalar_gates(paths, rollout):
    records = []
    stats = {"records": 0, "rounded_ambiguous": 0, "historical_decision_matches": 0}
    for path in paths:
        for line in path.open(errors="replace"):
            if "OPD_GATE " not in line:
                continue
            fields = dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", line))
            required = ["best_student", "best_teacher", "eps", "gate"]
            if not all(k in fields for k in required):
                raise ValueError("Gate record lacks required scalars")
            student, teacher, eps = (float(fields[k]) for k in required[:3])
            if not all(math.isfinite(v) for v in [student, teacher, eps]):
                raise ValueError("Nonfinite historical gate scalar")
            args = Namespace(opd_routing_policy="reward_gate", opd_gate_stat="best",
                             opd_gate_eps=eps, opd_gate_fail_action="rl")
            result = rollout._select_opd_routing_decision(
                args=args, teacher_entries=[{"teacher": "recorded_best", "reward": teacher}],
                teacher_names=["recorded_best"], best_student_reward=student,
                rollout_id=int(fields.get("step", 0)), round_idx=int(fields.get("round", 1))-1,
                dataset_id=fields.get("dataset_id", "recorded"))
            # Four-decimal logging cannot resolve a near-tie at full precision.
            ambiguous = abs(teacher-student-eps) <= 1.5e-4
            stats["records"] += 1
            if ambiguous:
                stats["rounded_ambiguous"] += 1
            else:
                if result["gate_pass"] != (fields["gate"] == "True"):
                    raise AssertionError("Unambiguous recorded gate decision differs")
                stats["historical_decision_matches"] += 1
            records.append(result)
    stats["decision_sha256"] = digest(records)
    return stats


def replay_jobs(args, rollout, worker):
    import numpy as np
    inventory = json.loads(args.corpus_manifest.read_text())
    corpus = args.corpus_manifest.parent / "corpus"
    inputs = sorted(corpus / f["path"] for f in inventory["files"]
                    if "/incoming/" in f["path"] and f["path"].endswith("/manifest.json"))
    if args.limit_jobs:
        inputs = inputs[:args.limit_jobs]
    report = {"teacher_rounds": 0, "student_score_jobs": 0, "teacher_candidates": 0,
              "teacher_score_tensors": 0, "teacher_sampled_vectors_missing": 0,
              "teacher_masked_empty_rows": 0, "parse_matches": 0,
              "records": [], "historical_actor_logprob_vectors_missing": 0}
    for path in inputs:
        request, files = checked_files(path.parent)
        job = path.parent
        result_path = job.parents[2] / "results" / job.parent.name / job.name
        rollout.OpdRelayClient = lambda _args: RecordedExchange(files, result_path)
        config = Namespace(
            opd_teachers=",".join(f"{t['name']}:{t['n']}" for t in request["teachers"]),
            opd_topk=request["teacher_request"]["student_topk_k"], opd_timeout=1200, opd_poll=1)
        kwargs = {key: request[key] for key in ["job_id", "dataset_id", "rollout_id", "round_idx"]}
        if request["job_kind"] == "round":
            state = json.loads((job / request["state_file"]).read_text())
            kwargs.update(prompt_text=(job / request["prompt_file"]).read_text(),
                          messages_history=state["messages_history"],
                          context=json.loads((job / request["context_file"]).read_text()),
                          sampling_params=request["sampling_params"],
                          want_detail=request["eda"]["want_detail"])
            result = rollout._run_opd_teacher_round_sync(args=config, **kwargs)
            report["teacher_rounds"] += 1
            entries = result["teacher_rollouts"]
            report["teacher_candidates"] += len(entries)
            selection = worker.selection([], entries)
            if selection != result["selection"]:
                raise AssertionError("Historical teacher ranking differs")
            audit = json.loads(gzip.decompress((result_path / result["audit_result_file"]).read_bytes()))
            feedback = []
            for teacher in audit["teacher_rollouts"]:
                body = worker.extract_verilog(teacher["assistant_response"])
                expected = teacher.get("testbench")
                expected = expected.get("content") if isinstance(expected, dict) else expected
                if body != expected:
                    raise AssertionError("Historical generated testbench parsing differs")
                report["parse_matches"] += 1
                feedback.append(rollout._build_tool_feedback(
                    float(teacher["reward"]), teacher.get("eda_feedback"),
                    str((teacher.get("eda_log") or {}).get("status") or "")))
            item = {"job": digest(request["job_id"]), "result": digest(semantic(result)),
                    "feedback": digest(feedback)}
        elif request["job_kind"] == "student_score":
            entry = request["student_rollouts"][0]
            base = job / entry["path"]
            student = json.loads((base / "meta.json").read_text())
            worker._hydrate_student_tensor_sidecar(job, base, student)
            student["assistant_response"] = (base / "assistant_response.txt").read_text()
            student["testbench"] = (base / "testbench.sv").read_text() if (base / "testbench.sv").exists() else None
            if not student.get("rollout_log_probs"):
                report["historical_actor_logprob_vectors_missing"] += 1
            kwargs.update(student_rollout=student,
                          score_teacher_names=request["teacher_request"]["score_teacher_names"])
            result = rollout._run_opd_student_score_sync(args=config, **kwargs)
            report["student_score_jobs"] += 1
            for sample in result["student_rollouts"]:
                for score in sample["teacher_scores"]:
                    topk = np.asarray(score.get("teacher_topk_log_probs", []), dtype=np.float32)
                    mask = np.asarray(score.get("teacher_topk_masks", score.get("teacher_topk_logprob_masks", [])), dtype=np.float32)
                    if not topk.size:
                        raise ValueError("Recorded teacher score lacks decoded top-K")
                    if topk.shape != mask.shape or topk.ndim != 2 or topk.shape[1] != config.opd_topk:
                        raise ValueError("Recorded teacher top-K shape mismatch")
                    if not np.isfinite(topk[mask > 0]).all():
                        raise ValueError("Nonfinite value on valid teacher support")
                    report["teacher_masked_empty_rows"] += int((mask.sum(axis=1) == 0).sum())
                    sampled = score.get("teacher_log_probs")
                    if sampled is None:
                        report["teacher_sampled_vectors_missing"] += 1
                    elif len(sampled) != topk.shape[0]:
                        raise ValueError("Recorded sampled-score length mismatch")
                    report["teacher_score_tensors"] += 1
            item = {"job": digest(request["job_id"]), "result": digest(semantic(result))}
        else:
            raise ValueError("Unsupported recorded job kind")
        report["records"].append(item)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation", choices=["baseline", "current"], required=True)
    parser.add_argument("--baseline-runtime", type=Path)
    parser.add_argument("--baseline-client", type=Path)
    parser.add_argument("--corpus-manifest", type=Path, required=True)
    parser.add_argument("--gate-log", action="append", type=Path, default=[])
    parser.add_argument("--evaluation", action="append", type=Path, default=[])
    parser.add_argument("--limit-jobs", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.implementation == "baseline":
        if not args.baseline_runtime or not args.baseline_client:
            parser.error("Baseline mode requires both source roots")
        sys.path[:0] = [str(args.baseline_runtime), str(args.baseline_client / "src")]
        os.environ["OPD_SLIME_DIR"] = str(args.baseline_runtime)
        module = "examples.agentic_cov"
        evaluator_path = args.baseline_client / "scripts/batch_query_eval.py"
    else:
        module = "chorus.agentic"
        from chorus.runtime import llm4cov_root
        evaluator_path = llm4cov_root() / "scripts/batch_query_eval.py"
    logging.disable(logging.CRITICAL)
    import torch
    torch.set_num_threads(2)
    rollout = importlib.import_module(module + ".rollout")
    worker = importlib.import_module(module + ".opd_worker")
    from llm4cov.datasets.types import CovResult
    report = {
        "implementation": args.implementation,
        "source_sha256": {"rollout": file_sha(rollout.__file__),
                          "evaluator": file_sha(evaluator_path)},
        "jobs": replay_jobs(args, rollout, worker),
        "scalar_gates": replay_scalar_gates(args.gate_log, rollout),
        "evaluations": [],
        "limits": [
            "Recorded transport replaces model and simulator execution.",
            "Scalar gate logs do not reconstruct the full teacher candidate pool.",
            "Near-ties in four-decimal logs are excluded from historical boolean assertions.",
            "Historical actor probabilities and original model gradients are not reconstructed.",
            "The whole asynchronous student ReAct scheduler is not replayed."
        ],
    }
    aggregator = source_aggregator(evaluator_path, CovResult)
    for path in args.evaluation:
        report["evaluations"].append(replay_eval(path, aggregator, CovResult))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"teacher_rounds": report["jobs"]["teacher_rounds"],
                      "score_jobs": report["jobs"]["student_score_jobs"],
                      "gate_records": report["scalar_gates"]["records"],
                      "evaluation_samples": sum(x["samples"] for x in report["evaluations"])}))


if __name__ == "__main__":
    main()
