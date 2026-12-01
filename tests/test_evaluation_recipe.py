import ast
import json
import unittest
from pathlib import Path
from chorus.__main__ import plan

ROOT = Path(__file__).resolve().parents[1]


class EvaluationRecipe(unittest.TestCase):
    def test_all_flags_exist_in_pinned_evaluator(self):
        tree = ast.parse((ROOT / "third_party/llm4cov/scripts/batch_query_eval.py").read_text())
        flags = {v.value for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"
                 for v in n.args if isinstance(v, ast.Constant) and isinstance(v.value, str)}
        env = {"SERVE_MODEL": "model", "EVAL_OUTPUT": "/results/run",
               "EDA_SERVER": "eda", "EDA_REPO_DIR": "/eda"}
        for name in ["cvdp", "autoeval"]:
            args = plan(ROOT / ("configs/eval_" + name + ".json"), env)
            self.assertIn("markov-agentic", args)
            self.assertIn("--debug", args)
            self.assertTrue({a for a in args[2:] if a.startswith("--")} <= flags)

    def test_both_clients_share_endpoint(self):
        args = plan(ROOT / "configs/eval_cvdp.json",
                    {"SERVE_MODEL": "model", "EVAL_OUTPUT": "/results/run",
                     "EDA_SERVER": "eda", "EDA_REPO_DIR": "/eda",
                     "SERVE_BASE_URL": "http://vllm", "SERVE_PORT": "8001"})
        self.assertEqual(args[args.index("--base-url")+1], "http://vllm")
        self.assertEqual(args[args.index("--agentic-base-url")+1], "http://vllm")
        self.assertEqual(args[args.index("--agentic-port")+1], "8001")
