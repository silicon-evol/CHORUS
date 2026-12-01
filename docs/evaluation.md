# Evaluation

Start a compatible vLLM service from the complete model export. Keep generation
and EDA as separate concerns. Use the entrypoint
third_party/llm4cov/scripts/batch_query_eval.py.

Reference recipe: dataset hez2024/CVDP-ECov-eval or hez2024/AutoEval-ECov, split
eval, five samples, markov-agentic, three rounds, temperature0.7/top_p0.8,
max completion16384 and timeout1200. Read --help and match the pinned source
options before execution. Configure both main and agentic model/client URLs.

```bash
python third_party/llm4cov/scripts/batch_query_eval.py --help
```

Keep --debug outputs and generated testbenches. Record model SHA, dataset
revision, serving versions, sampling settings, rounds, EDA adapter and all
failures. Metrics must be computed from raw results with the pinned evaluator,
not from a newly invented averaging rule. Report Pass@1/@5 and Coverage@1/@5
with the exact script and denominator. Do not average interrupted segment
percentages: combine unique completed tasks/samples before aggregation.

Simulator infrastructure failures and model-generated compile/simulation
failures are different categories. Never silently discard either to improve a
score. Repeated evaluations vary stochastically and must remain separate runs.
