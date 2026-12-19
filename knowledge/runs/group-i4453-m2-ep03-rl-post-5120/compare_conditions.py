"""Compare run conditions of pre-RL (#4452) and post-RL (#4453) evaluations."""
import json, sys, hashlib
from pathlib import Path
R = Path(sys.argv[1])
pairs = {
    "a1-greedy": ("20261212T115515Z-5c69", "20261219T090046Z-8e8a"),
    "db-qa-greedy": ("20261212T120032Z-bd48", "20261219T090458Z-9577"),
    "a1-sampled": ("20261212T120302Z-176f", "20261219T090842Z-9606"),
    "db-qa-sampled": ("20261212T120530Z-0cd2", "20261219T091001Z-a008"),
}
A1_KEYS = ("dataset_sha256", "inputs", "sampling", "batch_size", "engine", "enable_thinking", "split", "model", "base_revision", "schema_version")
DB_KEYS = ("val_jsonl_sha256", "bundle_sha256", "enable_thinking", "sampling", "batch_size", "max_length", "max_num_batched_tokens", "split", "model", "base_revision")
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for name, (pre, post) in pairs.items():
    a = json.loads((R / "runs" / pre / "result-files" / name / "summary.json").read_bytes())
    b = json.loads((R / "runs" / post / "result-files" / name / "summary.json").read_bytes())
    keys = A1_KEYS if name.startswith("a1") else DB_KEYS
    diff = {k: (a.get(k), b.get(k)) for k in keys if a.get(k) != b.get(k)}
    raw = "samples.jsonl" if name.startswith("a1") else "predictions.jsonl"
    rawp = R / "runs" / post / "result-files" / name / raw
    raw_key = "samples_sha256" if name.startswith("a1") else "predictions_sha256"
    gd = b["generation_diagnostics"]
    print(name, "condition diffs:", diff or "none",
          "| model_files", a.get("model_files_sha256"), "->", b.get("model_files_sha256"),
          "| raw sha ok", sha(rawp) == b.get(raw_key), "| completions", gd["completions"], "context_limited", gd["context_limited_questions"],
          "| summary sha", sha(R / "runs" / post / "result-files" / name / "summary.json"), "raw sha", sha(rawp))
pre = R / "runs/20261212T120803Z-e326/result-files"
post = R / "runs/20261219T091111Z-1718/result-files"
ra = json.loads((pre / "generation/run_request.json").read_bytes())
rb = json.loads((post / "generation/run_request.json").read_bytes())
print("pilot run_request diffs:", {k: (ra.get(k), rb.get(k)) for k in sorted(set(ra) | set(rb)) if ra.get(k) != rb.get(k)})
for f in ("entropy/entropy_runtime.json", "entropy/entropy_request.json", "generation/run_stats.json", "entropy/entropy_metrics.json", "pipeline_metrics.json"):
    x = json.loads((pre / f).read_bytes()); y = json.loads((post / f).read_bytes())
    print(f, "pre:", json.dumps(x, sort_keys=True)[:400]); print(f, "post:", json.dumps(y, sort_keys=True)[:400])
sb = json.loads((post / "scored/summary.json").read_bytes())
print("pilot summary sha", sha(post / "scored/summary.json"), "completions sha ok", sb["completions_sha256"] == sha(post / "generation/completions.jsonl"),
      "entropy sha ok", sb["entropy_sha256"] == sha(post / "entropy/entropy.jsonl"), "scored sha ok", sb["scored_completions_sha256"] == sha(post / "scored/scored_completions.jsonl"))
print("val_manifest same", sha(pre / "val_manifest.json") == sha(post / "val_manifest.json"))
# prompt tokens per question identical across runs
def prompts(path):
    out = {}
    for line in path.open():
        r = json.loads(line); out[(r["task"], r["question_id"])] = (r["prompt_token_ids_sha256"], r["prompt_token_count"])
    return out
pa, pb = prompts(pre / "generation/completions.jsonl"), prompts(post / "generation/completions.jsonl")
print("pilot prompt signatures equal", pa == pb, len(pa))
