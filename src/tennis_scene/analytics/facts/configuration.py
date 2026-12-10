"""Persisted ingest provenance shared by the audit and policy reader."""

from src.tennis_scene.analytics.export import Record


def ingest_configuration(run: Record) -> Record:
    summary = run["summary_json"]
    return {
        "input_mode": summary.get("input_mode", "gt"),
        "definition_version": run["definition_version"],
        "benchmark_sha256": run["match_manifest_sha256"],
        "projects_sha256": run["projects_json_sha256"],
        "derived_inputs_sha256": run["derived_inputs_sha256"],
        "identity_condition": summary.get("identity_condition"),
        "identity_links_sha256": summary.get("identity_links_sha256"),
        "match_settings_sha256": summary.get("match_settings_sha256"),
        "oracle_clip_boundaries": summary.get("oracle_clip_boundaries"),
    }
