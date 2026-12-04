## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T013730Z_3e6e01396359_corpus-r3-candidate-intake",
      "name": "corpus-r3-candidate-intake",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 861.374,
      "log": "[local path]",
      "log_excerpt": "knowledge_qwen_tokens': 588, 'reviewed_natural_rows': 1, 'reviewed_natural_qwen_tokens': 158, 'retention_facts': {'conditions': 10, 'exceptions': 1}, 'exclusion_reasons': {'The analysis-cohort span omits the rally-length and terminal-error exclusions. The isolated methods text lacks match context.': 1}, 'private_candidate_sha256': '74ebef2e89754da5381a24e59002c2e106acabbe48d2a0f120c45e662886becc'}"
    }
  ]
}
