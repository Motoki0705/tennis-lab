---
id: run-i4181-sol62-command-network
type: run
task: tennis_scene
sequence: 242
recorded_at: '2026-12-11'
title: GPT-6.2 Solの実セッションで注釈コマンドの通信遮断を確認
issue: 4181
provider: codex
date: '2026-12-11'
status: done
config:
  input: synthetic
  model: gpt-6.2-sol
  effort: max
  codex: codex-cli 0.174.0
  filesystem_isolation: linux_landlock
  command_network_profile: match-annotation
  deadline_seconds: 290
metrics:
  codex_launches: 1
  codex_exit_code: 0
  codex_wall_seconds: 20.245
  https_exit_code: 6
  direct_ip_exit_code: 1
  write_exit_code: 0
  codex_input_tokens: 23688
  codex_output_tokens: 442
  codex_reasoning_output_tokens: 105
artifacts:
  run_dir: knowledge/runs/run-i4181-sol62-command-network
  evidence: knowledge/runs/run-i4181-sol62-command-network/evidence.json
  output_dir: outputs/issue-4181/sol62-network-smoke-inline
  log: outputs/issue-4181/sol62-network-smoke-inline/codex.jsonl
parents:
- run-i4181-match-ball-sol62-isolated
relations: []
papers: []
tags: []
repro:
  commit: 27cf2743b41c459dfe6221eeb2c338d68179a11f
  command: .venv/bin/python outputs/issue-4181/probe-real-codex-network-inline.py
summary_impact: none
---

試合入口の起動設定で GPT-6.2 Sol / `max` を1回実行し、モデル応答と注釈コマンドの通信遮断を合成入力で確かめた。初回は48秒の期限に達し、接続を試す前に終了した。追加確認は290秒を上限とし、20.245秒、Codexの終了値0で完了した。

| 確認内容 | JSONL の行 | 結果 |
| --- | ---: | --- |
| モデル応答 | 3, 6, 7 | 最初の応答、コマンド出力の報告、ターン完了 |
| `https://example.com` の取得 | 5 | curl の終了値6。DNS解決に失敗 |
| `1.1.1.1:443` への直接接続 | 5 | 終了値1。 `PermissionError: [Errno 1] Operation not permitted` |
| 作業先への書き込み | 5 | 終了値0。 `codex-network-probe.txt` の内容を親で照合 |

4行目が最初のシェル呼び出し、5行目がその完了イベント。シェル全体の終了値は0で、表は各操作の終了値を示す。ログのSHA-256、モデルの報告、シェル出力、ファイルのSHA-256を保存した。 [照合した実行証拠](../../runs/run-i4181-sol62-command-network/evidence.json)

固定版でCodex CLI 0.174.0を使い、`repro.command` のハーネスをリポジトリ直下から実行した。ハーネスは試合入口と同じ起動前検査、コマンド構築、プロセス起動を、専用の作業ディレクトリで呼び出す。使用した引数と指示を実行証拠に収録した。

この結果は合成入力での実セッションの境界確認である。既定モデルの採否は研究サマリーに記録した人の判断に従い、元動画3クリップでの最終確認は #4218 と合わせて扱う。 [実測と採否](000239-group-i4181-match-ball-annotation.md)
