#3261の調査報告・再現スクリプト・DESIGN改訂案を `codex/parent-2750-issue-3261-primary` の `f1cab2eeaca3ee0c527e06084ace19ec7acc1249` にコミットしました。push前の規約テストが実行中です。結果を受け取るターンで照合し、通過後に `Refs #3261` のPRを作成します。

**推奨は、検証済み知識の厳格審査を続け、動画への固定根拠提示を先行する案です。** 広い自然本文は審査後10万tokenをpilotの到達点、20万を拡張目標とします。合成は最大30親系列の全数照合から始める条件付きの案です。#3149では固定標本の6/48件が出典支持と条件・例外の保持を満たし、採用標本では重大欠陥が10件ありました。現行単価で20万tokenを全行二重監査する試算は入力約7,454万・出力約340万tokenです。[採否・費用・監査の比較](https://github.com/Motoki0705/tennis-lab/blob/f1cab2eeaca3ee0c527e06084ace19ec7acc1249/knowledge/reports/tennis-vlm-cpt/axis-e-proposals.md)

| 供給枠 | 件数 | Qwen3.5-4B本文token |
| --- | ---: | ---: |
| OA論文・硬式英語 | 候補262件、実測10件 | 実測59,831、検索枠の推定約157万 |
| OA論文・ソフト英語 | 候補8件、実測4件 | 実測12,374、検索枠の推定約2.47万 |
| OA論文・日本語 | この検索枠では両競技0件 | — |
| 日本語ソフトの既存資料 | 公式解説3群、指導教材3群 | 13,321 |
| Wikipedia日英・UGA教材 | 取得経路を保留 | 未計測 |

OAの推定は選別前の本文量です。日本語ソフトの新規供給と規則版の充足は未確認です。DESIGN案では、広い本文の重大欠陥を原資料群で監査し、単一層は0/59、4層同時95%は各層0/86で上限5%以下とします。小さい層は全数を確認します。[棚卸しと再現手順](https://github.com/Motoki0705/tennis-lab/blob/f1cab2eeaca3ee0c527e06084ace19ec7acc1249/knowledge/reports/tennis-vlm-cpt/axis-e-supply-inventory.md) · [DESIGN改訂案](https://github.com/Motoki0705/tennis-lab/blob/f1cab2eeaca3ee0c527e06084ace19ec7acc1249/src/tasks/event_vlm/domain_corpus/DESIGN.md)

関連pytestは83件成功（追加8件、13.64秒）。pre-commit、取得済み14件のオフライン再計数、ナレッジ検査も通過しました。内部Codex起動は0回です。このセッションの22:51 JST時点の途中計測は入力1,649万token（cache除外55万）、出力6.76万tokenでした。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T135020Z_9a9e59b422b8_dapt-prepush"]}}