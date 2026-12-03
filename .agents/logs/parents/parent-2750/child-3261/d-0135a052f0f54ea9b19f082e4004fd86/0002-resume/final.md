#3261の調査報告、供給量の棚卸しと再現スクリプト、DESIGN改訂案を [PR #3266](https://github.com/Motoki0705/tennis-lab/pull/3266) にまとめました。ブランチは `codex/parent-2750-issue-3261-primary`、検証したHEADは `f1cab2eeaca3ee0c527e06084ace19ec7acc1249` です。

**推奨は、検証済み知識の厳格審査を続け、動画に短い根拠を添える比較を先行する案です。** #3149では固定標本の6/48件が出典支持と条件・例外の保持を満たし、採用標本51件に重大欠陥が10件ありました。現行単価で20万本文tokenを全行二重監査すると、入力約7,454万・出力約340万tokenかかる試算です。先行研究から、今回の日英・両競技の動画VLMに適用できるCPTの最小量は確定できませんでした。[文献レビュー](https://github.com/Motoki0705/tennis-lab/blob/f1cab2eeaca3ee0c527e06084ace19ec7acc1249/knowledge/reports/tennis-vlm-cpt/axis-e-dapt-scale-review.md) · [採否と費用の比較](https://github.com/Motoki0705/tennis-lab/blob/f1cab2eeaca3ee0c527e06084ace19ec7acc1249/knowledge/reports/tennis-vlm-cpt/axis-e-proposals.md)

| 供給枠 | 件数 | Qwen3.5-4B本文token |
| --- | ---: | ---: |
| CC BY論文・硬式英語 | 候補262件、実測10件 | 実測59,831、選別前の推定約157万 |
| CC BY論文・ソフト英語 | 候補8件、実測4件 | 実測12,374、選別前の推定約2.47万 |
| CC BY論文・日本語 | 今回のEurope PMC検索で両競技0件 | — |
| 日本語ソフトの既存資料 | 公式解説3群、指導教材3群 | 13,321 |
| Wikipedia日英・UGA教材 | robots判定で取得保留 | 未計測 |

**DESIGN案**では、広い自然本文の審査後10万tokenをpilotの到達点、20万を初回拡張目標とします。重大欠陥率を4層同時95%信頼で5%以下と判定するには、各層86原資料群で欠陥0件を確認します。小さい層は全数を確認し、合成の初回も最大30親系列を全数照合します。英語硬式の採用歩留まり、日本語ソフトの新規供給と規則版、動画でのCPTの追加効果は未確認です。[供給量と再現手順](https://github.com/Motoki0705/tennis-lab/blob/f1cab2eeaca3ee0c527e06084ace19ec7acc1249/knowledge/reports/tennis-vlm-cpt/axis-e-supply-inventory.md) · [DESIGN改訂案](https://github.com/Motoki0705/tennis-lab/blob/f1cab2eeaca3ee0c527e06084ace19ec7acc1249/src/tasks/event_vlm/domain_corpus/DESIGN.md)

pre-commit、関連pytest **83件**（追加8件、13.64秒）、push前規約テスト **222件**（316.42秒）、14件のオフライン再計数、ナレッジ検査が通過しました。内部Codex起動は0回で、調査ターンの実測は入力17,444,523 token（cache除外556,971）、出力70,755 tokenでした。PR CIは起動済みです。[CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46897041184)

親には、固定根拠の比較を先行して自然本文の拡張を条件付きにする案の採否と、その判断に基づく #3151 の固定範囲の確定をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}