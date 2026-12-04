---
id: group-i3474-submit-contact-val64
type: group
task: event_vlm
sequence: 29
recorded_at: '2026-12-04'
title: 指定 submit_contact と自由生成の val 64件比較
issue: 3474
provider: codex
date: '2026-12-04'
status: done
summary_impact: updated
members:
- run-i3474-m1-free-val64
- run-i3474-m1-tool-val64
- run-i3474-m2-free-val64
- run-i3474-m2-clarified-val64
- run-i3474-m2-tool-val64
- run-i3474-m3-free-val64
- run-i3474-m3-tool-val64
- run-i3474-m4-free-val64
- run-i3474-m4-clarified-val64
- run-i3474-m4-tool-val64
- run-i3388-m4-thinking-stream
- run-i3474-m4-thinking-tool-val64
- run-i3474-lsf3523-failed
- run-i3474-lsf3524-failed
parents:
- group-i3388-event-vlm-a0
papers: []
tags:
- val64
---

固定 val 64件で A1 の回答形式を12条件比較しました。5つの tool call 条件は全件が単一の `submit_contact` で、形式エラーと打ち切りは0件でした。M4 は非思考と思考で分類精度が上がり、M3 は tool call の62件がラベル違反でした。各条件の実行と成果物はメンバーの run に記録しています。[担当 Issue #3474](https://github.com/Motoki0705/tennis-lab/issues/3474) · [実装 PR #3477](https://github.com/Motoki0705/tennis-lab/pull/3477)

## 入力と条件

教示と生成の区切りに差があり、LSF 3529 は `</think>` の直後に `<tool_call>` を強制していました。本番用の文法では、教師テンプレートと同じ改行2つのトークン（ID 271）をこの位置に必須とします。比較表と保存成果物は LSF 3529 で実際に使った文法によるものです。[LSF 3529 の訂正](000026-run-i3474-m4-thinking-tool-val64.md#文法の訂正)

対象は val 専用 manifest `e391727d1d10eab3e1bc6831b690a83ea9298c1bbeb589bf728b7ea30adf53db`、抽出の SHA-256 `edad465068dddc03058b91e29ba05c2a3653de29f16ac55522be7df713afff00`、候補順の SHA-256 `f17b0a5a5e89739035cfed11bd2520f738090f0509f2da425dbde02d2bea07ad`。由来は oracle_gt 3件、upstream_pred 10件、web_annotation 51件です。自由生成を対照に、M2・M4 の非思考では「3キーの JSON オブジェクト1個だけ」を促す条件も比較しました。比較は候補、教師、入力・質問のハッシュ、視覚トークン、生成設定、候補ごとの seed を照合しました。質問明確化では設計どおり質問だけが異なります。

M1 は Transformers 5.24.1、Outlines 1.3.3、outlines-core 0.2.14 です。OneVision の映像描画に固定 Qwen3.5 の公式 tool 形式を組み合わせ、logits の XML 制約を使いました。M2〜M4 は vLLM 0.34.0 と XGrammar 0.2.8、`qwen3_coder` を使用しました。Chat Completions と同じ名前指定の XGrammar structural tag をオフラインの連続バッチに渡しました。`strict: true`、`parallel_tool_calls: false` です。`status` は文字列、`kind` と `subtype` は文字列か null で、3キーが必須です。追加キーを禁止し、ラベル値は厳格採点で判定します。非思考の `SamplingParams` は temperature 0、top-p 1、top-k 0、上限1,024です。方式選択は固定文法の動作と既存ランナーでの実測に基づきます。API サーバーとの速度の直接比較は未実施です。

M3 は tool 側で `expandable_segments:True` を使い、自由生成と同時8件・バッチ上限16,384・revision を照合しました。M4 思考は `xhigh`、上限65,536、コンテキスト69,632、temperature 1、top-p 0.95、top-k 20、base seed 0、MTP無効です。自由生成3501は同時8件・バッチ上限16,384、tool call 3529は同時24件・8,192です。seed は64件すべて一致し、3501の保存済みの思考境界と指標は新しい実装で再検証しました。`reasoning_parser=qwen3` と終了 ID 248069 によって、思考終了後に回答の文法を適用します。

## 全体の厳格採点

大分類・詳細分類の accuracy と macro-F1 は百分率です。accuracy は解決済み教師62件を分母とします。形式完了にはスキーマを満たすラベル違反を含めます。棄却は `no_event` と `unresolved` の和です。全 tool 条件で思考途中・呼び出し前・引数途中の打ち切りはいずれも0件でした。

| 条件 | LSF | 書式完了 | 大 ACC | 大 F1 | 詳細 ACC | 詳細 F1 | 形式エラー | ラベル違反 | 棄却 | 打ち切り |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 自由生成 | 3516 | 53/64 | 3.23 | 3.92 | 3.23 | 2.35 | 11 | 48 | 0 | 0 |
| M1 tool | 3517 | 64/64 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 15 | 49 | 0 |
| M2 自由生成 | 3518 | 0/64 | 0.00 | 0.00 | 0.00 | 0.00 | 64 | 0 | 0 | 0 |
| M2 質問明確化 | 3520 | 0/64 | 0.00 | 0.00 | 0.00 | 0.00 | 64 | 0 | 0 | 0 |
| M2 tool | 3519 | 64/64 | 12.90 | 11.85 | 6.45 | 6.96 | 0 | 44 | 1 | 0 |
| M3 自由生成 | 3521 | 64/64 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 38 | 25 | 0 |
| M3 tool | 3526 | 64/64 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 62 | 1 | 0 |
| M4 自由生成 | 3493 | 0/64 | 0.00 | 0.00 | 0.00 | 0.00 | 64 | 0 | 0 | 0 |
| M4 質問明確化 | 3515 | 21/64 | 3.23 | 3.42 | 3.23 | 8.33 | 43 | 0 | 10 | 0 |
| M4 tool | 3512 | 64/64 | 30.65 | 20.11 | 16.13 | 18.33 | 0 | 1 | 28 | 0 |
| M4 思考・自由生成 | 3501 | 22/64 | 11.29 | 11.72 | 4.84 | 6.41 | 42 | 1 | 4 | 0 |
| M4 思考・tool | 3529 | 64/64 | 27.42 | 17.59 | 14.52 | 12.72 | 0 | 8 | 11 | 0 |

形式エラーの内訳は M1 自由生成の `wrong_keys_or_types` 11件、M2 自由・明確化の `invalid_json` 各64件、M4 非思考の自由・明確化の同64件・43件、M4 思考の自由生成の同42件です。各 tool 測定で、呼び出し欠落、重複、関数名違い、形式破損、引数違反、parser 不一致はいずれも0件でした。

## 由来別の厳格採点と生成量

| 条件 | 由来 | N | 大 ACC | 大 F1 | 詳細 ACC | 詳細 F1 | 形式エラー | ラベル違反 | 棄却 | 打ち切り | 生成 token | 思考 token | 件/秒 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 自由生成 | oracle_gt | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 3 | 0 | 0 | 86 | — | 0.202 |
| M1 自由生成 | upstream_pred | 10 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 10 | 0 | 0 | 280 | — | 0.290 |
| M1 自由生成 | web_annotation | 51 | 3.92 | 6.45 | 3.92 | 3.23 | wrong_keys_or_types 11 | 35 | 0 | 0 | 1591 | — | 0.411 |
| M1 tool | oracle_gt | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0 | 3 | 0 | 153 | — | 0.079 |
| M1 tool | upstream_pred | 10 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 0 | 10 | 0 | 510 | — | 0.226 |
| M1 tool | web_annotation | 51 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 15 | 36 | 0 | 2586 | — | 0.309 |
| M2 自由生成 | oracle_gt | 3 | 0.00 | 0.00 | 0.00 | 0.00 | invalid_json 3 | 0 | 0 | 0 | 159 | — | 0.794 |
| M2 自由生成 | upstream_pred | 10 | 0.00 | 0.00 | 0.00 | 0.00 | invalid_json 10 | 0 | 0 | 0 | 492 | — | 2.099 |
| M2 自由生成 | web_annotation | 51 | 0.00 | 0.00 | 0.00 | 0.00 | invalid_json 51 | 0 | 0 | 0 | 1995 | — | 5.509 |
| M2 質問明確化 | oracle_gt | 3 | 0.00 | 0.00 | 0.00 | 0.00 | invalid_json 3 | 0 | 0 | 0 | 109 | — | 0.867 |
| M2 質問明確化 | upstream_pred | 10 | 0.00 | 0.00 | 0.00 | 0.00 | invalid_json 10 | 0 | 0 | 0 | 346 | — | 1.712 |
| M2 質問明確化 | web_annotation | 51 | 0.00 | 0.00 | 0.00 | 0.00 | invalid_json 51 | 0 | 0 | 0 | 1654 | — | 5.802 |
| M2 tool | oracle_gt | 3 | 66.67 | 80.00 | 33.33 | 33.33 | 0 | 1 | 0 | 0 | 156 | — | 0.799 |
| M2 tool | upstream_pred | 10 | 37.50 | 20.00 | 12.50 | 5.00 | 0 | 1 | 0 | 0 | 524 | — | 2.325 |
| M2 tool | web_annotation | 51 | 5.88 | 10.00 | 3.92 | 8.33 | 0 | 42 | 1 | 0 | 2728 | — | 4.543 |
| M3 自由生成 | oracle_gt | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 3 | 0 | 0 | 63 | — | 0.841 |
| M3 自由生成 | upstream_pred | 10 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 10 | 0 | 0 | 219 | — | 1.287 |
| M3 自由生成 | web_annotation | 51 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 25 | 25 | 0 | 1057 | — | 7.298 |
| M3 tool | oracle_gt | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 3 | 0 | 0 | 114 | — | 0.707 |
| M3 tool | upstream_pred | 10 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 10 | 0 | 0 | 379 | — | 1.371 |
| M3 tool | web_annotation | 51 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 49 | 1 | 0 | 1924 | — | 6.975 |
| M4 自由生成 | oracle_gt | 3 | 0.00 | 0.00 | 0.00 | 0.00 | invalid_json 3 | 0 | 0 | 0 | 103 | — | 0.512 |
| M4 自由生成 | upstream_pred | 10 | 0.00 | 0.00 | 0.00 | 0.00 | invalid_json 10 | 0 | 0 | 0 | 333 | — | 1.467 |
| M4 自由生成 | web_annotation | 51 | 0.00 | 0.00 | 0.00 | 0.00 | invalid_json 51 | 0 | 0 | 0 | 5318 | — | 0.735 |
| M4 質問明確化 | oracle_gt | 3 | 0.00 | 0.00 | 0.00 | 0.00 | invalid_json 3 | 0 | 0 | 0 | 103 | — | 0.486 |
| M4 質問明確化 | upstream_pred | 10 | 0.00 | 0.00 | 0.00 | 0.00 | invalid_json 8 | 0 | 1 | 0 | 334 | — | 1.052 |
| M4 質問明確化 | web_annotation | 51 | 3.92 | 6.25 | 3.92 | 12.88 | invalid_json 32 | 0 | 9 | 0 | 1612 | — | 1.219 |
| M4 tool | oracle_gt | 3 | 66.67 | 80.00 | 66.67 | 50.00 | 0 | 0 | 1 | 0 | 157 | — | 0.453 |
| M4 tool | upstream_pred | 10 | 37.50 | 20.00 | 12.50 | 5.71 | 0 | 0 | 3 | 0 | 522 | — | 0.932 |
| M4 tool | web_annotation | 51 | 27.45 | 29.17 | 13.73 | 23.81 | 0 | 1 | 24 | 0 | 2652 | — | 0.983 |
| M4 思考・自由生成 | oracle_gt | 3 | 33.33 | 50.00 | 0.00 | 0.00 | invalid_json 2 | 0 | 0 | 0 | 30208 | 30118 | 0.018 |
| M4 思考・自由生成 | upstream_pred | 10 | 12.50 | 16.67 | 0.00 | 0.00 | invalid_json 6 | 1 | 0 | 0 | 79157 | 78279 | 0.022 |
| M4 思考・自由生成 | web_annotation | 51 | 9.80 | 15.35 | 5.88 | 9.28 | invalid_json 34 | 0 | 4 | 0 | 311103 | 307518 | 0.028 |
| M4 思考・tool | oracle_gt | 3 | 66.67 | 80.00 | 33.33 | 33.33 | 0 | 0 | 1 | 0 | 28199 | 28041 | 0.041 |
| M4 思考・tool | upstream_pred | 10 | 37.50 | 20.00 | 12.50 | 5.00 | 0 | 1 | 0 | 0 | 86499 | 85961 | 0.037 |
| M4 思考・tool | web_annotation | 51 | 23.53 | 23.88 | 13.73 | 15.45 | 0 | 7 | 10 | 0 | 363040 | 360326 | 0.054 |

由来別の件/秒は各候補に配賦した準備待ちと推論から算出しました。壁時計、起動時間、GPU プロセスのピークは計測全体に対応します。

## クラス別の誤りと候補単位の遷移

下表は tool 条件の大分類クラスごとの誤り数／教師数です。棄却とラベル違反を誤りに含みます。各 Drive 比較 JSON の `reference_metrics` と `alternative_metrics` に大分類・詳細分類の全クラスの `per_class` と `confusion` があり、`overall` と `by_source` で参照できます。

| 条件 | shot | bounce | net |
| --- | --- | --- | --- |
| M1 tool | 28/28 | 32/32 | 2/2 |
| M2 tool | 20/28 | 32/32 | 2/2 |
| M3 tool | 28/28 | 32/32 | 2/2 |
| M4 tool | 9/28 | 32/32 | 2/2 |
| M4 思考・tool | 12/28 | 31/32 | 2/2 |

候補ごとの状態とラベルは `outputs/event_vlm/evaluate/a0-submit-contact-comparison/20261204-val64` の比較 JSON の `candidates` にあります。全体は `transitions`、由来別は `by_source_transitions` です。アーカイブの `SHA256SUMS` の SHA-256 は `46d15a73a6be94fc38eadc8ff77199b0b026df4624f48b57cde94676bfe49a1a` です。

| 比較先 | 全体の遷移 | 比較 JSON | SHA-256 |
| --- | --- | --- | --- |
| M1 tool | `invalid_label`→`invalid_label` 9, `invalid_label`→`no_event` 39, `parse_error`→`invalid_label` 6, `parse_error`→`no_event` 5, `resolved`→`no_event` 5 | `m1-tool-vs-m1-free.json` | `0e78332077b29bec38fa5f608c98a49b29af1cce3fd8ec483ee9ff5cdfc4418a` |
| M2 質問明確化 | `parse_error`→`parse_error` 64 | `m2-clarified-vs-m2-free.json` | `5fd68a90681175fa21e846dc65f80509b167ca29ab066186c952ee8d52b39a39` |
| M2 tool | `parse_error`→`invalid_label` 44, `parse_error`→`no_event` 1, `parse_error`→`resolved` 19 | `m2-tool-vs-m2-free.json` | `563d44e398f100a86780edcd93c7ff9acb880f17c18922af23f502f107a7b0c2` |
| M3 tool | `invalid_label`→`invalid_label` 38, `no_event`→`invalid_label` 23, `no_event`→`no_event` 1, `no_event`→`resolved` 1, `resolved`→`invalid_label` 1 | `m3-tool-vs-m3-free.json` | `09d4515578ab4c95b67bc491ce93cc41c11a2dcee97e3a99d38494cb62cc6942` |
| M4 質問明確化 | `parse_error`→`no_event` 10, `parse_error`→`parse_error` 43, `parse_error`→`resolved` 11 | `m4-clarified-vs-m4-free.json` | `e7dea745a5821ac86b6ca1e4fa1580e6e1a99b6720e08bcce017097d2c45a6cb` |
| M4 思考・tool | `invalid_label`→`resolved` 1, `no_event`→`invalid_label` 1, `no_event`→`no_event` 1, `no_event`→`resolved` 2, `parse_error`→`invalid_label` 7, `parse_error`→`no_event` 6, `parse_error`→`resolved` 29, `resolved`→`no_event` 4, `resolved`→`resolved` 13 | `m4-thinking-tool-vs-m4-thinking-free.json` | `0138ba136e4b242b9d1a8e25fc945cf3fbea839170403eefcd6539e1902b3496` |
| M4 tool | `parse_error`→`invalid_label` 1, `parse_error`→`no_event` 28, `parse_error`→`resolved` 35 | `m4-tool-vs-m4-free.json` | `11ef1021412bca67f11989e9acfd4b5c349cb1b6d776fe499618bd59f60f01c5` |

## 速度と GPU 使用時間

| 条件 | 生成 token | 思考 token | 準備＋推論 件/秒 | 壁時計 件/秒 | 壁時計 秒 | 起動 秒 | ピーク VRAM MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 自由生成 | 1957 | — | 0.369 | 0.252 | 254.07 | 80.60 | 13087 |
| M1 tool | 3249 | — | 0.259 | 0.193 | 330.87 | 83.70 | 13089 |
| M2 自由生成 | 2646 | — | 3.595 | 0.489 | 130.95 | 112.97 | 79013 |
| M2 質問明確化 | 2109 | — | 3.538 | 0.454 | 141.01 | 122.69 | 79317 |
| M2 tool | 3408 | — | 3.319 | 0.479 | 133.71 | 113.85 | 79959 |
| M3 自由生成 | 1339 | — | 3.492 | 0.655 | 97.75 | 79.19 | 79303 |
| M3 tool | 2417 | — | 3.396 | 0.672 | 95.29 | 52.74 | 80375 |
| M4 自由生成 | 5754 | — | 0.780 | 0.102 | 627.10 | 544.83 | 79527 |
| M4 質問明確化 | 2049 | — | 1.113 | 0.500 | 127.88 | 70.22 | 77957 |
| M4 tool | 3331 | — | 0.925 | 0.120 | 534.16 | 464.44 | 78543 |
| M4 思考・自由生成 | 420468 | 415915 | 0.026 | 0.021 | 3051.60 | 620.34 | 77957 |
| M4 思考・tool | 477738 | 474328 | 0.050 | 0.045 | 1410.94 | 69.93 | 80501 |

壁時計にはモデル読み込みを含みます。M4 思考の壁時計差には同時件数・バッチ上限・読み込み時間の差が含まれます。自由生成の思考 token 中央値は6,388.5、tool call は7,689.5で、両条件が64件とも停止 ID で終了しました。新規の64件測定10条件の preflight 開始から終端までは計3,812秒です。スモーク3503と終了値1の3499・3523・3524を含めると4,528秒（1時間15分28秒）です。期間は各 Drive 運用記録の preflight 開始と終端の時刻差です。

## 成果物の照合

| LSF | 実行 HEAD | 生出力 SHA-256 | 指標 SHA-256 |
| --- | --- | --- | --- |
| 3516 | `35fe95529db7c31462418cdcbab268bacdcda430` | `09f0a1276223a56d1c24f1c98d96ed6ae93e22f0d1ba67941058d5a14dff4b0f` | `0572f69c138b8cec1d8f20d6c92a0decf5e156c373c19ec5922c86ccb9d0b84f` |
| 3517 | `35fe95529db7c31462418cdcbab268bacdcda430` | `2796efe89ff589fa66799560a7266deca35eaec082cf244d0ab9e8b05fe310f5` | `6c8cb0640bb86630563d2c6fea70b78773bb991b22bc19ce1c54e503b53076af` |
| 3518 | `35fe95529db7c31462418cdcbab268bacdcda430` | `fba6b7c3a68d4bba0800e0552014fbc9b160ca0c29a44120bb0cded459546b8d` | `f7089042e9dd6d86c0bed470f46bda7ecdd3a8273fb655aecff9f0ea04758f52` |
| 3520 | `35fe95529db7c31462418cdcbab268bacdcda430` | `e25022db248875ff24bde9c694be1144aefd78f861519cea0f1ddc30a05e60df` | `c4540ee0007f598920765ec5486568f1d929ad5aee8b4e70f1861c2278bea595` |
| 3519 | `35fe95529db7c31462418cdcbab268bacdcda430` | `56cfe4820b962c6974ae97ce86f2b19a4c84e253459e0ddd5effceed0287fafd` | `8fadfa9cdb722b2bb1fd157bcf3a8341ebc3b15a7a22094f1e7a72ce06c17a68` |
| 3521 | `35fe95529db7c31462418cdcbab268bacdcda430` | `ef1d095a5a13b82a8e6b182cb9c7082fefe895a2991fb7b83413404fc339c18d` | `b50884da062876abf3e9e44f546a7ef4b8e563e60e51b745baeee2b4e802da9a` |
| 3526 | `b08ef053a23f77a69593830315a3a765dcf7e228` | `6a26ac4fbb8c67e41592242258e73eff5343a743310ed7ff05f0a76ef67350b9` | `718b8b2d5163872bfabb34004355dbafc88180892fc7857b24ac51471b3316c0` |
| 3493 | `47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9` | `34e82680f992f792906ec5118a274279cea8542689f3b90d2884017fb5f8473a` | `07bc646cca09a37f16c5c892c775477918b4e42f13386a25679910c9a1e37165` |
| 3515 | `35fe95529db7c31462418cdcbab268bacdcda430` | `9ac9f4a2f022e583e9b7d08a818b15db391bbd4b57a208389e04bf6ace790df0` | `48f793dbec5abe5c0adb8d48763992622f56b9a0253b59e7eaebae7f0bab70c5` |
| 3512 | `35fe95529db7c31462418cdcbab268bacdcda430` | `17576a9d7e10fb72854ee94974c2d516a91a7ce57638e2ba20c61dc50a3d6505` | `ba872669f500ef559d3e67722ecb24552a516c2a4d3757bc1986f08e30a5e2ca` |
| 3501 | `47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9` | `a34bc8cd0f9980c3b4ad31fca2c7bbb39dec25830ed212ae7006ce6b58c092c1` | `011495bc4592020d69f1137bac2c2d458e8be07e857e5c2129f0c0944598befd` |
| 3529 | `81d10af716db1dfbcdce83185a507ea939d96f89` | `ee7768ce8a5b746d664a6dea1dd883a0b0307d4f3bbd7444a78c02430a5416b3` | `8bc8e44cd86590b611374a6122584d1d31905c96f1b03c64b83cfd72a770cb04` |

12条件で64件を再採点し、保存済み指標に一致しました。新たに確認した書式と精度の比較を [現在の判断](../../summary.md) に反映しました。人間の判断により、val 全件は M4 の非思考と、修正後の文法を使う思考で行います。[成果物と再採点手順](../../runs/run-i3474-m4-thinking-tool-val64/README.md)
