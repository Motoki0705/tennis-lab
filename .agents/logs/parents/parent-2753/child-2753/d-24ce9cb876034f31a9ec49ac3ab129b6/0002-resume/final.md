明治4カメラV4の終了原因GTを69点で確定しました。全点のID・point key・手動得点・V4イベント参照を照合し、得点側との矛盾は0件でした。

[確定版 terminal_cause_gt.v1.json]([local path])  
SHA-256 `6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02`

`clip_008` は **`out_long`** に訂正しました。決定打球は `e012`（f526、+Y側のバックハンドボレー）、終端は最初のバウンド `e013`（f582、クリップ内 **9.7097秒**）です。勝者は手動記録どおり **A（−Y）**。第1サービス `e001` は `in` で、訂正行は `human_corrected`・`human:owner`・`high` としました。

| V4 split | 点数 | net_error | out_long | out_wide | out_both | double_fault | unreturned | other | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 47 | 16 | 7 | 5 | 0 | 0 | 10 | 3 | 6 |
| val | 11 | 2 | 4 | 1 | 0 | 0 | 3 | 1 | 0 |
| test | 11 | 2 | 3 | 2 | 0 | 0 | 3 | 0 | 1 |
| 合計 | 69 | 20 | 14 | 8 | 0 | 0 | 16 | 4 | 7 |

| V4 split | high | low | ai_draft | human_reviewed | human_corrected |
|---|---:|---:|---:|---:|---:|
| train | 37 | 10 | 46 | 0 | 1 |
| val | 11 | 0 | 11 | 0 | 0 |
| test | 10 | 1 | 11 | 0 | 0 |
| 合計 | 58 | 11 | 68 | 0 | 1 |

低確信11点はAI下書きの出典を保持しています。終端時刻は56点にあり、13点が欠測です。最終評価では全69点と低確信を除いた58点を併記する規約を記録しました。

既存pytest 50件、Ruff、mypy、pre-commit、knowledge検査を通過しました。確定処理の再実行でファイルの生バイトと更新時刻が一致し、異なる既存ファイルへの書き込みを拒否することも確認しました。

**記録専用PR** [#2902](https://github.com/Motoki0705/tennis-lab/pull/2902) · CI実行中  
**ブランチ** `codex/parent-2753-issue-2753-gt`  
**HEAD** `39353aec192b49430e4a88a6f1f92f7d2808bb1f`

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}