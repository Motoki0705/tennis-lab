#2749 は、予約 test を除く65クリップで、観測再割当と成果物の読戻しを検証中です。作業ブランチは `codex/parent-2749-issue-2749-primary`、HEAD は `83805ddf8b958d9e6ccd7d9e965925012e71bf8c` です。

固定 `multiview-v5` の69本で T0 を再実行し、保存済み追跡と一致しました。4人の実測は **43,726/46,228時刻**。未達2,502時刻のうち、領域内に両側2候補以上あったのは2,203時刻、片側2候補未満は299時刻です。初回のラッパー終了エラーは、固定したコマンドで再実行し、終了コード0を確認しました。

| `clip_014` の診断 | T0 | T2 |
|---|---:|---:|
| 4枠に実測がある時刻 | 255/463 | 463/463 |
| 4視点で照合した7時刻の正しい4人 | 3/7 | 7/7 |
| 現行 GVHMR 再計算後に4人の有効メッシュが揃った時刻 | 253/463 | 460/463 |

T2 は f254 の ID 0 を保持し、ID 30 の f255 以降を同じ枠に接続しました。全3,300候補を保持し、旧 GVHMR キャッシュを使わず両条件を再計算しました。[診断記録](https://github.com/Motoki0705/tennis-lab/blob/83805ddf8b958d9e6ccd7d9e965925012e71bf8c/knowledge/runs/run-i2749-multiview-tracking-ablation/README.md) · [4視点＋3D同期比較](https://github.com/Motoki0705/tennis-lab/blob/83805ddf8b958d9e6ccd7d9e965925012e71bf8c/outputs/i2749_multiview_tracking/diagnostic/comparison/clip_014_T0_T2.mp4)

CLIP-ReID v4 は元の観測ストアから照合し、支持行1,144,875件すべてに有効な特徴を確認しました。dev は `007, 013, 018, 029`、test は `044, 049, 056, 061` に固定し、4台とも元フレームの重複は0件です。関連 pytest 56件、ruff、mypy、pre-commit、knowledge の2検査は通過しました。

残件は独立候補GTと5原因分類、T0–T3と追加軸の評価、凍結 test と leave-one-out、追加の GVHMR 比較、本番既定の切替、knowledge ノード・summary の確定、PR 作成です。今回の `clip_014` は既知例の診断です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T031422Z_fa0a2406f940_i2749-v5-reassignment-structural"]}}