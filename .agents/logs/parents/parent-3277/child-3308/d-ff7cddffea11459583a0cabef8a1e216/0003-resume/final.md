**E002 は validation の採用候補です**（`meiji_player_gap_heading_v1`、`eligible=true`）。8 clip で82フレームを回収し、新規欠落は0件でした。副指標7件はすべて非劣性で、採点上の差と95%区間はすべて0でした。

| 主指標 | 基準 → 候補 | 差の95%区間 |
|---|---:|---:|
| mesh 可用率 | 99.66465% → 99.89005% | +0.10734〜+0.39006 pp |
| 消失区間 | 46 → 26 | −32〜−9件 |
| heading 差135°以上 | 22 → 22 | 0〜0件 |
| heading P95 | 17.00394° → 17.00394° | 0〜0° |

回収行で残した視点の胴体残差は最大31.33 px、除外視点は最大64.88 pxでした。幾何参照がある64行のうち5行で向きの差が135°以上でした。強い参照を満たした回収行は `clip_023 / P4 / f1282` の1行で、差は81.61°です。root 位置と yaw は基準と全行一致し、回収行の隣接 root 移動は最大5.99 cmでした。目視は未実施です。[各フレームの残差・向き・root 移動 CSV](https://github.com/Motoki0705/tennis-lab/blob/9d5ac398585b813cce76ef8e7e0c3686ac1bb706/outputs/e002/validation.nZiPJn/recovered-frames.csv)

ブランチは `codex/parent-3277-issue-3308-e002`。開始コミットは `0bc1cec7d843ad0b8a50dd12adebf127dd4b0989`、実行コミットは `9d5ac398585b813cce76ef8e7e0c3686ac1bb706` です。4ファイルに101行追加・25行削除し、候補だけ `exclude_single_outlier_view=true` で評価しました。開始コミットと固定評価コミットで生成した参照・基準は、全11 clip で SHA-256 が一致しました。

pytest 35件と pre-commit が通過しました。CPU ジョブ `20261203T030923Z_f43c787979dd_e002-validation` は1,023.497秒で終了コード0でした。全判定、clip 別の得点、目視確認用のフレーム一覧、実行コマンドとハッシュを記録しました。[E002 実験記録](https://github.com/Motoki0705/tennis-lab/blob/9d5ac398585b813cce76ef8e7e0c3686ac1bb706/outputs/e002/validation.nZiPJn/E002.md)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}