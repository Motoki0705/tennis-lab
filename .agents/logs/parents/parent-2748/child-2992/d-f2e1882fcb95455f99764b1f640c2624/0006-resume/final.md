**採用候補はありません。** v5 の train 47本・val 11本で、事前登録した10候補すべてが、終了原因48件・得点チーム58件に対して判定・正解・誤確定ともに0件でした。注釈ボール基準では、終了原因26件・得点チーム27件が正解でした。 [比較結果と採否](https://github.com/Motoki0705/tennis-lab/blob/8bfdde9d4db42b1676bf6fdcf9dec002c5fe8c1d/knowledge/runs/run-i2992-auto-ball-coverage/README.md#trainval-の比較と採否)

| 条件 | 3D再現率 実観測 / 補完込み | 着地まで連続 | 返球まで連続 | サーブ試行照合 |
|---|---:|---:|---:|---:|
| v5 注釈ボール | 100.0% / 100.0% | 70/70 | 59/59 | 66/78 |
| 現行 | 41.0% / 41.0% | 0/70 | 0/59 | 15/78 |
| score-035 | 53.9% / 53.9% | 4/70 | 1/59 | 6/78 |
| score-020 | 61.7% / 61.7% | 4/70 | 1/59 | 4/78 |
| gate-off | 41.1% / 41.1% | 0/70 | 0/59 | 13/78 |
| pair-30 | 42.1% / 42.1% | 1/70 | 0/59 | 14/78 |
| reproj-30 | 42.9% / 42.9% | 1/70 | 0/59 | 13/78 |
| reproj-40 | 44.2% / 44.2% | 3/70 | 0/59 | 11/78 |
| linear-3 | 41.0% / 41.5% | 0/70 | 0/59 | 15/78 |
| linear-6 | 41.0% / 41.9% | 0/70 | 0/59 | 15/78 |
| refiner-coordinates | 41.0% / 41.0% | 0/70 | 0/59 | 17/78 |
| refiner-gap-3 | 41.0% / 41.4% | 0/70 | 0/59 | 14/78 |

閾値0.20で新たに有効になった9,373フレームの位置誤差は **p90 15.65 m** でした。再現率は最大になりましたが、サーブ試行の照合は15件から4件に減りました。事前登録の停止条件に従い、候補の組み合わせ、test の採点、本番設定の変更、試験9窓の再評価、全長 Auto の実行と見積もり更新は未実施です。 [split 別集計と選択記録](https://github.com/Motoki0705/tennis-lab/blob/8bfdde9d4db42b1676bf6fdcf9dec002c5fe8c1d/knowledge/runs/run-i2992-auto-ball-coverage/train-val-summary.json)

次はボール検出の担当範囲で、サーブ・着地・返球・終端接触の付近に、参照球に近い候補が二視点以上で同時に揃うかを調べます。候補自体の不足が主なら、固定カメラ校正で既存の X3D/CSN＋DPT T32 と i935 を短区間で比較します。C7 側は、改善した入力を同じ58本と試験窓で再評価する範囲です。

GPU half 枠の占有は **約1時間38分29秒**。CPU 比較での追加 GPU 使用は0秒です。11軌道のハッシュと時刻軸を照合し、代表5条件の保存軌道から集計を再現しました。単体140件、PostgreSQL結合1件、Ruff・mypy・knowledge 検証が通過しました。PR は未作成で、両 branch の CI は実行中です。 [実装 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46480631689) · [記録 CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46481032607)

- 実装 HEAD [`d77c27dda1d9fc59a244a57e3792d6924fe8b59a`](https://github.com/Motoki0705/tennis-lab/commit/d77c27dda1d9fc59a244a57e3792d6924fe8b59a)
- 記録 HEAD [`8bfdde9d4db42b1676bf6fdcf9dec002c5fe8c1d`](https://github.com/Motoki0705/tennis-lab/commit/8bfdde9d4db42b1676bf6fdcf9dec002c5fe8c1d)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}