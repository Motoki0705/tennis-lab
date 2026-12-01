#3021 の主因は **2D受理**でした。事前登録の規則で、実観測3Dが欠けた2,815フレームのうち1,992（70.8%）が2D受理に帰属しました。[事前登録・集計・再現手順](https://github.com/Motoki0705/tennis-lab/blob/fc30e076752f5c1d0eaff4bc0b2b5c5d3c4b0698/knowledge/runs/run-i3021-ball3d-stage-diagnosis/README.md)

| split | 比較フレーム | 2D候補の欠落 | 2D受理の欠落 | 3D復元の欠落 |
|---|---:|---:|---:|---:|
| train 47本 | 5,184 | 383 | 1,680 | 318 |
| val 11本 | 1,177 | 46 | 312 | 76 |
| 合算 | 6,361 | 429 | 1,992 | 394 |

FHD相当20 px未満の候補が2視点以上に揃った割合は閾値前で92.5%、受理後で57.5%でした。3D欠落率は終端事象の前後で80.7%、返球の前後で75.1%でした。チャンク境界で時刻が対応しなかった1フレームは別計上しました。

T32比較・test採点・C6の再評価は今回の分岐では対象外です。GPU使用は0秒でした。次の子Issueでは、最高スコアの点選択、閾値、線形ゲート、consensus、LOESS の各処理で近傍候補がどれだけ落ちるかを切り分ける案を記録しました。

58本のフレーム別証拠から24通りの集計を再計算し、保存結果と一致しました。pytest 41件（新規4件）、実データ照合、Ruff、mypy、pre-commit、knowledge 検査を通過しました。PR CI は親レビュー時の確認事項です。[#3021 の実行証拠](https://github.com/Motoki0705/tennis-lab/issues/3021#issuecomment-7291954609)

実装 HEAD `9c9afdc810be21c355d3b7ddee3869791a912467`、記録 HEAD `fc30e076752f5c1d0eaff4bc0b2b5c5d3c4b0698` は push 済みです。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}