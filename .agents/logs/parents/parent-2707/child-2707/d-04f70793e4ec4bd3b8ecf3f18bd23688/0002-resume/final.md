連続入力の評価基盤を `codex/parent-2707-issue-2707-primary` にコミットしました。完全 HEAD は `e32943fe9033e9a4b11445e5dc8c4374fa0f9f73` です。

固定媒体24系列を照合し、stride 1 の13,656入力、採点点列に一致する stride 2 の6,844入力、定常計測300件の速度 manifest を生成しました。保存予測8条件は各6,844画像を再採点し、両 IoU の全体 Recall が既存 receipt と一致しました。層別・時間診断・bootstrap を [baselines.json](https://github.com/Motoki0705/tennis-lab/blob/e32943fe9033e9a4b11445e5dc8c4374fa0f9f73/outputs/meiji-temporal-detr-detection/baselines.json) に保存しました。CPU 集計は42.94秒です。

| 対照、score ≥ 0.50 | Recall@0.50／0.75 | 小人物 Recall@0.50 | 完結欠測 P95（採点点） | 交差時の独立2箱（521ペア点） |
|---|---:|---:|---:|---:|
| DINO PT16 | 95.62%[local path] | 93.41% | 16.55 | 195 |
| DINO TRT16 | 95.59%[local path] | 93.41% | 14.15 | 195 |
| RF-DETR-L PT16 | 95.94%[local path] | 93.80% | 14.10 | 199 |
| RF-DETR-L TRT16 | 95.92%[local path] | 93.79% | 13.70 | 198 |
| ECDet-L O365 PT16 | 95.79%[local path] | 93.39% | 15.10 | 215 |
| ECDet-X O365 PT16 | 96.04%[local path] | 93.68% | 14.30 | 217 |
| RT-DETRv4-L PT16 | 95.31%[local path] | 92.84% | 14.00 | 214 |
| RT-DETRv4-X PT16 | 95.48%[local path] | 92.85% | 16.90 | 196 |

共通閾値での最良対照は、全体 Recall@0.50 が ECDet-X、全体 Recall@0.75 が DINO TRT16、小人物 Recall@0.50 が RF-DETR-L PT16 です。JSON には難例層ごとの最良対照と95%CIも記録しました。元フレーム単位の完結欠測と物理的な再出現遅延は N/A です。

**変更ファイル12件**

- `src/tennis_scene/evaluation/player_pose/` の `temporal_detection.py`、`detection_bootstrap.py`、`README.md`
- `knowledge/runs/run-meiji-temporal-detr-detection/` の `media_plan.py`、`protocol.py`、`score_baselines.py`、`sequence_outputs.py`、`speed.py`、`speed_assets.py`、`README.md`
- `tests/unit/tennis_scene/evaluation/player_pose/` の `test_temporal_detection.py`、`test_temporal_detection_run.py`

**検証と受け渡し。** 新規12件を含む30件が7.27秒で通過し、pre-commit の Ruff・mypy と、単フレーム8条件の CPU 資産照合も通過しました。初回の pre-push 規約テストは212件通過しましたが、短時間と見込んだ直接実行が278.81秒かかりました。指定のローカル job で同じ HEAD の検証を取り直しており、現在は資源待ちです。push と GPU 投入はその結果確認後です。

assets 統合後は、各 `SeriesKey` の `reset`、`step`、`flush` を `SeriesLedger` に接続し、raw と native track を別条件で採点します。観測ありの track 行を使った ID 診断と、時系列モデルの GPU 実測が残っています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T173640Z_33f875554c89_temporal-detection-prepush"]}}