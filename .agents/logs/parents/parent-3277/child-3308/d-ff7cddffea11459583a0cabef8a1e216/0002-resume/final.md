E002 のゲートを実装し、validation 11 clip の CPU 評価を起動しました。`exclude_single_outlier_view=true` のとき、胴体 inlier のある3台以上のうち1台だけが閾値を超えたフレームで、そのカメラを判定から除き、IDを診断に記録します。既定値は `false` です。

- ブランチ `codex/parent-3277-issue-3308-e002`
- 開始コミット `0bc1cec7d843ad0b8a50dd12adebf127dd4b0989`
- 実行コミット `9d5ac398585b813cce76ef8e7e0c3686ac1bb706`。4ファイル、101行追加・25行削除。[差分](https://github.com/Motoki0705/tennis-lab/blob/9d5ac398585b813cce76ef8e7e0c3686ac1bb706/outputs/e002/implementation.patch)
- pytest 35件通過（新規1件、5.33秒）。pre-commit の ruff・mypy も通過しました。[pytestログ](https://github.com/Motoki0705/tennis-lab/blob/9d5ac398585b813cce76ef8e7e0c3686ac1bb706/outputs/e002/pytest.log)

開始コミットと #3277 の固定評価コミットは研究記録だけが異なるため、両方で参照と無変更の基準を生成し、一致を照合してから固定評価コミットで採点します。採点結果、回収数、回収フレームの品質はジョブ完了後に集計します。[実行スクリプト](https://github.com/Motoki0705/tennis-lab/blob/9d5ac398585b813cce76ef8e7e0c3686ac1bb706/outputs/e002/run-validation.sh)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T030923Z_f43c787979dd_e002-validation"]}}