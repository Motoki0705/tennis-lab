`codex/parent-2707-issue-2707-primary` に HEAD `b4948eb4af89c41141f5f4560078ecf555f656f1` を push し、同じ SHA の CPU CI を起動しました。確認時点ではキュー待ちです。 [CPU CI #46827242733](https://github.com/Motoki0705/tennis-lab/actions/runs/46827242733)

規約テスト212件は249.13秒で成功しました。knowledge 検証を止めていた未追跡の Python キャッシュ11件を除去し、再検証では838ノードでエラー・警告ともに0件でした。

両モデルの PT16 smoke は成功しました。TRT16 は TAQ-MOTR が非有限 logit で停止し、MeMOTR が BBox・score の一致基準に未達でした。両 TRT16 条件を本番比較から外し、PT16 の全7条件と同一ジョブでの速度比較へ進めるか、親の判断が必要です。 [GPU 実行証拠](https://github.com/Motoki0705/tennis-lab/blob/b4948eb4af89c41141f5f4560078ecf555f656f1/knowledge/runs/run-meiji-temporal-detr-detection/gpu-qualification-results.json)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}