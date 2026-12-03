ViT-LのCPU照合とB=1 ONNX exportを検証し、記録を `ae48fe9dfa2e0c389c07999490e36a260cee0313` にコミットしました。

- CPUの前処理・BBox・スコアは公式 `simple_test` と完全一致しました。219件を検出し、9件がスコア0.50以上でした。
- 同じフレームのCUDA PT16でもスコア0.50以上の9件すべてが対応しました。IoU P05は0.97569で、共通基準の0.98を下回りました。
- ONNX exportは289.09秒、成果物は701,498,617バイトでした。グラフ検査とSHA-256照合が通りました。TensorRT実機buildとparityは未計測です。[実行記録](https://github.com/Motoki0705/tennis-lab/blob/ae48fe9dfa2e0c389c07999490e36a260cee0313/knowledge/runs/run-meiji-codetr-dinov3-detection/CODINO.md)

関連テスト51件、ruff、mypy、knowledge検証が通りました。最終HEADの規約テストを登録し、結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T175846Z_5e9ecef226c4_codino-final-prepush"]}}