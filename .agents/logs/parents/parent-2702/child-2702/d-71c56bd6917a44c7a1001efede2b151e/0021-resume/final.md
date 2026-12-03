[比較 node](https://github.com/Motoki0705/tennis-lab/blob/8c05c6582ae08fa2d121a2ac3e6c3070cd2cb69a/knowledge/nodes/player_detection/000012-run-meiji-codetr-dinov3-detection.md) と採番ファイル、[summary](https://github.com/Motoki0705/tennis-lab/blob/8c05c6582ae08fa2d121a2ac3e6c3070cd2cb69a/knowledge/summary.md#L75) を `8c05c6582ae08fa2d121a2ac3e6c3070cd2cb69a` にコミットしました。`summary_impact` は `updated` です。Co-DINO Swin-L PT16 を高 Recall のオフライン追試候補に加え、実BBoxで選手IDと3D品質を確認する方針を反映しました。

merge-base に対する knowledge 検証は840 nodeでエラー・警告ともに0件、関連テストは4件通過しました。pre-commit の Ruff と mypy は対象ファイルなしでした。pre-push の規約テストを起動済みで、通過後に push し、PR #3197 の完了条件5に node のリンクを追加します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T051031Z_b5e842c9ea1c_codino-knowledge-node-prepush"]}}