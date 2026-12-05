棄却付き候補を含む独立再生を、`5999c528758680bcfeda0f5f4f4895af873103cd` にコミットしました。1クリップ1得点を保ち、最小棄却の世界と全合法世界を両モードで集計します。追加2件を含む関連テスト10件、Ruff、mypy、pre-commit が通りました。

現行 DP は終端までの棄却数が最小の経路を残し、同じ点に対応する候補で値が一致すれば確定します。 [経路の選択](https://github.com/Motoki0705/tennis-lab/blob/5999c528758680bcfeda0f5f4f4895af873103cd/src/tennis_scene/analytics/point_outcome/sequence/lattice.py#L61) · [確定判定](https://github.com/Motoki0705/tennis-lab/blob/5999c528758680bcfeda0f5f4f4895af873103cd/src/tennis_scene/analytics/point_outcome/sequence/joint_evaluation.py#L110)

再計測と集計をローカルジョブに投入しました。終了後に表1〜3、clip_041 の棄却イベントとフレーム、既存の棚卸しとの一致を確認してから push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T004138Z_4652635119f9_e001-candidate-bounds"]}}