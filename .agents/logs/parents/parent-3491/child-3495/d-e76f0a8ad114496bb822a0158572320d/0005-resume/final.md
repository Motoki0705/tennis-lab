E007 を `505aa37b1756ae91e33feed1134fa1bbcfc417ea` にコミットしました。`--clip-policy one_point_per_clip` を明示すると、全試合 DP は各クリップで1回だけ得点します。点の前後の非得点区間と棄却費用を保持し、合法な経路がなければ条件名と理由を返します。 [実装](https://github.com/Motoki0705/tennis-lab/blob/505aa37b1756ae91e33feed1134fa1bbcfc417ea/src/tennis_scene/analytics/point_outcome/sequence/joint.py#L300)

追加3件を含む関連テスト75件、Ruff、mypy、pre-commit が通りました。train の全28条件の評価と baseline 比較、E001 の上限再診断を投入しました。結果を受け取り次第、clip_041・clip_042 の確定値と e011 の採点を照合してから push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T010047Z_67e4af750be9_e007-evaluate","20261205T010047Z_64ab706dcb04_e007-diagnosis"]}}