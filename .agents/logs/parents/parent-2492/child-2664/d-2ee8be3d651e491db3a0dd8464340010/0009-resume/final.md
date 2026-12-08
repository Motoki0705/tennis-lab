[PR #2681](https://github.com/Motoki0705/tennis-lab/pull/2681) のレビュー4件を修正しました。修正前に各回帰テストの失敗を確認し、修正後に合格しました。

- 代替モデルの成果を組み合わせ別に保存します。同じクリップを上書き指定なしで公開し、旧マーカーと旧 `scene.json` から同じ成果を読めることを確認しました。
- 固定した旧3D候補の成果 ID と実行キーを再現し、その ID で追跡側から読み込めることを確認しました。
- モデル宣言の矛盾やカメラ間の閾値・backend・重み・engine の差を拒否します。旧 DINO＋ViTPose-H の入力も検証しました。
- 公開時に実行計画と同じ設定を照合し、box 統合の有無が異なる成果を拒否します。

ローカルコミットは `077774460fcc847438a012aaf9138bbc8b63fcbe` です。既定経路のキャッシュ回帰、pre-commit、4カメラの保存済みモデル設定と TensorRT plan の CPU 照合が通りました。全体の設定一覧テストと設定監査を起動しました。結果確認後に push し、PR の実行証拠を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261127T021040Z_b050cd9bc060_i2664-review-round1"]}}