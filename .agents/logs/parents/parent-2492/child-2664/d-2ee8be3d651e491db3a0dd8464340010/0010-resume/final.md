レビュー4件の修正を [PR #2681](https://github.com/Motoki0705/tennis-lab/pull/2681) に push しました。新 HEAD は `077774460fcc847438a012aaf9138bbc8b63fcbe` です。PR 本文に、各指摘の対処、回帰テスト名、修正前後の結果を記録しました。

pytest 888件、設定監査140境界、pre-commit が合格しました。代替モデルの公開後も旧マーカーから同じ成果を読めること、旧3D候補 ID で追跡側が読み込めること、モデル宣言や box 統合設定の不一致を拒否することを確認しました。新しい保存先の設定と、保存済み4カメラ成果のモデル・重み・TensorRT plan の一致も CPU で確認しました。

新 HEAD の [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/45928147604) は実行中です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"ci","pr":2681,"head":"077774460fcc847438a012aaf9138bbc8b63fcbe","resume_on_success":false}}