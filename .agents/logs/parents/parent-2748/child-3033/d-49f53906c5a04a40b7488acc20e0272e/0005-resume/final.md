[PR #3038](https://github.com/Motoki0705/tennis-lab/pull/3038) に major 3件の修正を push しました。新しい HEAD は `49d0a602503ef02625fea8eb3306ac0d9369cb01` です。PR 本文を更新し、先頭の `Closes #3033` を確認しました。CI は起動済みです。

| 指摘 | 一時的に加えた変更 | 失敗したテスト |
|---|---|---|
| M1 | 抽出をフレーム順に固定 | 欠測・外れ値それぞれ2 seed |
| M1 | 渡された乱数生成器を固定 seed で置換 | 欠測・外れ値それぞれ2 seed |
| M1 | 一様欠測の候補に補間点を含める | 欠測2 seed |
| M2 | 外れ値方向の XYZ を絶対値にする | 外れ値2 seed |
| M2 | 全外れ値で同じ方向を使う | 外れ値2 seed |
| M3 | 最長12フレームから、条件ごとの長さによる適格判定に変更 | 直前・直後・ランダムの3配置 |

M3 は `tests/integration/tennis_scene/ball3d/test_multiview_reconstruction.py` に追加しました。C10 のローダーを再利用し、マージ済みの記録コードと事前登録を直接使って、最長条件で決めた適格性が全強度で揃うことを実装 PR の CI で検証できます。

修正差分はテスト2ファイルです。`degradation.py` と `conditions.py` は復元後に元の Git blob とバイト単位で一致しました。関連 pytest **117件成功（13.94秒、テスト増分5件）**、Ruff・mypy・pre-commit も通過しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}