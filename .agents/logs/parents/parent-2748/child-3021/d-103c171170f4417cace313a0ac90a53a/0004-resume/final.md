PR #3030 のレビュー指摘 M1 に対応し、HEAD `9b13049e37b412f9db42a4ae63ec06a116d7b0b5` を push しました。PR本文の検証欄も更新しました。[PR #3030](https://github.com/Motoki0705/tennis-lab/pull/3030)

- **LOESS前の座標**が範囲外の行を追加しました。`before_near` を外すとその行が受理され、テストが失敗しました。
- **参照3Dが無効**で2視点の2D参照が揃う行を追加しました。`reference.available` の条件を外すと比較母集団に入り、テストが失敗しました。
- **1440×1080の距離換算**は対角長比で約16.34204 pxです。幅比の15.0 px、高さ比の20.0 pxへの置換をそれぞれ検出しました。

4通りのミューテーション後に実装をバイト単位で復元しました。確定差分はテスト1ファイルです。pytest 104件、Ruff、mypy、pre-commit、C7の1チャンク87フレームの照合が通りました。PR CI は親に引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}