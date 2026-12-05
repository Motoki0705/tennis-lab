#3611 の実装を `main` 宛ての ready PR として提出しました。[PR #3631](https://github.com/Motoki0705/tennis-lab/pull/3631)

- V6 の395局面から4選手分の1,580行を保存し、API と全件照合しました。座標あり1,388行、欠測192行です。欠測の内訳は終点未確定156、ペア割当未解決29、選手未観測4、身体配置無効3でした。確定勝敗69点と、得失点別のゾーン割合36セルも一致しました。
- サーブ・打球・終点の3例を映像と照合しました。腰の2D観測と身体ルートの再投影の差は42点で中央値5.52 px、最大17.93 pxでした。床面位置の絶対誤差は未計測です。[照合画像](https://github.com/Motoki0705/tennis-lab/blob/a5f912dd6fa6422c88820b4f31b5c3144e75bdea/outputs/positioning-3611/position-overlay.jpg)
- 対象回帰203件、prepush 290件、pre-commit、TypeScript の契約型検査が通りました。最終抽出の前後で既存13コンテナの状態とマウントが一致しました。初回の空DB構築時に #3590 の一時コンテナ1件が一覧から消えたことは、PR に記録しました。

ブランチは `codex/parent-3538-issue-3611-primary`、HEAD は `a5f912dd6fa6422c88820b4f31b5c3144e75bdea` です。GitHub CI は起動済みで、結果は親のレビュー進行に引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}