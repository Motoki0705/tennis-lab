#3611 の位置抽出・保存、得失点で絞り込める API、版付きのゾーン割合を実装しました。HEAD は `a5f912dd6fa6422c88820b4f31b5c3144e75bdea` です。[API 契約](https://github.com/Motoki0705/tennis-lab/issues/3611#issuecomment-7438427322)

- V6 は395局面、1,580行。座標あり1,388行、欠測192行でした。欠測の内訳は終点未確定156、ペア割当未解決29、選手未観測4、身体配置無効3です。
- V6 の先行照合では保存行と API の全1,580行、ゾーン割合36セル、確定勝敗69点が一致しました。映像はサーブ・打球・終点の3例を2視点で確認しました。
- 最終HEADで対象回帰203件、pre-commit、TypeScript の契約型検査が通りました。初回の空DB構築中に #3590 の一時コンテナ1件が一覧から消え、残る11件の状態とマウントは一致しました。

最終HEADでのV6再照合と prepush は独立ジョブで実行中です。両方の成功を確認してから push し、main 宛ての ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T132431Z_8ec3670c7923_positioning-v6-verify-final","20261205T132432Z_c42c98a2f857_prepush-3611"]}}