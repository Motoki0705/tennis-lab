正式レビューの3件を修正し、`codex/parent-2750-issue-3136-primary` のHEAD `1cc44d59d37a9d48119284845882887b086831de` にコミットしました。 [PR #3191](https://github.com/Motoki0705/tennis-lab/pull/3191)

- 保存PTSを候補・MP4窓・入力の相対時刻まで引き継ぎ、`15991/4500` 秒の回帰テストを追加しました。Meijiの既存1,347窓は、候補との対応とJSON表現が一致しました。
- 上位manifestのハッシュを起点に、split manifestの用途・行・ラベル本文を照合します。評価ラベルのtrain指定を含む4ケースを検証しました。
- 採用前に画像群のハッシュを照合します。確認動画と結果台帳がある状態で、JPEGの差し替えと欠落を検出しました。

pre-commitと関連pytest 48件（29.95秒）は成功しました。部分版の再生成、実データ12本・167イベントの時刻照合、push前の規約テストは登録済みです。結果を受け取ったら再生成前後のハッシュを確認し、PR本文を更新してpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T052157Z_e6c0dbc78bfa_i3136-round1-prepush","20261202T052305Z_13c396007ac0_i3136-round1-offline"]}}