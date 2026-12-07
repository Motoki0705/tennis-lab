`s3_court_pairs.v2` の実装とV6の検証を完了しました。両PRを ready で提出しました。 [実装PR #3809](https://github.com/Motoki0705/tennis-lab/pull/3809) · [記録PR #3810](https://github.com/Motoki0705/tennis-lab/pull/3810)

- reviewed_sequence と Auto の両方で48箇所・220フレームを接続しました。保留は **165 → 93件（43.6%減）**、半開区間で数えた保留フレームは **788 → 568** です。
- 両構成で従来のGT照合 **202/202件** を維持しました。補った区間も、独立したGT IDがそろう **358/358側フレーム** が一致しました。trainの残り6側フレームは参照IDが欠測です。testは件数のみ集計しました。
- ペアが付いた打者は reviewed_sequence で4打、Autoで2打増えました。厳格統計の値が変わったセルはそれぞれ142件と10件です。#3752 の検証時点のHEADと組み合わせたA/Bの照合、理由別の保留、全セル差分は記録PRに収録しました。

回帰895件、push前の規約テスト425件、Ruff、mypy、knowledge検査が通りました。検証の書き込み先は専用DBコピー `tennis-lab-3714-3801-v6` です。Auto の実用統計は再取り込み後の来歴に合わせ、同じ閾値でtrainから方針を再導出しました。マージ後は親の続行指示を受けて、実際の合流版で台帳と統計の差分を照合します。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3809,"head":"bc2f9a963cbc9d4105fd1b72c1d0849660a25f39","verification":[{"status":"passed","summary":"V6の両構成で保留165→93件。既存GT照合202/202件と追加358/358側フレームが一致し、台帳と統計の差分を確認"},{"status":"passed","summary":"回帰895件、push前の規約テスト425件、Ruff、mypyに合格"},{"status":"passed","summary":"記録PR #3810のHEAD e9f293f548c9f03fb7c1581cd7de600fa6617848 で公開集計7ファイルと全セル差分のSHA-256を再現し、knowledge検査に合格"}]}