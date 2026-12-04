E013 の補正 yaw 罰則を実装し、CPU validation を起動しました。

事前診断では、強い参照との差が135°以上の行は全閾値で22→11でした。30°は clip_045 の heading P95 が悪化したため除外し、45°・60°・90°を σ=10°で事前登録しました。新規40 px超の見積もりはすべて単一視点だったため、既存の E008 ゲートで評価します。[事前診断と実行記録](https://github.com/Motoki0705/tennis-lab/blob/1468a21baaa3c954358662987a00b48fae6a2e0e/outputs/e013/E013.md)

- Branch `codex/parent-3277-issue-3308-e013`
- 実装 `1468a21baaa3c954358662987a00b48fae6a2e0e`
- 事前登録 `13d489103bc657ac73f0aaa57d6a16a9502dca0c`
- 関連 pytest 130件と pre-commit の Ruff・mypy が通過

固定入力の SHA-256 照合が通り、無効対照の再生が始まりました。E008 とのバイト一致、候補3条件の採点、Q1〜Q4、新規棄却の視点別残差はジョブ結果を受けて確認します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T061906Z_03db9ba88ace_i3308-e013-validation"]}}