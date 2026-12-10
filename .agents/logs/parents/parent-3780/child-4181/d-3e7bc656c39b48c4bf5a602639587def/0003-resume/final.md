[ドラフト PR #4193](https://github.com/Motoki0705/tennis-lab/pull/4193) を #4126 のブランチ向けに作成しました。Codex のボール注釈をクリップ書き出し直後に移し、同じ注釈をコート向きの判定と三角測量に使います。PR の HEAD `18b149d2b` で回帰17件、push 前の規約テスト272件、Ruff と mypy が合格しました。

`gpt-6.2-sol` / `max` の実データ3クリップは共有GPUキューに登録済みで、結果は未確認です。実行版 `937a6f9f7` と PR の実装コードは同一です。

**親の判断が必要です。** 実機の Codex CLI は指定された `gpt-6.1-tera` を拒否しました。CLI の一覧にある `gpt-6.1-terra` を正式な選択値として採用し、実データ検証を進めてよいか確認をお願いします。 [CLI の確認結果](https://github.com/Motoki0705/tennis-lab/issues/4181#issuecomment-7573296629)

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":4193,"head":"18b149d2b412e7090ade67c4e57f31accb8c39eb","verification":[{"status":"passed","summary":"対象HEADで回帰17件（44.04秒）、push前の規約テスト272件（261.51秒）、Ruffとmypyに合格"},{"status":"not_run","summary":"gpt-6.2-solの実データ結果は未確認。共有キューIDは0-8203128220081745130_2026-12-10T03-02-59-918254869Z_143668_i4181-gpt-6-2-sol.job、実行版は937a6f9f7daf230b6776e17a11cdf010455c5683"},{"status":"failed","summary":"Codex CLIがgpt-6.1-teraを終了値1で拒否。gpt-6.1-terraを正式名にする判断が必要"}]}