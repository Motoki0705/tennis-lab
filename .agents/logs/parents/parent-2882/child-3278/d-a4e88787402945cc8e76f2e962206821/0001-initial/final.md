記録専用の [PR #3284](https://github.com/Motoki0705/tennis-lab/pull/3284) を ready で作成し、Knowledge library CI の起動を確認しました。

- Branch `codex/parent-2882-issue-3278-primary`
- HEAD `6d2f331fc78dc3a52011f6e50a17a19409070203`

公開版69本では4人実測率が94.59%→99.24%、4人配置率が90.74%→97.33%、最長メッシュ欠落が1,007→62フレームでした。両版で有効な行の位置差は p95 約3 µm で、改善は主に実測・配置が揃う範囲に現れました。自動連結は確定 GT 271/271件に一致し、ペア適合率・再現率も各9,047/9,047でした。GT ID が付かない配置1,970行の内訳と、標準5入口での各69/69本の読み戻しも記録しました。

身体反転は代理指標で評価し、比較動画は4本です。作業ストア版との比較で3本の動画の SHA-256 が変わった原因は未確認です。監査と読み戻しは公開時の実行記録に基づきます。

`summary_impact: updated` としました。公開版が #2748 の標準入力になるため、主要指標と監査へのリンクを標準 pipeline 節に追加しました。関連する記述を短くし、summary は19,995文字に収めました。

| 変更ファイル | サイズ |
|---|---:|
| [.sequence](https://github.com/Motoki0705/tennis-lab/blob/6d2f331fc78dc3a52011f6e50a17a19409070203/knowledge/nodes/tennis_scene/.sequence) | 4 B |
| [監査 run ノード](https://github.com/Motoki0705/tennis-lab/blob/6d2f331fc78dc3a52011f6e50a17a19409070203/knowledge/nodes/tennis_scene/000178-run-i3113-meiji-v6-quality-audit.md) | 12,248 B |
| [run README.md](https://github.com/Motoki0705/tennis-lab/blob/6d2f331fc78dc3a52011f6e50a17a19409070203/knowledge/runs/run-i3113-meiji-v6-quality-audit/README.md) | 5,347 B |
| [publish-verification.json](https://github.com/Motoki0705/tennis-lab/blob/6d2f331fc78dc3a52011f6e50a17a19409070203/knowledge/runs/run-i3113-meiji-v6-quality-audit/publish-verification.json) | 576 B |
| [quality-audit.json](https://github.com/Motoki0705/tennis-lab/blob/6d2f331fc78dc3a52011f6e50a17a19409070203/knowledge/runs/run-i3113-meiji-v6-quality-audit/quality-audit.json) | 254,674 B |
| [summary.md](https://github.com/Motoki0705/tennis-lab/blob/6d2f331fc78dc3a52011f6e50a17a19409070203/knowledge/summary.md) | 34,305 B |

run ディレクトリは既存スクリプトを含めて合計 **295,959 B** です。同梱した JSON 2件は原本とバイト一致しました。

- `.venv/bin/python .agents/skills/knowledge-control/scripts/kg_validate.py --check-summary --base-ref origin/main` は847ノードでエラー・警告0件。
- `.venv/bin/python .agents/skills/knowledge-control/scripts/kg_repro_paths.py` は701参照で欠落・検証不能0件。
- `.venv/bin/pre-commit run` とコミット時のフックは終了コード0。ruff・mypy は対象ファイルなし。
- `.venv/bin/python -m scripts.ci_metrics.prepush` は124件成功、18.84秒。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}