[PR #3284](https://github.com/Motoki0705/tennis-lab/pull/3284) に追記しました。復号比較で、差が最大のフレームでも描画要素が一致し、凍結済みの v5 側にも同程度の点状の画素差が出たことから、符号化の非決定性による差と判断した旨を記録しました。

main との採番競合を解消するため、監査ノードを178から181へ振り直し、参照リンクを更新しました。PR の実行証拠 JSON は `head_sha` のみ更新しました。

**新しい HEAD** `09dd04cbd1d7c1acd23b84b23f35326cf107fa22`

- `kg_validate.py --check-summary --base-ref origin/main` は851ノードでエラー・警告0件。
- `kg_repro_paths.py` は708参照で欠落・検証不能0件。
- pre-commit は終了コード0。ruff・mypy は対象ファイルなし。
- `.venv/bin/python -m scripts.ci_metrics.prepush` は124件成功、20.26秒。

新しい HEAD で [Knowledge library CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47020967258) の起動を確認しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}