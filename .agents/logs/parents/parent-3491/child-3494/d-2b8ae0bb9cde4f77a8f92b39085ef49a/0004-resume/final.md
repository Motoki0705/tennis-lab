[#3502](https://github.com/Motoki0705/tennis-lab/pull/3502) の CI 修正は、合意済みの4本とは別にモード指定が必要な3箇所が見つかったため保留しました。draft の HEAD は `99bba5b0e9e514009a6213624dd70e97771f7438` です。

- C21 の [repro.sh](https://github.com/Motoki0705/tennis-lab/blob/99bba5b0e9e514009a6213624dd70e97771f7438/knowledge/runs/run-i3392-match-sequence-analytics/repro.sh#L39) は、`annotated_sequence` ingest に必須の `--sequence-terminal-mode` を渡していません。
- C23 の [replay_conditions.py](https://github.com/Motoki0705/tennis-lab/blob/99bba5b0e9e514009a6213624dd70e97771f7438/knowledge/runs/run-i3449-sequence-error-propagation/replay_conditions.py#L243) と [control_parity.py](https://github.com/Motoki0705/tennis-lab/blob/99bba5b0e9e514009a6213624dd70e97771f7438/knowledge/runs/run-i3449-sequence-error-propagation/control_parity.py#L429) は、`project_sequence` の必須引数 `terminal_mode` を渡していません。

範囲外の動画バッチテストは手元で1回再実行し、28.60秒で成功しました。結果と上記3箇所を PR 本文に記録しました。

この3箇所を変更例外に加えるか、当時の固定コミットでの再現を前提に4本の修正を進めるか、判断をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}