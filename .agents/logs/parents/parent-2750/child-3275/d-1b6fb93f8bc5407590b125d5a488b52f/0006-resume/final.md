#3275 の収集・選別・群監査の実装と結果を、ready PR #3295 にまとめました。branch `codex/parent-2750-issue-3275-primary` のHEADは `128c04a427ba269d2baf0022ec4e815dff8db437` で、CIは実行中です。 [PR #3295](https://github.com/Motoki0705/tennis-lab/pull/3295) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46955930425)

関連pytest 115件（4.84秒）、push前の規約テスト436件（228.17秒）、pre-commitが通過しました。新しいCLIで母集団・標本・判定資料を再生成し、既存の監査結果と合わせて4ファイルのSHA-256が一致しました。

train候補399,999トークンのうち、初回監査で群内の全節が通過した本文は9,292トークンでした。4層すべてで重大欠陥が見つかり、**受入済みは0トークンで、10万トークンの目標は未達**です。日本語ソフトの全節通過は672トークンで、除外標本では23群中11群に取りこぼしがありました。 [監査結果と費用](https://github.com/Motoki0705/tennis-lab/blob/128c04a427ba269d2baf0022ec4e815dff8db437/knowledge/nodes/event_vlm/000006-run-i3275-wide-text-pilot.md)

親には、今回の結果を記録として統合して #3151 の広い本文の固定を保留するか、日本語ソフトの回収と関連性の選別を見直すかの判断をお願いします。同規模の監査を繰り返すと、実測入力約1,399万トークンに対してキャッシュ込みの残枠は約1,101万トークンです。再監査へ進む場合は、改訂後の対象と費用の見積もりが必要です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}