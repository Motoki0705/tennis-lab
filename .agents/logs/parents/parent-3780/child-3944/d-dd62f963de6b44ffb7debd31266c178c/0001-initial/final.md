#3944の改名とPostgreSQL移行をコミットし、pre-commitが通りました。[分類表と改名対応](https://github.com/Motoki0705/tennis-lab/issues/3944#issuecomment-7508140704)

初回の対照比較では、DB全40表の行数、29表の行ID、統計3,412セルの全項目が一致しました。Web APIの除外理由の並びも保つよう名前を調整し、最終版の再構築、API比較、回帰テスト、push前の規約テストを独立ジョブで実行中です。`match_001` の36,606ファイルから改名対象の識別子は見つかりませんでした。

親判断に返す事項は、既存DBの移行履歴の整理と、作業開始時のmainでも不足していた軌道の欠測理由4件の日本語ラベルです。統計CLIのテスト1件は10秒でタイムアウトし、最終検証ジョブに単独再試行を含めています。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T064905Z_cf2281ca6204_i3944-verified"]},"pr":null,"head":"e909f967b7c91432967c913063dc7a52c3c801b0","verification":[{"status":"passed","summary":"最終HEADの改名コミットでruffとmypyのpre-commitに合格。match_001の36,606ファイルで対象名0件"},{"status":"passed","summary":"先行構築でDB全40表の行数、29表の行ID、統計3,412セルが一致"},{"status":"failed","summary":"作業開始時のmainと候補の双方で軌道の欠測理由4件の日本語ラベルが不足。統計CLIの並行実行テスト1件はタイムアウト"},{"status":"not_run","summary":"最終HEADのDB・API照合、回帰テスト、push前規約テストは独立ジョブで実行中"}]}