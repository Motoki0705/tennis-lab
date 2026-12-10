[#4033 に既存手順の実測を追記しました](https://github.com/Motoki0705/tennis-lab/issues/4033#issuecomment-7535401608)。検証版は `33522df18fed688e51cae4e6dd20cf3abc92b1ad` です。

- `match_001` は既存手順で監査済み方針を導出し、69クリップの統計3,412セルを生成しました。方針ありと strict の値・分子・分母・区間・状態は全セルで一致しました。
- 全件 `test` の合成3クリップでは、取り込み監査、打者、幾何、自動選手IDまで動きました。`annotated_sequence` は統計2,454セルを生成し、確定点が0件のため全セルが `unavailable` でした。

最初の合成試行では、改変拒否の試験で書き換えた動画を渡したため、終了原因の保存が SHA-256 不一致で止まりました。全238ファイルが目録と一致するコピーを用意し、空のレビュー履歴で終了原因の保存と選手位置がどこまで進むかを別ジョブで確認しています。最初の2ジョブの専用DBは片付けを確認しました。入口への接続は #3989 のマージ後です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T000623Z_ba734db6b762_issue-4033-synthetic-verified-input"]},"pr":null,"head":null,"verification":[{"status":"passed","summary":"match_001 69クリップの既存DB構築・方針監査・統計3412セルを確認。方針ありとstrictで値・分子・分母・区間・状態が一致"},{"status":"passed","summary":"合成3クリップで取り込み監査・打者・幾何・自動ID・annotated_sequenceの出力を確認。全2454セルがunavailable"},{"status":"failed","summary":"初回の合成試行では改変拒否テスト後の映像を渡したため、終了原因の保存で意図どおりSHA-256不一致を検出"},{"status":"passed","summary":"合成試合の別コピーは目録の全238ファイルが一致。初回2ジョブの専用コンテナとボリュームの片付けを確認"}]}