[#4033 に調査と設計案を投稿しました](https://github.com/Motoki0705/tennis-lab/issues/4033#issuecomment-7535031194)。レビュー済み統計は人のレビューと監査済み方針を待ち、AI推定に基づく統計は `annotated_sequence` を明示して出す案です。

[#3989 の現行 HEAD で選手ID公開が止まることを合成試合で再現しました](https://github.com/Motoki0705/tennis-lab/issues/4033#issuecomment-7535126179)。下流検証では合成試験内だけで必要な索引を用意します。#3989 はマージ前のため、入口への接続は保留です。

合成3クリップの下流検証と、読み取り専用の `match_001` を使う対照構築を、専用PostgreSQLの独立ジョブとして起動しました。再開後に各段の結果とDBの片付けを照合します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T235443Z_20805c86f45c_issue-4033-synthetic-premerge","20261208T235443Z_5cd8109573ed_issue-4033-match001-control"]},"pr":null,"head":null,"verification":[{"status":"passed","summary":"match_001 の目録SHA-256が指定値と一致"},{"status":"failed","summary":"#3989 HEAD 33522df18fed688e51cae4e6dd20cf3abc92b1ad の選手ID公開が合成試合で退避索引の検査に失敗。再現条件を #4033 に記録"}]}