レビュー指摘2件を修正し、旧READMEからの移動先対応表を更新しました。[PR #2822](https://github.com/Motoki0705/tennis-lab/pull/2822)

- `format.md` に「1 run = 1ノード」を明記しました。ローカルの成果物パスの扱いは、Git管理下の参照や削除記録とあわせて確認できるよう、保守仕様の「成果物参照の検査」に集約しました。
- Web UI READMEに、規模拡大時は本文取得と検索をサーバ側に分離し、検索用indexを生成する場合も保存済みMarkdownを正本とする方針を記載しました。

`kg_validate.py --check-summary` は比較元あり・なしともに795ノード、エラー・警告0件でした。関連pytest 94件、PR差分全体のpre-commit、見出し参照52件の照合が通過しました。

`codex/parent-2708-issue-2817-primary` に `eed8e8f9a21cbaef2a9b431ac65a1c21c51a83d8` をpushし、`Knowledge library` CIの起動を確認しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}