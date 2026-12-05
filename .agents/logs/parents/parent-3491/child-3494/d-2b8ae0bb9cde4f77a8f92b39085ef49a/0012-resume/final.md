参照 v2 の生成資料4ファイルを元の形式で移し、run ノードに登録しました。4ファイルの SHA-256 が一致し、run の手順で全69点を検証して同じ v2 を再生成できました。[run の README](https://github.com/Motoki0705/tennis-lab/blob/79c6c604a85a3be2c14df5baee201c7e8e6c7c3f/knowledge/runs/run-i3494-terminal-cause-gt-v2/README.md)

関連 pytest は5件成功しました。`kg_validate` はエラー・警告0件、`kg_repro_paths` は欠落・検証不能0件でした。今回のコミットには Ruff・mypy の対象ファイルがありませんでした。

ローカル HEAD `79c6c604a85a3be2c14df5baee201c7e8e6c7c3f` で push 前の規約テストを開始しました。成功確認後に push し、PR を ready にします。[Draft PR #3502](https://github.com/Motoki0705/tennis-lab/pull/3502)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T235618Z_d4a6717fcc96_issue3494-prepush-reference-run"]}}