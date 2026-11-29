# 正式レビューのmajor 2件への対応（PR #2822）

親が両方の指摘を妥当と判断した。同じbranch・PRで修正する。

1. **ノード保存規約の欠落と二重管理**
   - 旧READMEの「**1 run = 1ノード**」（同じ実行の結果を複数のrunノードに分けない）を、保存仕様の正本 `knowledge/docs/format.md`（ノードとIDを扱う節）に明記する。入口READMEの要約にも誤解のない形で残してよいが、規約本文は1か所にする。
   - ローカルの `log` / `output_dir` / checkpoint 等のパスをCIで存在検査しない規約が `format.md`（artifactsの節、90行目付近）と `artifacts-and-maintenance.md`（検査器の節、56行目付近）の両方にある。どちらか一方を正本にし、もう一方からは見出しリンクで参照する。正本の選択理由をPR本文に書く。
2. **Web UI READMEの拡張方針を保持**
   - `knowledge/webui/README.md` 末尾では固定件数「現在の200ノード規模」だけを取り除き、「数千〜数万ノードに拡大する際は本文取得と検索をサーバ側に分離する必要がある」「別途生成したindexを正本として維持しない」という方針は件数に依存しない表現で残す。

修正後、旧README→移動先の対応表（PR本文）を更新し、`kg_validate.py --check-summary`（`--base-ref` 付きも）、関連pytest、pre-commitを通してcommit・pushする。PR番号・完全なHEAD・確認結果を報告して `state: "done"` を返す。CIの完了は待たない。
