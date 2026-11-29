# 追加依頼（記録PR #2902）: main との競合解消

記録PR #2902 が main と競合している（`mergeable: CONFLICTING`）。原因は knowledge ノードの連番で、main 側にすでに `knowledge/nodes/tennis_scene/000115-run-meiji-ball-selector-comparison.md` と `000116-run-i2743-player-motion-d0.md` があり、`.sequence` は 116。#2902 の `000115-run-i2753-terminal-cause-gt.md` と `.sequence` がぶつかっている。

1. origin/main をこのブランチ（`codex/parent-2753-issue-2753-gt`）へ merge し、knowledge-control の手順（ノード番号の採番・`.sequence`・索引や summary の参照）に従って、このPRのノードを main の次の番号へ付け替える。手で連番を推測せず、knowledge の採番ツールや検査があればそれを使う。ノードの内容と run 記録の内容は変えない。
2. knowledge 検査と pre-commit を通して push し、PR本文の `## 実行証拠` の `head_sha` を新しいHEADに更新する（GT確定ファイルとそのSHA-256は変わらないことを確かめて書く）。
3. 記録PR #2904（branch `codex/parent-2753-issue-2753-score-eval`、base はこのブランチ）は触らない。親が別に対応する。

最終メッセージに新しいノード番号・新HEAD・検査結果を書き、PR CI 完了前に `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}` で終える。
