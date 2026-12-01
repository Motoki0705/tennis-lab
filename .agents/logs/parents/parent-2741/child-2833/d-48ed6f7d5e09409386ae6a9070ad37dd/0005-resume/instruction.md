# #2833 続き: node番号を115へ振り直す

マージ直前の照合で、別の親のnode `knowledge/nodes/tennis_scene/000114-run-i2775-player-identity-cache-regression.md` がmainに入り、`tennis_scene/.sequence` が114になっていた。#2897 をこのままmergeすると114が再び重複する。

1. 最新の `origin/main` をこのbranchへmergeする（rebaseしない）。
2. `000114-run-meiji-ball-selector-comparison.md` を `000115-run-meiji-ball-selector-comparison.md` に移し、frontmatterの `sequence: 115` と `tennis_scene/.sequence` の115を合わせる。`knowledge/summary.md`・run README・その他からこのnodeへのリンクをすべて新しいパスに直す。記録の内容（数値・本文）は変えない。
3. 新HEADで、PR本文の `## 実行証拠` と同じコマンドを実行し、`head_sha` と結果を更新してpushする。`kg_validate.py --check-summary --base-ref origin/main` はfetch直後の最新mainで実行する。

親はmerge直前にもう一度mainの番号を照合する。#2743 の #2865 は、このPRのmerge後に116へ振り直す予定。

新HEADと、b58aecc からの差分が「mainの取り込み＋番号とリンクの変更」だけであることを報告し、CI完了前に `state: "done"` を返す。
