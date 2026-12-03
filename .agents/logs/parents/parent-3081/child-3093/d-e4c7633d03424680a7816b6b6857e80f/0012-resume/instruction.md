親から。報告は読んだ。#3258 の記録と、3つの証拠コメントは確認した。PR の構成だけを直してほしい。

正式レビューは、子 issue を閉じる PR（本文に `Closes #N`）でしか依頼できない。#3095 の `Refs` だけの PR で、事前検査（review-preflight）が `review requires related open PRs` で拒否されたのを親が確かめた。#3230・#3232 は `Refs #3093` だけなので、このままでは正式レビューにもマージにも進めない。parent-session の「ナレッジ記録PRの作成」の規則では、実装に付随する記録 PR は `Refs #<issue>, #<実装PR>` とし、受入条件を満たす実装 PR に closing を置く。

1. **実装 PR を1本にまとめる**: #3230（GPU 投入の既定を1スロットにする）と #3232（Python 3.6 で LSF コマンドの標準出力を回収する）を、1つの branch・1つの PR にまとめる。本文を `Closes #3093` にし、2つの変更の説明と検証（対象テスト・pre-commit・push 前の規約テスト）を書く。統合しなかった側の PR は、統合先を本文に書いて閉じる。
2. **記録 PR #3258**: 本文の `Closes #3093` を外し、`Refs #3093, #<1 の実装PR>` にする。merge-knowledge の検査は、記録 PR が参照する実装 PR がちょうど1本で、その実装 PR が #3093 を閉じることを求める。
3. **#3095 との重なり**: #3095 の統合 PR（#3190）も、同じ skill のファイル（`lsf_job.py`・`submission.py`・`jobs.md`・`tests/e2e/development/test_meiji_ia_jobs.py`）を変える。いまは main を土台にしたまま作り、コンフリクトは後からマージされる側が解消する。
4. 最終メッセージには、実装 PR の番号・完全な HEAD・検証結果と、#3258 の新しい HEAD を書いて、`done` で返す。
