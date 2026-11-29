# #2832 続き: 記録PR #2876 をmainに追従させる

親が #2876 の受入を照合し（診断の再実行でバイト一致、外部参照の初版モデル名・実行IDが無い点は人間が既知の限界として受け入れた）、記録専用のマージを依頼した。しかし `merge-knowledge` が「PR test merge parents do not match the pinned base and HEAD」で止まった。PRのbase SHA が `d54ff4d` のままで、GitHubのテスト用マージは新しいmainの上に作られているため。

1. このbranchへ最新の `origin/main` をmergeしてpushする（rebaseしない）。記録の内容は変えない。競合があれば解消し、理由を報告する。
2. 新HEADで、PR本文の `## 実行証拠` と同じコマンド（`diagnose_reference_offsets.py` の再実行と `cmp`、同梱テスト、Ruff、mypy、`kg_validate.py --check-summary --base-ref origin/main`、`kg_repro_paths.py`）を実行し、実行証拠の `head_sha` と結果を新HEADで更新する。
3. 新HEADの `Knowledge library` の pull_request run が起動したことを確認する。

新HEADと、生成JSONのSHA-256が `8eaf6edeb87366a03acce13b190b4b1dada2b163ec8979ee273b2e21711f9af9` のままであることを報告し、CI完了前に `state: "done"` を返す。
