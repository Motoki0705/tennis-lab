# #3773: レビュー修正（B1〜B5）の仕上げ

PR #3828 の正式レビューの指摘 B1〜B5 は、親がすべて「修正する」と判断した。修正は head `0f9026da3c359331e77f542a49ea27004c20f2f6` として push 済みで、修正後の版での比較ジョブ `20261207T211611Z_dba8ea38d46a_meiji-v6-3773-blocker-comparison` は正常終了している（279秒、exit 0）。レビューの進行は「PR の head が変わった」で止まっており、親が修正を確認して再開する。`outputs/issue-3773/repair-handoff.md` の続きを行う。

1. 比較の結果（`outputs/issue-3773/repair-comparison/`）を確かめる: 保留の全件が由来を持つこと、厳格統計・確定の件数・方針の群・QA の採否が修正の前後で同じであること、監査と場面データの再出力がバイト一致すること。
2. B1〜B5 のそれぞれについて、修正後の実データでの確認を1つずつ示す。
   - B1: `trajectory_time_unresolved` の保留が、実際に比べた値（生の `time_sigma`、正規化した `velocity_change`）と閾値、どちらの条件が発火したかを持つ。V6 での件数を条件別に出す。
   - B2: Auto のサーバーの保留が、サーバー自身の判断の理由（`court_pair_unresolved` など）で集計される。修正の前後で、原因別の群の件数がどう動いたかを出す。`one_point_per_clip_infeasible` の系列も同じ。
   - B3: ポイントが0件のクリップで得点系列が止まる場合に、後続の点の由来が停止元を参照し、場面データからたどれる。V6 の Auto（観測境界モードの経路。提出済みの比較が oracle 境界だけなら、その経路を通る入力でも確かめる）での件数。
   - B4: 同じクリップの排他的な開始候補が、前後の別ポイントとしてつながらない。V6 での該当件数。
   - B5: 取り込みのスクリプトが、自分で作ったコンテナとボリュームだけを対象にする（ID の固定、既存の同名ボリュームの拒否、SQL と CLI の対象の一致）。
3. 記録 PR #3829 を、修正後の head の結果に更新する（README、`measured/`、`verify.py`、node）。main を取り込む。**node の連番は main と衝突する**（main は 214 まで使っている）ので、振り直して `.sequence` も合わせる。`kg_validate.py --check-summary --base-ref origin/main` と `kg_repro_paths.py` を通す。PR 本文の証拠の文に「未検証」「未確認」「未実施」などの語を入れない（機械検査が、作業が残っていると判定する）。
4. 実装の branch も main を取り込む必要があれば取り込む（#3826 が `ingest/auto.py`、`point_outcome/auto_point.py`、`input_policy.py`、`facts/reader.py` に触れてマージされた。producer `analytics.rule_contact_refinement.v2` の未確認区間の理由 `trajectory_residual_too_large`・`trajectory_direct_observation_gap` による保留が増えるので、その由来も欠けないことを確かめる）。取り込んだ場合は、テストと比較をその head でやり直す。
5. ラベルなしの厳格統計のセル数が 3,304 と報告されている。#3752 の記録では Auto は 3,344 だった。差の理由（構成が違う、対象が違う、など）を報告に書く。

報告には、B1〜B5 ごとの修正のコミットと検証、最終の実装 head と記録 head（完全な SHA）、通した検証（単体・回帰、PostgreSQL、push 前の検査、Ruff、mypy）を書く。
