# #3504 正式レビュー major 5件の修正と、新しいPRへの置き換え

あなたの worktree は PR #3503（branch codex/parent-3481-issue-3481-primary、HEAD 554183f916f0a445f7f7f7ee2d6181364889222a）から作られている。#3503 の実装（親 #3481 の合意事項、子 #3504 の Acceptance checklist）を引き継ぎ、正式レビューの major 5件をすべて修正する。修正後、このbranchから **#3504 を閉じる新しいready PR** を作る（本文1行目 `Closes #3504`、2行目 `Refs #3481`、`Supersedes #3503` も記載。#3503 の本文の受入表・実行証拠を新HEADで更新して引き継ぐ）。#3503 は親が閉じるので触らない。

## 採用した指摘（すべて修正）

1. **発行元を確認せず集約Issueとして採用する**（parent/feedback.py:71, :102）: 本文マーカーだけで期間索引に入れている。正規の発行元（CLIが認証しているGitHubアカウント、`gh api user` の login 等。全親とtimerが同じアカウントで動く）の作成したIssue・コメントだけを期間索引・項目として採用する。発行元が違う候補は作業候補からの除外は維持したまま、`problems`（periods/list/rotate の診断）に出し、期間判定・close・作成を止めない。
2. **集約本文の更新失敗で期限切れの強制closeが止まる**（issues/feedback.py:294, parent/feedback.py:213, :274）: 本文の一覧はGitHubの本文上限に十分収まるサイズ上限を設け（例: 共感数上位から入る分だけ、残りは件数と `feedback list` への案内）、コメント原本は変えない。さらに本文更新が失敗しても、期限切れのcloseと次期間の生成は進める。失敗は黙って捨てず、結果JSONの `errors` に残して終了値を非0にする（close・生成を実行した後で）。fake GitHubで、巨大な一覧と本文PATCH失敗の両方を確認する。
3. **担当レジストリが異なると同一期間の作成と再送を防げない**（parent/cli_impl.py:767）: 集約用のロックとreceiptを `--state-dir`（担当レジストリ）から独立した、ユーザー共通の固定の場所に置く（既存の共有state配置の慣習に合わせる。環境変数でテスト用に差し替え可能にしてよい）。異なる state-dir からの timer と add が同じロック・receiptを使い、作成が重複しないことをテストする。
4. **コメント一覧の反映遅延中に古いsnapshotが通る**（parent/feedback.py:348, :373）: 書込み（add/empathize/take）が成功したコメントIDを上記の共通の場所に記録し、snapshot照合時に、記録済みの先行投稿が一覧にまだ現れていなければ（一覧の遅延）古いsnapshotを拒否し、再照合を求める。list の応答でも未反映の先行投稿があることを示す。fake の一覧遅延を再現してテストする。
5. **ops-reportの期間検索から集約Issueが調査入力に入る**（ops-report/README.md:483, lib/review_tools/retrieval_github.py:531, :575）: ops-report の調査親・子が使う GitHub検索入口で、ラベルとマーカーの両方を使って集約Issueを除外する（既存の証拠用・提案Issueの扱いとの整合も確認し、同じ判定関数を使う）。通常Issueと集約Issueが混在する応答でテストする。同様に作業候補・調査入力にissueを列挙する他の入口がないかも確認し、あれば同様に除外する。

## 検証と報告

- 各指摘に対応するテスト（上記）を追加し、影響範囲のpytest、pre-commit、`.venv/bin/python -m scripts.ci_metrics.prepush` を通す（長くなる場合は local job で宣言）。
- 新PRの本文に、指摘5件それぞれの修正内容と証拠を表で示す。
- 実GitHubへの集約Issue作成・ラベル同期・timer導入はしない（dry-runは可）。
- 最終報告に新PR番号・完全HEAD・検証結果を書く。
