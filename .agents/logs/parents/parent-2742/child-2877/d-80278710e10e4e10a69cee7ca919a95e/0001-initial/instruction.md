# 担当：子Issue #2877「分割前に自身の作業があった親でも、記録専用PRをmerge-knowledgeでマージできるようにする」

受入条件と範囲の正本は #2877 の本文。本文の「具体的な変更内容・対象範囲」と「Acceptance checklist」をすべて満たす。

## 背景（親が確認した事実）

- #2742の記録PR #2829 は、`parent --parent 2742 merge-knowledge --prs 2829 ...` で parent_wait（`target_stopped: #2742`）になった。`progression_backend.py` の `human()` は、`KNOWLEDGE_MERGE` のとき `stopped_targets` に `self.parent` を加え、`child_stopped(bodies[n], task.get("stopped", False))` で判定する。#2742の本文には作業状況節がなく、親自身のtask `tasks["2742"]` が `stopped: true` なので停止と判定される。
- `parent --parent 2742 resume --child 2742` は「stop/resume requires an open target or a completed target with an existing worker」で拒否される。分割後の `work_items()` が子だけを返すため。
- `create-child` の分割の前提（`session.py`）は、親自身の作業が `work_targets.stopped_self_work` であることを要求する。つまり、分割前に作業を始めた親は、必ずこの状態になる。
- #2743（別の親）も同じ形で記録PR #2865 が止まっている。こちらは親本文に「作業状況・停止事項」節が残り、最終行が `parent-task-status:v1 state=stopped` のmarker。`child_stopped()` はmarkerをtaskのstoppedより先に読む。

## 作業

1. 最新のmainから始める。PRのbaseはmain。本文の先頭に `Closes #2877` と `Refs #2742, #2743` を書く。
2. 記録マージの停止照合だけを、#2877の本文どおりに直す。判定の部品（例：分割済みの親自身の作業が引退済みかどうか）は `work_targets` の既存の述語を使い、同じ規則を2か所に書かない。
3. 回帰テストを、既存のprogression・knowledge mergeのテストの流儀に合わせて書く。
   - 進む場合：#2742の形（作業状況節なし、task.stopped=True、全担当が終了済み、正式な子あり）と、#2743の形（本文の最終行がstopped marker、task.stopped=True、helperを含む全担当が終了済み、正式な子あり）。
   - 保留する場合：親自身の作業が停止中で未終了、親自身の作業に採用結果（verification）がある、正式な子がない（単独Issue）、子が停止中、`needs-human`。
4. 規則をops/parentまたはreviewのREADMEの該当箇所に1か所だけ追記する。
5. 変更範囲のテスト（`tests/` 配下のparent・review・progression・knowledge関連）とpre-commitを通す。
6. 実データでの確認：修正したcheckoutのCLIで、#2742の現状態に対して停止照合だけを読み取り専用で評価し、`target_stopped` にならないことを確かめる方法があれば行う（GitHubへの書込み・マージはしない）。できなければ理由を書く。
7. commit・pushしてready PRを作る。PR番号・完全なHEAD・テスト結果を報告し、PR CI完了前に `state: "done"` を返す。

## 注意

- GitHubへの書込みは、このPRのpushとPR作成だけ。#2829・#2865のマージ操作はしない（親が行う）。
- 共有stateの直接編集で回避しない。
- session ID、ローカルの絶対パス、利用者の個人情報を公開テキストに書かない。
