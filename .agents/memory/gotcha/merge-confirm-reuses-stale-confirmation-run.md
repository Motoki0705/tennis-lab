---
title: merge-confirmは、同じPRの組み合わせの古い確認runを権限情報が古くても再利用する
summary: 合意更新後にmerge-confirmが続行できないときは、未確認の別のマージ済みPRを加えて組み合わせを変え、新しいrunを作る。
applies_to: all
source: '#2741 の PR #2835 マージ後確認（2026-11-29）'
created: &id001 2026-11-29
last_verified: *id001
evidence: '2026-11-29、#2741。PR #2835 の確認run f66dbc03 は、agree 再実行前の execution_basis で作られていた。merge-confirm --prs 2835 はこのrunを再利用し、merge-continue は権限の不一致で拒否された。merge-confirm --prs 2835 2876 では新しいrun 0ba9bdee が作られ、止まっていた2本のrunから対象を移して、2件とも completed になった。'
citations:
- path: .agents/ops/review/post_merge.py
  symbol: register
- path: .agents/ops/review/merge_gate_impl.py
  symbol: continue_progression
---

`merge-confirm --prs` の `register` は、PRの組み合わせが同じ既存の確認runを見つけると、新しいrunを作らずにそれを返す。そのrunに保存された権限情報（`execution_basis_sha256`）が、`agree` の再実行で古くなっていても再利用される。古いrunを `merge-continue` で続けると、`progression execution authority changed` で拒否される。

回避策: 確認がまだ取れていない、別のマージ済みPR（同じ親の子を閉じたもの）を `--prs` に加える。組み合わせが変わると新しいrunが現在の権限情報で作られ、`parent_wait` で止まっていた進行から各PRの対象を移す（`parked_claims`）。古いrunは `parent_wait` のまま残るが、PRのleaseは持たない。

根本の修正は、`register` の再利用条件で権限情報を照合すること。改善候補として記録済み。
