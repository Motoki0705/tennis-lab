2問投入の未学習 M2 pilot（LSF **4302**）は全7,168件を完了しました。生成は2,174.50秒から1,701.35秒へ **21.76%短縮**しました。pass@64 の差は −0.89ポイント（対応付き95%区間 −4.24〜1.89）で、比較した全20指標の差の区間がゼロを含みました。この結果を knowledge に記録し、CLI の既定を2問にしました。

混合 SFT の3モデルは同じ条件で **LSF 4303** を実行中です。epoch-01 のモデル digest と生成開始を確認しました。終了済みジョブの GPU 枠消費は2時間40分02秒で、4303の上限4時間30分を足しても8時間以内です。

対象テスト46件と pre-commit が通過しました。4303の完了・Drive照合・4モデルの所要時間外挿と、最新コミットの規約テストを独立ジョブに引き渡しました。[子Issueの進捗記録](https://github.com/Motoki0705/tennis-lab/issues/4370#issuecomment-7623727728)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T143154Z_856f5d37a468_rl-readiness-4370-sft-batch2","20261211T143049Z_bdf6e8b946d7_rl-readiness-4370-verify-batch2"]},"pr":null,"head":"4b9909bec9f6a3547de1ecc5fe4d712688cf8540","verification":[{"status":"passed","summary":"LSF 4302の固定pilot全7,168件、Drive保存、前後の対応付きbootstrapを確認"},{"status":"passed","summary":"2問既定化後のpytest 46件とpre-commitのRuff・mypyに合格"},{"status":"passed","summary":"2問投入のknowledge記録を含む960ノードの検証に合格"}]}