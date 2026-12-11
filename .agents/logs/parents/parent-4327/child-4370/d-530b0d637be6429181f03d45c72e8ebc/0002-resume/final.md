基準 pilot（LSF 4298、固定112問×64件）を完了し、Drive と knowledge に記録しました。生成は **2,174.50秒**で3工程の62.7%を占め、entropy は1,272.66秒、採点は22.34秒でした。生成は7,266,102 token、打ち切り率は96.41%でした。固定4 completion の直接 softmax 照合では最大差1.91×10⁻⁶ natsでした。

問ごとの生成条件 v1 と seed を維持して、最大4問を同時投入するよう変更しました。4299は vLLM の投入時と完了時で返る ID の違いにより停止しました。対応を修正し、回帰46件と pre-commit に合格した版を **LSF 4300** で実行中です。終了済みジョブの GPU 枠消費は3,809秒です。[子Issueの進捗記録](https://github.com/Motoki0705/tennis-lab/issues/4370#issuecomment-7620154217)

4300の完了・Drive照合・前後比較と、周辺・規約テストを独立ジョブへ引き渡しました。比較結果を確認して混合 SFT 3モデルの pilot と全 val の所要時間見積りに進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T121648Z_a8ad761b2d24_rl-readiness-4370-optimized-m2","20261211T121409Z_07c7cb715be7_rl-readiness-4370-verify-optimized"]},"pr":null,"head":"288944c92f408c485ec489dc9d8bed64bc86f315","verification":[{"status":"passed","summary":"LSF 4298の固定pilot全7,168件、Drive保存、4 completionの直接entropy照合を確認"},{"status":"passed","summary":"最適化修正版の対象pytest 46件とpre-commitに合格"},{"status":"passed","summary":"基準計測のknowledge記録をkg_validate.py --check-summaryで検証し、958ノードでエラー・警告なし"}]}