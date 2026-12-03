LSF `3455` は入力21点を照合した後、資産 preflight で停止しました。skill が作る worktree 名 `src` が、選手対応付けの設定パス `src/tasks/...` と衝突したためです。入力取得・照合の実測は動画5点が106.640秒、標準資産16点が109.945秒で、Drive の終端記録に残っています。 [#3095](https://github.com/Motoki0705/tennis-lab/issues/3095)

新しい worktree 名を `checkout` にする修正を ready PR にしました。HEAD は `2ab76b16d0b7ad01b49a25c9017a92002540d8c3` です。旧配置の片付けを含む対象テスト30件、pre-commit、push 前規約テスト120件が成功しました。 [PR #3264](https://github.com/Motoki0705/tennis-lab/pull/3264)

LSF `3456` を1スロットで再投入し、`RUN` と実行版 `e828ed96eee0268acc884c1333a176a48f9ac214` を確認しました。WSL は同じ版・設定・入力で preflight 27件を通過し、人物検出の成果物が生成されています。LSF 完了後の照合・回収ジョブも登録しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T133340Z_e34b326d5204_e2e-3095-meiji-layout-recover"]}}