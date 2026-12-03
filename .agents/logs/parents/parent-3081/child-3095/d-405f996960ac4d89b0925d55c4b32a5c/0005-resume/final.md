`3448` は LSF で `EXIT` を確認済みです。開始前に取り消したため、Drive の初回記録には `submitted` が残っています。 [#3095](https://github.com/Motoki0705/tennis-lab/issues/3095)

DINO の初期化エラーは、WSL と meiji-ia の標準環境の両方で再現しました。DINOv3 の Torch Hub が segmentation の読み込み時に CUDA 拡張を先に import していたため、共通ローダーで明示選択されたバイナリを先に照合するよう修正しました。回帰テストは修正前に失敗し、修正後に成功しました。WSL の実バイナリで DINOv3 と DINO の初期化も通り、pre-commit が成功しました。

修正は別ブランチ `codex/parent-3081-issue-3095-dino-extension-order` の `e828ed96eee0268acc884c1333a176a48f9ac214` にコミットしました。push 前検証の完了後に別 PR を作り、両環境でこの版の標準 CLI を実行します。meiji-ia の再投入は `--cpus 1` で行います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T125154Z_43e11364c9d8_e2e-3095-dino-verification"]}}