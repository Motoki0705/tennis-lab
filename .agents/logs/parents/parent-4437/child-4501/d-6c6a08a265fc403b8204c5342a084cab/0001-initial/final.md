#4501 の実装を `a6f9c4829` にコミットしました。

- 未使用モデルと固定長推論を削除し、注釈を標準の ConvNeXt #935 に切り替えました。
- 関連テスト242件と pre-commit が合格しました。
- Hydra 4構成と小型 DPT・query・mHC の出力・勾配が削除前と一致しました。
- 実際の #935 の重みでも合成JPEGの予測保存・再開を確認しました。実 campaign は未実行です。

規約テスト、広範囲のCPU回帰、学習CLIの1更新を独立ジョブで開始しました。結果受領後に push、ready PR 作成、main との全体CI比較を進めます。PR本文案は `[local path]` に保存済みです。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T155316Z_c6f1493de43a_i4501-prepush","20261212T155317Z_f3b9e7006897_i4501-cpu-regression","20261212T155317Z_45683594ec92_i4501-cli-smoke"]},"pr":null,"head":"a6f9c482921921bbc69572f9f61202531db26d33","verification":[{"status":"passed","summary":"関連pytest 242件合格（58.49秒）、ruff・mypy合格"},{"status":"passed","summary":"基準版54c2caf79とHydra 4構成が一致。小型DPT・query・mHCのstate・出力・勾配が完全一致"},{"status":"passed","summary":"小型ConvNeXtのJPEG予測保存・再開・レビューと、実際の#935重みでの合成JPEG8枚の保存・再開を確認"},{"status":"passed","summary":"削除対象のクラス・設定・schema・モジュール参照検索は該当なし"},{"status":"not_run","summary":"全体CIのmainとの差分確認はpush・PR作成後に実施"}]}