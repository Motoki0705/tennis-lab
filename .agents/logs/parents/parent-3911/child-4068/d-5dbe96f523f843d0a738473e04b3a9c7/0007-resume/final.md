`92bf5761256358c88ed33f99c25734a833be5e24` のpush前規約テストは278件合格し、リモートのHEADも一致しました。

E:の初回配置は、補助スクリプトがA1の統合重みとは別の未学習ベースを原本と比較したため中断しました。CLI出力の `model_path` でA1本体を選び直し、原本9ファイルと登録SHA-256 `14571772bb20…` の一致を確認しました。参照先を修正し、E:の残り3版の配置・照合を再実行しています。 [#4068の検証記録](https://github.com/Motoki0705/tennis-lab/issues/4068#issuecomment-7556800848)

再開後は各版の照合ログを確認します。D:はBF16だけで1.98 GB不足するため、全4版をE:から読む案と `m2-base` だけをD:に置く案の判断が残っています。PRは未作成です。 [容量と読み込み時間の実測](https://github.com/Motoki0705/tennis-lab/issues/4068#issuecomment-7556662181)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T154706Z_90c29541d35a_i4068-republish-and-verify-mvp-E"]},"pr":null,"head":"92bf5761256358c88ed33f99c25734a833be5e24","verification":[{"status":"passed","summary":"対象テスト52件とpush前規約テスト278件に合格し、リモートHEADも一致"},{"status":"passed","summary":"A1のCLI出力で原本9ファイルと登録SHA-256の一致を確認"},{"status":"not_run","summary":"D:への配置とミラー照合は容量不足のため親判断待ち"}]}