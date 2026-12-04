knowledge検証の35件のエラーは、作業ブランチに未取り込みだったmainの追加ファイルと採番を、削除として比較した結果でした。mainの `4642dcf62d02dac6e4693ba6ea69aac9a8f00283` を取り込み、Round 3の記録と計測CLIがマージ前後で一致することを確認しました。

新しいHEADは `de42e3892a156b8613b8f67456864c1a5ff827e8` です。pre-commitと関連pytest 95件（2.04秒）が通過しました。取り込んだmainのSHAを比較元に固定してknowledge検証とpush前規約テストを再起動しました。通過後にdraft PR #3256を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T022334Z_b70dedbb5b37_corpus-review-round3-merged-main-prepush"]}}