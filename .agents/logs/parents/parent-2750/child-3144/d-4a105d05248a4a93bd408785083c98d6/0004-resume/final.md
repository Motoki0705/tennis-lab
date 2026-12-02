SFTの4コマンドを `python -m src.tasks.event_vlm.sft` にまとめ、共通のパス契約に登録しました。初回の規約テストで指摘されたCLI入口を修正し、再現手順も更新しました。新旧CLIのテスト6件、pre-commit、knowledge検査が通過しました。

修正後のHEADは `e33affbbb61f507eaa5cc15d2ba0d1cf7a76d8ca` です。このHEADでpush前規約テストと、生成済みデータセットの新CLIによる再照合を実行中です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T134337Z_d656ab4f638e_i3144-sft-prepush-cli"]}}