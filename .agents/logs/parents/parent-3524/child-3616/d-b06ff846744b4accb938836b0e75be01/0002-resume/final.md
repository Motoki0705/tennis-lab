#3616 の削除を完了し、`codex/parent-3524-issue-3616-primary` の HEAD `d5d554b314526dac372fbf21f592ae8b4bf37617` にコミットしました。選手配置・球の光線ショット、旧 v1 読込、廃止ショット専用の plate 区間指定と縮小を削除しました。

Reveal・選手視点・標準の身体配置などの CPU テスト184件と pre-commit が通過しました。削除対象の識別子は、現行コードと文書では廃止モジュールの規約登録12件に限られます。打者監査のテストは合意記録10の訂正に従い対象外です。

同じ HEAD の prepush を起動しました。成功確認後に push し、`Closes #3616` 付きの ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T134942Z_53ecb81c9665_prepush"]}}