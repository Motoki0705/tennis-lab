G90F45 の配置 code を取り込み、標準 GVHMR 経路で 8 項目を有効にしました。FastHMR は従来の配置設定を使います。局所再配置後の回転、物理 heading、角速度・角加速度がメッシュと一致する合成テストを含め、診断関連の pytest 34 件と全コミットの pre-commit が通りました。

branch は `codex/parent-3277-issue-3403-primary`、HEAD は `337d4f9b1bce8fde0cc89bafd3b47c2ee2b17421` です。候補の validation 11 本の SHA-256 照合、関連 pytest、push 前の規約テストはローカルジョブへ投入済みです。PR は未作成です。

基準の再生は設定読み込みで停止しました。公開済み validation 11 本すべてに新設 8 項目がなく、`PlacementClip.config()` が override なしの読み込みを拒否します。また、区間外の保持で root が有効になった場合、`StageRecorder.finish()` の角運動計算が例外になることを合成ケースで確認しました。採点経路は `stages.py` の `renderer_rotation()` で組立後のメッシュの回転を復元します。`StageRecorder` は段階別の診断を担当します。 [#3403 の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3403#issuecomment-7374127739)

親には、保存済み設定で欠けた新設 8 項目に無効値を補う互換処理と、区間外の保持に対応する `StageRecorder` の診断修正を、この PR に含めるか判断をお願いします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T094121Z_63255cc07924_i3403-validation-candidate","20261203T094255Z_5b89cbcafc38_i3403-placement-pytest","20261203T094121Z_94d4a5bad170_i3403-prepush"]}}