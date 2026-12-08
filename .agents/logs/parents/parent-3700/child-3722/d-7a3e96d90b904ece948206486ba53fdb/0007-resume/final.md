{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3739,
  "head_sha": "f8adf32855161d3208c5edfbbc2a135c53651e86",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "merge-rebind後のレビュアー入力で新HEADを確認し、旧HEADの検証結果が含まれないことを確認した。"}
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "自由記述だけの終了を拒否して担当中の状態を維持した。構造化された受入入力による終了と、保存済みの旧終了記録の読み取りも確認した。"}
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "公開済み・公開待ちの旧通知がある両ケースで、現在の判定根拠と検証済みPRを載せた通知を公開し、終了記録がその通知を参照した。同じ入力を再送しても通知は重複しなかった。"}
      ]
    },
    {
      "id": "B4",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "ワーカー結果とPR本文の双方に検証根拠がない場合、レビューは進行し、成果は未受入と表示された。最終受入は根拠不足を検出し、判断ログに機械検証の成功記録は作られなかった。"}
      ]
    },
    {
      "id": "B5",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "監査用のIssue取得にOSErrorを注入してもレビュー依頼が成功した。判断理由と取得不能の事実が保存され、再配送後の公開プレビューに判断と入力記録が含まれた。"}
      ]
    },
    {
      "id": "B6",
      "status": "fixed",
      "verification": [
        {"status": "passed", "summary": "公開前にmergeable=falseで保留した判断ログを、競合解消後に定期回収の入口から同じPRで公開できた。"},
        {"status": "passed", "summary": "修正をpushしたHEADで指摘別・判断ログテスト143件、関連回帰41件、push前規約テスト418件に合格した。pre-commitと実stateの写しを使ったruntime.verifyも通過し、PR本文に証拠を追記した。"},
        {"status": "not_run", "summary": "運用環境の定期回収サービスの有効化はマージ後に行う。"}
      ]
    }
  ],
  "wait": null
}