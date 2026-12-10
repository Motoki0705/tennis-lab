{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3756,
  "head_sha": "09fe31bdce2f9f8bbfb17055f571c2efecc38028",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "親・子のHTTPテストで、Markdown整形によって連結される私的識別子を公開検査で除外し、直前の公開可能な行動と時刻を返すことを確認。整形後の再検査を外す変異は両テストで検出した。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "実行記録を収集するHTTPテストで、公開可能な思考サマリーを詳細の履歴に保持し、一覧では非表示の最新発言より前にある公開可能な発言とその時刻を選ぶことを確認した。"
        }
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "親・子のHTTPテストで、先頭のコードフェンスを飛ばして最初の本文段落を選び、リンクの表示名を使うことと、詳細に公開要約の原文が残ることを確認した。"
        },
        {
          "status": "passed",
          "summary": "同一HEADでChromiumを含む回帰336件、push前の規約テスト194件、pre-commitのRuff・mypyが合格。検証結果をPR #3756に追記し、push済みHEADを照合した。"
        }
      ]
    }
  ],
  "wait": null
}