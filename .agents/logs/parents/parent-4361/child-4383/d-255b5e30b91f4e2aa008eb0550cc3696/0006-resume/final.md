{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 4398,
  "head_sha": "3692b4d360c39cedbef4375f9a22642771010720",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "修正前は一時repoで署名付きURLが単体・バッチともにマージされた。修正後は符号化された署名パラメータも検出し、両方をpush前に拒否した。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "修正前は独立cloneからの並行登録で同一DOIのカードが2枚mainに入った。修正後は後続がリモートロックを待ち、先行のマージを基点に再検証した。両PRがマージされ、1枚のカードに両方の要約が残った。"
        },
        {
          "status": "passed",
          "summary": "マージ応答を失った場合はロックを保持し、再送で結果を確認して解放した。関連83件、pre-commit、push前の規約テスト371件に合格した。規約テストは237.66秒で、同じready PRに修正と証拠を反映した。"
        }
      ]
    }
  ],
  "wait": null
}