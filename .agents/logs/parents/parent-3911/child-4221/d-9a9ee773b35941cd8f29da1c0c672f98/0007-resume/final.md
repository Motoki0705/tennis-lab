{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 4228,
  "head_sha": "66c49f833230f62f3984b8d8dd871dddcf1b16d9",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "修正HEADのOpen WebUIで、install直後の全6モデル構成はvalと理由を送信前に表示。M4・M5のみではvalの比較が両列で完了。M2のみではtrain・valを選べ、trainは送信確認ダイアログまで到達した。"
        },
        {
          "status": "passed",
          "summary": "選択画面を開いた後にリプレイを追加した場合、trainの要求がライブ列とリプレイ列の両方でgateway転送前に止まることを単体テストで確認。B1対象6件と関連88件が通過した。"
        },
        {
          "status": "passed",
          "summary": "pre-commitとpush前の規約テスト272件（230.50秒）が通過。同じready PRへpushし、実画面と要求ログの証拠をPR本文に記録した。"
        }
      ]
    }
  ],
  "wait": null
}