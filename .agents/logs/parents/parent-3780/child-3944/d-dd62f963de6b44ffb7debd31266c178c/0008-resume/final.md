{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3965,
  "head_sha": "e629c8a0df2e6fde4e9fab95b67449097f4a433c",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "PostgreSQLで0004に作成した出典ピンなしの注釈行を0016経由で0017に移行した。行IDと注釈の保持、新規の不正行をCHECK制約が拒否すること、downgrade後の行の復元を確認した。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "両方の除外理由を含む統計を移行し、excluded_by_annotationと既存のexcluded_annotationの件数がそれぞれ保たれ、downgradeで元のキーに戻ることを確認した。日本語ラベルは対照と一致し、キーの重複は0件。フロントエンド183件が合格した。"
        }
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "BOM、空白、Unicodeのエスケープ表現が異なる採否方針を移行し、downgradeで各原本のバイト列と参照行のSHA-256が復元されることを確認した。"
        }
      ]
    },
    {
      "id": "B4",
      "status": "needs_parent",
      "reason": "改名後のscoreは旧フィールドを持つ保存済みv2/v3を拒否する。READMEには生成時のコードで採点する手順を記載した。同じ採点入口で互換性を維持するには、旧形式の厳密な読み取りと新規出力の形式番号の採番を承認するか、QAの保存フィールドを改名対象から外す判断が必要。"
    },
    {
      "id": "B5",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "実試合から作った専用の0016 DBで、異なる試合のピンは移行前に拒否され、同じ試合は行IDを保って0017に更新された。空DBからの構築も通過し、対照との比較で全40表の行数、29表の行ID、統計3,412セル、Web API 162応答が一致した。"
        },
        {
          "status": "passed",
          "summary": "修正コミットのpre-commitと、push済みHEADでの規約テスト370件が合格した。規約テストの所要は259.68秒。検証結果をreadyのPR #3965とIssue #3944に掲載し、検証専用のコンテナとボリュームを削除した。"
        }
      ]
    }
  ],
  "wait": null
}