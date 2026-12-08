{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 3965,
  "head_sha": "cde6b44d2b0072266efda4768b47c4d4d737a526",
  "responses": [
    {
      "id": "B4",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "v2・v3のQA記録は保存項目v4_manifest_sha256を維持し、生成時に分析DBのmatch_manifest_sha256を渡す。従来の保存形式を再現したJSONLをscoreで読み、両形式の採点結果を確認した。動画QA 27件が5.91秒で合格した。"
        },
        {
          "status": "passed",
          "summary": "例外と解除条件をREADMEに記載した。#2750の作業ブランチcacbb20e1とB4の変更箇所が重ならないことを確認した。"
        }
      ]
    },
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "最終HEADで0004に作成した出典ピンなしの注釈行を0016経由で0017に移行した。行IDと注釈の保持、新規の不正行の拒否、downgrade後の復元を再確認した。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "最終HEADで両方の除外理由を持つ統計を往復移行し、各理由と件数が保たれることを再確認した。日本語ラベルは対照と一致し、キーの重複は0件。フロントエンド183件が合格した。"
        }
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "最終HEADでBOM、空白、Unicodeのエスケープ表現が異なる採否方針を往復移行し、原本のバイト列と参照行のSHA-256が復元されることを再確認した。"
        }
      ]
    },
    {
      "id": "B5",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "最終HEADで再利用した0016 DBが異なる試合を移行前に拒否し、同じ試合では行IDを保って0017へ更新された。空DBからの構築も通過し、対照と全40表の行数、29表の行ID、統計3,412セル、Web API 162応答が一致した。専用のコンテナとボリュームは削除した。"
        },
        {
          "status": "passed",
          "summary": "最終HEADで移行回帰6件が18.34秒、push前の規約テスト370件が240.21秒で合格した。pre-commitも通過し、readyのPR #3965にpushした。PRとIssue #3944に検証結果を掲載した。"
        }
      ]
    }
  ],
  "wait": null
}