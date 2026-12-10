{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 4126,
  "head_sha": "d6975ae6139cfcaf20fa17e3c31cc992424571d6",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "合成試合を公開した後、同じ入力と出力先で --players-per-side を1から2に変更した。目録の再利用と分析の呼び出しより前に終了値1となり、新しい出力先を求めることを確認した。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "合成シングルス3クリップを専用PostgreSQLで処理した。AIモードは終了値0、既定モードはレビュー待ちで終了値3、レビュー保存後は終了値0。統計JSONとレビューの来歴を確認した。短い合成例の統計セルは全件 unavailable。コンテナとボリュームの削除も確認した。"
        },
        {
          "status": "passed",
          "summary": "シングルスのサーバー割り当てと得点候補、および勝者が欠けたレビュー行を候補なしで保留する回帰テストに合格した。"
        }
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "レビュー後の通し試験で ingest-audit.json、進捗、SHA256SUMS のハッシュが一致した。旧監査を保持した完了済み出力についても、統計を再利用して監査を更新する回帰テストに合格した。"
        }
      ]
    },
    {
      "id": "B4",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "目録とSHA256SUMSを維持して同期MP4を差し替え、新しい出力先からAI集計を開始した。DBを作成する前に終了値1で拒否された。旧実装では同じテストが終了値0を検出した。"
        },
        {
          "status": "passed",
          "summary": "公開HEADのpre-commit、影響範囲150件、push前の規約272件が合格した。readyのPR #4126 に検証結果と実測を追記した。"
        }
      ]
    }
  ],
  "wait": null
}