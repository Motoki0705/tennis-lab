{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 2791,
  "outcome": "repaired",
  "head_sha": "b50961fef10535a74fe84be2f95b3d7c60795008",
  "summary": "mainとの競合2件を解消し、同じPRへpushしました。mainのV5アーカイブ拡張とチェックサム検証を取り込み、シーン公開時の生成ノード明示とschema/version照合を維持しました。キャッシュidentityの再計測値はPR本文に記録しました。",
  "verification": [
    "単体テスト131件、FP32互換・イベントキャッシュの結合テスト16件、代表のvideo batchと共有memory契約2件の計149件が通過しました。",
    "pre-commitのRuffとmypy、git diff --checkが通過しました。対象内の旧importは0件で、互換manifest 12件はmainとバイト一致しました。",
    "実データのV5再生成は未実施です。push後のCI判定は親の進行CLIに引き継ぎます。"
  ],
  "parent_request": null
}