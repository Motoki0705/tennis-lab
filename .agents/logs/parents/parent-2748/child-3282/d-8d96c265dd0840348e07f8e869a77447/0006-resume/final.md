major 1〜3 の修正を同じ PR に push し、本文の実行証拠を更新しました。CI は進行中です。[PR #3310](https://github.com/Motoki0705/tennis-lab/pull/3310)

最終 HEAD は `7cc618cfc7272d6cf4f47232375c22106bc9b7f8` です。3件の修正は `a71ed2d8c93e5be5dc375ba71d5dd18ad2044537` にあります。

- **再連結**。疑わしい ID に依存する個人・チーム・両チームのエンドを保留します。再連結前の試行は確定でき、疑わしい開幕ロスターからの A/B 対応も保留します。
- **打者 root の欠測**。手首と ID が有効でも、サーバー個人・チーム、サーブエンド、サービスコートを理由付きで保留します。
- **サービスコートの競合**。S2 が競合と判定した打者を候補に残し、同じ半面を支持する場合はサービスコートを確定できます。

固定 V6 の各69点・94試行を再生成しました。GT ID と `match_default` の両条件で、3つの理由それぞれについて確定から保留に変わった点・試行は **0件** でした。候補 JSON は旧版とバイト単位で一致しました。保留理由の集計、比較表、再現時に照合する SHA-256 を更新しました。[監査記録](https://github.com/Motoki0705/tennis-lab/blob/7cc618cfc7272d6cf4f47232375c22106bc9b7f8/knowledge/runs/run-meiji-v6-player-observations/README.md)

関連テスト92件、最終 HEAD の対象テスト15件、pre-commit、規約テスト293件が通過しました。規約テストは264.50秒、再現は34.834秒でした。knowledge 検証はエラー・警告0件で、再現した3ファイルのハッシュはすべて固定値と一致しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}