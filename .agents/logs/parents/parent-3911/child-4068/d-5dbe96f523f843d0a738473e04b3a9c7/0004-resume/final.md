固定 revision の M2 を約7.18 GBの保存済み部分から再開し、最初の試行で shard 1 の200 MBを追加取得しました。追加試行は間隔を空けて最大10回です。

独立ジョブは、全量取得後にファイル別 SHA-256 を照合し、E: の正本に配置して storage tier に登録します。完了後に #4067 が使えるパスと SHA-256 を #4068 に記録し、BF16 の統合・照合へ進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T145436Z_b1be9f0ed35e_i4068-recover-and-place-m2-base"]},"pr":null,"head":"3e6d455681345af37623c9f7140d00393a7d2ca9","verification":[{"status":"passed","summary":"同一HEADで関連テスト51件とpush前規約テスト278件が通過し、リモートHEADと一致"},{"status":"not_run","summary":"未学習M2の全量取得・SHA-256照合・E:正本登録は実行中。BF16統合とD:配置は結果待ち"}]}