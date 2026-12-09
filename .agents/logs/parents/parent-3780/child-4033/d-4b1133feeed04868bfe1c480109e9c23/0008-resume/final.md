実装PR [#4126](https://github.com/Motoki0705/tennis-lab/pull/4126) と記録専用PR [#4127](https://github.com/Motoki0705/tennis-lab/pull/4127) を作成しました。実装PRは #3989 のブランチを基底とする draft です。検証した実装版は `42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56` です。

- **69クリップの `match_001`** は、旧手順と新しい入口で全32表の行数が一致しました。各DBは計10,198行で、不一致は0表です。統計は全3,412セルが一致し、不一致は0セルです。 [表ごとの行数](https://github.com/Motoki0705/tennis-lab/blob/d08ee44aa45aa179d611ef4ee9cbfddf4263366f/knowledge/runs/run-i4033-match-statistics/evidence/table-counts.json)
- **生成済み3クリップの既定モード**は、取り込み・打者・幾何・選手IDまで完了しました。`clip_033` の手前で人手スコアの連鎖が途切れるため、終了原因の保存前に終了値3で停止しました。Human Annotation で間のポイントとスコア・サーバー順を確認し、修正済みの試合を公開して新しい統計出力先で再開する手順を表示します。
- **明示したAIモード**は、3点を抽出して3,092セルを出力しました。`clip_033` では末尾の着地 `e8` がライン際にあり、同じポイントの勝者としてAとBがともに最小コスト経路に残るため、`multiple_candidates` になりました。この推定は観測列を使います。保存済みの推定と同じSHA-256で再現しました。 [実行記録と再現手順](https://github.com/Motoki0705/tennis-lab/blob/d08ee44aa45aa179d611ef4ee9cbfddf4263366f/knowledge/runs/run-i4033-match-statistics/README.md)

| AIモードのセル状態 | 件数 | 点推定値あり | 上下限あり |
|---|---:|---:|---:|
| 完了 | 183 | 163 | 20 |
| 部分集計 | 138 | 138 | 0 |
| 利用不可 | 2,771 | 0 | 160 |

部分集計の主な理由はポイントの途中切れ（100セル）、打球の役割不明（18）、勝者不明（14）です。利用不可ではポイントの途中切れ（455）、確定した得点アンカーの欠如（422）、ポイントに含まれる接触範囲の未確定（162）が主な理由でした。

動画から統計までの入口は次の形です。

```bash
.venv/bin/python -m src.tennis_scene.match_pipeline \
  data/tennis_multiview/matches/match_002 \
  --output outputs/reconstruction/match_002 --players-per-side 2 \
  --statistics-output outputs/statistics/match_002 --statistics-database cleanup --strict
```

合成映像の入口試験では、レビュー保存前に終了値3で待機し、同じコマンドの再実行で `manifest: reused` を表示して終了値0になりました。実データの再構成記録は前段を実行した別の版に固定されているため、公開済み目録から検証しました。明示したAIモードの同じコマンドを再実行し、統計とDBの受領記録を5.631秒で再利用しました。

影響範囲32件、専用PostgreSQLの移行回帰1件、push前の規約テスト272件、pre-commitが通りました。記録PRの実行証拠も公開HEADで照合済みです。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4126,"head":"42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56","verification":[{"status":"passed","summary":"69クリップの対照と全32表の行数・全3412統計セルが一致。不一致0表・0セル"},{"status":"passed","summary":"生成済み3クリップで既定モードの人手スコア待ち、明示AIモードの3092セル生成と同一コマンドの再利用を確認"},{"status":"passed","summary":"合成映像の同一コマンド再開と媒体改変の拒否を確認。影響範囲32件、PostgreSQL移行回帰1件、規約テスト272件、pre-commitに合格"},{"status":"passed","summary":"記録専用PR #4127の公開HEAD d08ee44aa45aa179d611ef4ee9cbfddf4263366f で実行証拠と再現参照を照合"}]}