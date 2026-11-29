**親判断が必要です。** 標準の `event_detection.method=rule` は SceneResult v3 を出力し、現行 v5 の厳格バリデータは v4 の詳細注釈イベントを要求します。詳細注釈の既存経路は明治の固定ベンチマークに紐づいています。新規動画で既存イベント配列をバイト単位で保持するには、`source=auto_link` の v5 で予測イベントの契約を許容する必要があります。この変更を #2775 の範囲に含めるか、受入対象を詳細注釈済みの v4 入力に限定するか、判断をお願いします。 [v5 の検証](https://github.com/Motoki0705/tennis-lab/blob/ac08d5cbd5e62feac9736652b896f1346c0e56e9/src/tennis_scene/ball_event_schema.py#L147) · [詳細注釈の入力条件](https://github.com/Motoki0705/tennis-lab/blob/ac08d5cbd5e62feac9736652b896f1346c0e56e9/src/tennis_scene/pipeline/components/event_detection.py#L119)

ブランチ `codex/parent-2775-issue-2775-primary` のローカルコミット `ac08d5cbd5e62feac9736652b896f1346c0e56e9` に、連結コア、6設定軸、3プリセット、`run_video_batch` 接続を実装しました。合成ストアではローカル ID が入れ替わる2クリップを連結し、v5 とサイドカーの厳格検証、既存 NPY 全メンバーのバイト一致、保存済み CLIP 特徴の再利用、失敗クリップがある場合の公開停止を確認しました。関連 pytest は158件通過し、pre-commit の ruff・mypy も通過しました。KPR の crop・プロンプト・保存は CPU 上の偽エンコーダで検証しました。

#2746 の研究用 worktree に残っていた固定キャッシュ原本を SHA-256 で照合し、全69クリップを GPU 再推論なしで再生しました。

| プリセット | 回帰結果 | 全69クリップの連結 CPU 時間 |
| --- | --- | ---: |
| `match_default` | test F1 1.000、FMR 0、誤更新 dev・test 各0/28 | 20.398 ms |
| `open_set_safe` | 未登録誤受入 dev 0/136、test 0/135 | 14.123 ms |
| `match_high_occlusion` | test F1 0.969711、FMR 0 | 82.437 ms |

既定プリセットは記述子集約を含めて 52.246 ms でした。再現スクリプトと記録をローカルに用意し、ナレッジ検証も通過しました。イベント契約の判断待ちで、push と実装・記録 PR の作成は保留しています。 [回帰記録](https://github.com/Motoki0705/tennis-lab/blob/ac08d5cbd5e62feac9736652b896f1346c0e56e9/knowledge/runs/run-i2775-player-identity-cache-regression/README.md)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}