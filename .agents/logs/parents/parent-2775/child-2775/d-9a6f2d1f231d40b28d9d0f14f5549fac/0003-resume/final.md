実装と固定キャッシュ回帰の記録を push し、2件の ready PR を作成しました。両 PR の CI は起動済みです。

- 実装 `codex/parent-2775-issue-2775-primary`、HEAD `430344b07d40dc47875f605c10946f96e336fda6` [PR #2879](https://github.com/Motoki0705/tennis-lab/pull/2879)
- 回帰記録 `codex/parent-2775-identity-cache-record`、HEAD `d377dffda34039663a43c2ab87dedf9414bab89f` [PR #2880](https://github.com/Motoki0705/tennis-lab/pull/2880)

合成ストアの `rule`・`refiner`・詳細注釈の3経路で、ローカル ID の入れ替わりをまたいだ連結、`auto_link` 付き SceneResult v5、動画単位のサイドカー出力を確認しました。元の全 NPY メンバーはバイト単位で一致し、v5 厳格検証、`validate_scene_result_arrays`、`load_player_identity_sidecars` を通過しました。既存の `multiview-v5` も69クリップを再検証し、`status="verified"` でした。

固定キャッシュ69クリップの CPU 回帰では、3プリセットの結果を再現しました。

| プリセット | 回帰結果 | 連結 CPU 時間 |
| --- | --- | ---: |
| `match_default` | test Pair F1 1.000、FMR 0、誤更新 dev・test 各0/28 | 17.578 ms |
| `open_set_safe` | 未登録誤受入 dev 0/136、test 0/135 | 10.463 ms |
| `match_high_occlusion` | test Pair F1 0.969711、FMR 0 | 70.226 ms |

既定の記述子集約と連結は合計42.655 msでした。6軸の設定と不正入力の拒否を含む197テスト、および依存を補って再実行した集計50テストが通過しました。ruff・mypy・pre-commit も通過しています。KPR の crop・プロンプト・保存は CPU の偽エンコーダで検証し、実動画での GPU 再構成・再推論は未実施です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}