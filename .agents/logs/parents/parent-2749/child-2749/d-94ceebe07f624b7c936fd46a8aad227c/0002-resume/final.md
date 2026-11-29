#2749は、選手の重複観測を再割当するT2を既定経路に統合しました。凍結testでは正しい4人を実測できた時刻が2,187/2,986から2,676/2,986へ増え、IDF1は0.95430から0.97556へ改善しました。外観コストを追加したT1・T3で割当は変わりませんでした。

固定 `multiview-v5` の69本で、現行T0の実測4人未達2,502時刻を再現しました。独立した4視点の確認では、時間分断2,031、有効候補不足211、選別除外88、同一トラック内の別人混入59、重複人物の2枠採用0、判定不能113でした。

現行GVHMRを代表3本の両条件で新規ストアへ再計算しました。4人の配置済みメッシュが揃う時刻は、013で195→453、014で253→460、029で726→988でした。013・029のジョブは出力後にシェルエラーで終了コード2を返したため、別プロセスで全6条件の推論完了、保存配列、入力のSHA-256を照合しました。[再現記録と結果](https://github.com/Motoki0705/tennis-lab/blob/ebac09bae930a0b9997771b327b09ad608b8ec95/knowledge/runs/run-i2749-multiview-tracking-ablation/README.md)

ブランチ `codex/parent-2749-issue-2749-primary` のHEADは `ebac09bae930a0b9997771b327b09ad608b8ec95`。関連20テスト、ruff、mypy、pre-commit、knowledge検証は通過し、代表3本の公開CLI出力も凍結実験のT2と一致しました。統合テスト一式の結果を受けてからpushとPR作成へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T042128Z_c5f245b0ba75_i2749-integrated-tennis-scene-pytest"]}}