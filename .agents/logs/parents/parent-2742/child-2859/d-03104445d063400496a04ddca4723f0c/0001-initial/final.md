#2859の比較条件、split、許容幅を実測前に固定しました。設計コミットは `b80744f7b6d8a91d7e2c2415da0354b4fc26c27b` です。[実験記録](https://github.com/Motoki0705/tennis-lab/blob/1919e0f644465f971a479959cc05b484a58fd3ee/knowledge/runs/run-meiji-body-placement-sbr-comparison/README.md)

- v5の21,412ファイルをSHA-256で検証し、全69本の人物payloadと配列ハッシュがv1と一致しました。`multiview_scene_inputs` の実装識別欄は両版で欠けていました。
- clip_000の10条件が完走し、入力配列のハッシュは全条件で一致しました。S0の有効maskとrootの棄却理由は保存版と一致し、root位置差のp95は2.01 µmでした。先行計測は113.2 CPU秒、全体の見積もりは3.35 CPU時間です。
- B0/R1/R2の4視点プレビューを生成し、入力映像のPTSと出力79フレームを確認しました。既存テスト40件、ruff、mypy、knowledge検証も通過しました。[比較動画](https://github.com/Motoki0705/tennis-lab/blob/1919e0f644465f971a479959cc05b484a58fd3ee/outputs/body-placement-sbr-comparison/pilot-preview/swing_clip_000.mp4) · [子Issueの実行記録](https://github.com/Motoki0705/tennis-lab/issues/2859#issuecomment-7252729242)

全69本のS軸、同予算対照、固定validationのB/R軸、残りの動画を生成するCPUジョブは実行中です。完了後に集計を確認し、参照headingの採点とtest評価は #2871 の採点mask固定後に進めます。ブランチは `codex/parent-2742-issue-2859-primary`、HEADは `1919e0f644465f971a479959cc05b484a58fd3ee` です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T074507Z_cdd06ca52244_placement-sbr-phase1"]}}