記録専用のready PR [#3466](https://github.com/Motoki0705/tennis-lab/pull/3466) は、HEAD `ef21cbd53de3c04db168adebdeae21eccf6064ae` でKnowledge CIに合格しました。CI成果物でHEADの一致と `kg_validate`・`kg_repro_paths` の成功を確認し、最新mainに対しても `.sequence` 196番の重複はありませんでした。 [CI実行結果](https://github.com/Motoki0705/tennis-lab/actions/runs/47241422160)

固定7本のE2Eは **6,735.94秒 → 5,102.81秒（24.2%短縮）**。三角測量の最大座標成分差は0.953674 µm、下流の最大3D距離は0.009261 mmで、合意した同値基準を満たしました。 [比較レポート](https://github.com/Motoki0705/tennis-lab/blob/ef21cbd53de3c04db168adebdeae21eccf6064ae/knowledge/runs/run-i3304-fixed-seven-e2e/README.md)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}