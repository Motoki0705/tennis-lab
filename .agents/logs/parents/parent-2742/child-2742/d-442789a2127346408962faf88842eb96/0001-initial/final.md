保存版69本を再集計し、**4,279時刻で少なくとも1人のmeshが欠測し、46,228時刻中41,949時刻で4人全員が有効**と確認しました。原因別の排他的な時刻数もユーザー診断に一致しました。

| 最初の欠測原因 | 排他的な時刻数 | Player-frame数 |
|---|---:|---:|
| 採用IDの実測観測なし | 2,502 | 2,555 |
| Solver失敗 | 1,006 | 1,006 |
| 身体入力なし・代表視点に観測なし | 115 | 115 |
| 身体入力なし・代表視点に観測あり | 125 | 244 |
| 配置に使えるjoint不足 | 22 | 24 |
| Mesh再投影で棄却 | 509 | 590 |

異なる原因が同時に生じた時刻は94件でした。`clip_016` のID 3で、f0–1005の支持区間が関数評価上限に達して全区間を失う挙動をCPUでも再現しました。別のID 0のf646では、最大再投影残差が保存版39.99695px、CPU版40.00489pxとなり、40pxゲートを跨ぎました。元の生成commitと比較baseでsolver・mesh変換・rendererのコードは一致しており、この数値差の内訳は未分離です。`clip_000` は全validity maskと理由コードが一致し、位置の最大差は4.67 µmでした。

- **急変候補**。`clip_064` のID 4、f1018→1019では、観測の骨盤と胸郭の変化が1.47°と−0.01°の間に、GVHMR rootが87.89°、配置後も87.14°動きました。補正yawの変化は0.93°でした。この隣接pairではsourceの急変が配置後に残る仮説に整合します。直前には3D観測も乱れており、区間全体の帰属とR1/R2の効果は未確定です。[4視点動画](https://github.com/Motoki0705/tennis-lab/blob/3f81fda3a8c7055cfe440226a5e155e47cf00cda/outputs/body-placement-study/diagnostic-videos/diagnostic_root_jump.mp4)
- **旋回候補**。`clip_001` のID 0、f353–365では、測定胸郭が91.20°、配置meshの胸郭が同じ向きに80.19°回りました。最終rootの隣接ステップは最大5.69°で、映像でも切り返しが見えました。実映像の所見として記録しています。[旋回](https://github.com/Motoki0705/tennis-lab/blob/3f81fda3a8c7055cfe440226a5e155e47cf00cda/outputs/body-placement-study/diagnostic-videos/diagnostic_sustained_turn.mp4) · [スイング候補](https://github.com/Motoki0705/tennis-lab/blob/3f81fda3a8c7055cfe440226a5e155e47cf00cda/outputs/body-placement-study/diagnostic-videos/diagnostic_wrist_motion.mp4) · [欠測からの復帰](https://github.com/Motoki0705/tennis-lab/blob/3f81fda3a8c7055cfe440226a5e155e47cf00cda/outputs/body-placement-study/preview/missingness_boundary.mp4)

v5の21,412ファイルを照合し、69本すべてでv1の人物配列と内容ハッシュが一致しました。先に固定したvalidationは002・012・022・023、testは028・040・048・056です。016・064は診断専用で、元収録は1件です。[固定入力manifest](https://github.com/Motoki0705/tennis-lab/blob/3f81fda3a8c7055cfe440226a5e155e47cf00cda/outputs/body-placement-study/manifest.json) · [split](https://github.com/Motoki0705/tennis-lab/blob/3f81fda3a8c7055cfe440226a5e155e47cf00cda/outputs/body-placement-study/split.json)

356フレームのpilotは **16.63 CPU秒、wall 18.96秒、peak RSS 1.31 GiB** でした。S0単価の外挿は8本で約5.4 CPU分、69本で約31 CPU分です。長区間失敗のある `clip_016` の単価を使うと約54 CPU分です。次の比較では016とvalidationでS1–S3の同予算対照を測り、B/Rは位置項を固定します。水平回転成分が残る場合はF1、肩・腰の不整合が残る場合はF2/O1を検討します。Iは競合解が残る場合、Kは身体入力の欠落から回復できる見込みがある場合の候補です。

- 実装は `codex/parent-2742-issue-2742-primary` の `3f81fda3a8c7055cfe440226a5e155e47cf00cda`。pytest 16件、pre-commit、GitHubの17チェックが通過しました。[実装 draft PR #2823](https://github.com/Motoki0705/tennis-lab/pull/2823)
- 記録は `codex/parent-2742-issue-2742-diagnostics` の `1850c906cf775bcd12ebafdb61699c703b067cba`。記録のSHA照合とknowledge検証が通過しました。全69本のS0 replayは17本まで完了し、残りのreplayと全体の急変候補集計が残っています。[記録 draft PR #2829](https://github.com/Motoki0705/tennis-lab/pull/2829)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T035049Z_4c726aac248f_body-placement-s0-69"]}}