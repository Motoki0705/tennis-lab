**Phase 1の全69本診断を完了しました。** CPU replayは184,912 player-frameすべてでroot・headingの有効maskと理由コードが保存版に一致しました。共通有効行のroot位置差はp95 **2.07 µm**、最大 **0.412 mm** でした。mesh判定の差は、再投影残差が40pxの閾値を跨いだ2行です。4人mesh有効は保存版41,949時刻、CPU版41,948時刻でした。`clip_016` の1,006フレーム連続のsolver失敗も再現しました。

最終rootの隣接回転が45°以上の95行は、GVHMR root段階81行、配置段階12行、三角測量の左右・ID対応の兆候2行でした。`clip_008` ID 4のf523→524では、観測の胸郭が1.17°動く間に、GVHMR rootが80.37°、配置後が93.16°動きました。一方、`clip_065` の旋回候補では測定胸郭が12ステップで98.12°回り、最終rootの単一ステップは最大7.69°でした。段階診断はsourceの急変が配置後に残る仮説を支持します。実映像上の誤反転率と、時間項を変えた場合の効果は未測定です。[急変動画](https://github.com/Motoki0705/tennis-lab/blob/3f81fda3a8c7055cfe440226a5e155e47cf00cda/outputs/body-placement-study/representatives/abrupt_candidate.mp4) · [旋回動画](https://github.com/Motoki0705/tennis-lab/blob/3f81fda3a8c7055cfe440226a5e155e47cf00cda/outputs/body-placement-study/representatives/sustained_turn_candidate.mp4)

保存・照合まで **36.20 CPU分、wall 52.01分、peak RSS 2.20 GiB** でした。固定validation・test計8本のS0実測は6.89 CPU分です。[固定入力manifest](https://github.com/Motoki0705/tennis-lab/blob/3f81fda3a8c7055cfe440226a5e155e47cf00cda/outputs/body-placement-study/manifest.json) · [split](https://github.com/Motoki0705/tennis-lab/blob/3f81fda3a8c7055cfe440226a5e155e47cf00cda/outputs/body-placement-study/split.json) · [候補CSV](https://github.com/Motoki0705/tennis-lab/blob/3f81fda3a8c7055cfe440226a5e155e47cf00cda/outputs/body-placement-study/review/orientation_candidates.csv) · [代表動画5本](https://github.com/Motoki0705/tennis-lab/blob/3f81fda3a8c7055cfe440226a5e155e47cf00cda/outputs/body-placement-study/representatives)

- 実装 `codex/parent-2742-issue-2742-primary`、HEAD `3f81fda3a8c7055cfe440226a5e155e47cf00cda`。pytest 16件、pre-commit、Python CIが通過しました。[PR #2823](https://github.com/Motoki0705/tennis-lab/pull/2823)
- 記録 `codex/parent-2742-issue-2742-diagnostics`、HEAD `3e1ada5cc3c19b3e287c71deb1e529bc6afb7cd0`。記録20ファイルのSHA-256とknowledge検証が通過し、CIは起動済みです。[PR #2829](https://github.com/Motoki0705/tennis-lab/pull/2829)

両PRをレビュー可能にしました。S/B/Rの方式比較と採否判断は後続です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}