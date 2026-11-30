#2859の全69本のS軸、固定validation 4本のB/R軸、4視点動画7本を検証し、計測結果をコミットしました。[結果と再現手順](https://github.com/Motoki0705/tennis-lab/blob/41811708df298dbc39e1d624f233bf66de05e6ff/knowledge/runs/run-meiji-body-placement-sbr-comparison/README.md)

| S条件 | 全員mesh有効時刻 / 46,228 | root回復・新規欠測 | mesh回復・新規欠測 | 残差評価数（百万要素） |
|---|---:|---:|---:|---:|
| S0 | 41,948 | 0・0 | 0・0 | 157.73 |
| S1 | 42,892 | 1,006・0 | 986・0 | 157.89 |
| S2 | 42,319 | 1,006・514 | 1,017・604 | 276.83 |
| S3 | 42,892 | 1,006・0 | 986・0 | 160.23 |
| S2と同予算の一括solve | 38,622 | 0・3,663 | 0・3,625 | 151.24 |
| S3と同予算の一括solve | 42,892 | 1,006・0 | 986・0 | 157.89 |

回復・新規欠測はS0比のplayer-frame数です。clip_016はS1の一括solveが203回で収束し、残差評価は全69本でS0比0.10%増でした。S2もclip_016を回復しましたが、clip_030で514フレームの非収束が発生しました。新規12 m/s棄却は全条件で0でした。[clip_016の4視点動画](https://github.com/Motoki0705/tennis-lab/blob/41811708df298dbc39e1d624f233bf66de05e6ff/outputs/body-placement-sbr-comparison/preview/missingness_clip_016.mp4)

| validation条件 | 共通有効pairの支持なし急変（B0 → 条件） | 全員mesh有効時刻 / 5,313 |
|---|---:|---:|
| B0 | 8 → 8 | 4,933 |
| B1 | 8 → 5 | 3,962 |
| B2 | 8 → 8 | 4,925 |
| R1 | 7 → 0 | 4,898 |
| R2 | 3 → 0 | 3,288 |

R1/R2は共通有効行の急変を減らし、両方とも非収束による欠測で事前のcoverage許容幅を超えました。validationの再投影はjoint単位の除外で、人物・時刻単位でfitから完全に除外された視点の評価点は0でした。診断スイングは先行診断の中央frameに合わせた補足値も記録しました。[clip_008の4視点動画](https://github.com/Motoki0705/tennis-lab/blob/41811708df298dbc39e1d624f233bf66de05e6ff/outputs/body-placement-sbr-comparison/preview/jump_clip_008.mp4)

既存テスト40件、138組の予算上限照合、動画のハッシュ照合、ruff・mypy・knowledge検証が通過しました。比較結果は採点maskの独立性を保つためローカルコミットに保存しています。ブランチは `codex/parent-2742-issue-2859-primary`、HEADは `41811708df298dbc39e1d624f233bf66de05e6ff`、設計コミットは `b80744f7b6d8a91d7e2c2415da0354b4fc26c27b` です。[子Issueの実行記録](https://github.com/Motoki0705/tennis-lab/issues/2859#issuecomment-7254076985)

**#2871の採点maskの固定を待ちます。** 再開後にvalidationで採否を確定し、固定testを一度評価して記録PRにまとめます。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}