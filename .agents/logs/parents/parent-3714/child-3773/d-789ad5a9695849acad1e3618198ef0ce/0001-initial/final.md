実装は [PR #3828](https://github.com/Motoki0705/tennis-lab/pull/3828)、原因別の実測と再現手順は [記録PR #3829](https://github.com/Motoki0705/tennis-lab/pull/3829) にまとめました。両方ともレビュー可能な状態です。

台帳の `hold_origin` から、判定した規則・基準値・観測値・上流の原因をたどれます。得点系列では残った遷移と費用、同点、前後からの保留の波及も確認できます。場面データ v1 には系列の前後のポイントへの参照を追加しました。

| 明治 V6 の構成 | 由来あり／保留 | 確定 | バイト一致した厳格統計セル | 一致した方針群 |
| --- | ---: | ---: | ---: | ---: |
| reviewed_sequence | 1,246／1,246 | 7,260 | 3,412 | 79 |
| Auto | 3,104／3,104 | 3,757 | 3,304 | 66 |

確定件数と QA の採否も一致し、監査と場面データは各2回の出力がバイト一致しました。原因別の正解率は train・val で算出し、test は件数のみ集計しました。指摘された clip_029 は、旧行で `serve_restart_tracking_gap` と同費用の2遷移を再現し、現行規則で再取り込みした行では勝者ペアの確定を確認しました。

回帰955件、push前検査296件、Ruff、mypy、knowledge の2検査に合格しました。main の Alembic 更新に合わせ、位置保存の回帰テストは現行 head を照合するよう修正しました。

再取り込みには [prepare_meiji_v6_analytics.sh](https://github.com/Motoki0705/tennis-lab/blob/fd9c8b483f2e963376cc9ccee5808c4e9b25e7d9/scripts/prepare_meiji_v6_analytics.sh) を使えます。最終比較の DB は `tennis-lab-3714-3773-v6-native`（32831）、固定 GT v2 の先行比較は `tennis-lab-3714-3773-v6`（32828）です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3828,"head":"fd9c8b483f2e963376cc9ccee5808c4e9b25e7d9","verification":[{"status":"passed","summary":"明治V6の保留4,350件すべてに由来あり。厳格統計6,716セル、確定件数、方針145群、QA採否が一致。監査・場面の再出力はバイト一致。"},{"status":"passed","summary":"回帰955件、push前検査296件、Ruff、mypyに合格。"},{"status":"passed","summary":"記録PR #3829。kg_validate.py と kg_repro_paths.py に合格。"}]}