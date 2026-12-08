32視点QA、生成shardの再開・公開、天候合成のCPU実装をpushし、#3188のブランチをbaseにしたdraft PRを作成しました。CIはキュー入りを確認済みです。 [Draft PR #3194](https://github.com/Motoki0705/tennis-lab/pull/3194)

- ブランチ `codex/parent-2710-issue-2710-weather`、HEAD `a2514999895ec97c627ab231885cdca23dc6e326`
- 追加CPUテスト19件、既存テスト3件、push前の規約テスト113件が成功しました。pre-commitは追加先を対象外とするため、ruffとmypyを個別に実行して通過しました。
- B00の32視点から**88交点を採用**しました。29視点で計測でき、視点ごとの採用数は0～7件、中央値は3件です。A0の自己比較では88組すべてが0 pxでした。採用点がない3視点は交点変位を判定できず、空・フェンス・ポストの候補マスクは目視確認が必要です。 [QAアンカー](https://github.com/Motoki0705/tennis-lab/blob/a2514999895ec97c627ab231885cdca23dc6e326/outputs/court_detection/campaign/weather-sun-ablation-v1/qa-reference/qa-anchors.json)

実際の4手法による描画、強度校正、ピークVRAMの計測は未実施です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}