[#3193](https://github.com/Motoki0705/tennis-lab/pull/3193) に `c33cf103c0e33933a5ff7f9363418122ec493278` をpushし、PR本文の実行証拠を更新しました。規約テスト113件と対象CPUテスト37件が合格し、GitHubの検証が起動しました。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47388217809) · [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/47388217670)

**S1の正式32視点QAは不合格です。** 全32視点を描画し、対応した48点の変位p95は1.129 pxでした。88点中40点が欠損し、上限4点を超えました。学習用JPEGは0件で、S1は未公開です。GPU累計は2.169時間でした。 [視点別の測定値と欠損一覧](https://github.com/Motoki0705/tennis-lab/blob/c33cf103c0e33933a5ff7f9363418122ec493278/knowledge/runs/run-court-weather-sun-gsir/appearance-qa-evidence.json)

S1を欠測として扱うか、保存済みのSH・PBR対照で欠損の原因を調べるか、親の判断をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}