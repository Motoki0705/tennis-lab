#3734の実装をpushし、レビュー可能なPRを作成しました。Herdrで担当世代まで照合できた親だけを毎回取得し、ローカル収集は同時に1件に制限しました。 [PR #3746](https://github.com/Motoki0705/tennis-lab/pull/3746)

- 実データでは、初回と続く取得を各5回測定し、すべてHTTP 200で最長 **2.18秒**でした。変更前は49.19〜57.49秒です。全親の`worker-status`は56.81秒から5.00秒に短縮しました。
- Playwrightでは、30秒後と60秒後の両方で親5件がエラー表示なしで描画されました。 [30秒後]([local path]) · [60秒後]([local path])
- 初回の広域回帰で失敗した1件は、テスト用のHerdrデータを補って修正しました。提出HEADで回帰383件、push前の規約テスト194件、pre-commitが通過しました。計測時と提出HEADの実行コードは同一です。

ブランチは `codex/parent-3723-issue-3734-primary`。後続は親の統合レビューとマージ判定です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3746,"head":"fad3c45dd6037b3192bbc7fac0e8a50ec4e1ca33","verification":[{"status":"passed","summary":"実データの初回5回と続く取得5回がすべてHTTP 200、最長2.1798秒。担当中27件のうちHerdrで照合できた5件を返却"},{"status":"passed","summary":"Playwrightで30秒後・60秒後に親5件を描画し、取得エラーなし"},{"status":"passed","summary":"提出HEADで回帰383件、push前の規約テスト194件、pre-commitに合格。秘匿判定の一致、収集の直列化、Herdr障害時の表示保持を検証"}]}