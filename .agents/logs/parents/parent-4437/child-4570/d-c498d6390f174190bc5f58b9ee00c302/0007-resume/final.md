[PR #4651](https://github.com/Motoki0705/tennis-lab/pull/4651) の実装と検証を進めました。**親の判断が1件必要です。**

[PR の CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49034807189) と [main の CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49034810758) は各209件失敗、共通208件でした。PR 固有の失敗は旧 pose HTTP テスト1件です。

統合順を維持するため、`players/` の実装は変更せず、該当 HTTP テストだけを新しいレビュー境界に合わせる許可をお願いします。[判断材料を担当Issueに記録しました](https://github.com/Motoki0705/tennis-lab/issues/4570#issuecomment-7661580417)。

規約373件、出力配置110件、変異検査、実データ3出自の照合は合格しています。旧参照3行は #4630、pose reader の一本化は #4643 との統合後に確認が必要です。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":4651,"head":"0537776b144f2773183e01834806043a420ab026","verification":[{"status":"passed","summary":"ruff・mypy、prepush373件、出力配置110件、Node17件、変異検査、実データ3出自のdigest・件数照合に合格"},{"status":"passed","summary":"前回の教師マスク関連失敗は解消し、対象26件がローカルとPR CIで合格"},{"status":"failed","summary":"ローカル1,283件合格・2件skip・1件失敗。全体CIはPR209件、main209件、共通208件。PR固有は旧pose HTTPテスト1件。players配下のこのテストのみ変更する許可が必要"},{"status":"failed","summary":"両CIでevent_vlm収集エラーのため完全なcoverageは未確認。収集・PostgreSQLのPR固有失敗は0件"}]}