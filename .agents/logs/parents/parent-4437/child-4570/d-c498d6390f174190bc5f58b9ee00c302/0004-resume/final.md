[PR #4651](https://github.com/Motoki0705/tennis-lab/pull/4651) を ready で作成しました。HEAD は `54d103d6e5034c2706ca177a6b68bee20b4a1e39` です。

- 規約テスト373件、出力配置110件、Nodeテスト17件が合格しました。
- 実データ3出自の digest、clip・frame・点種別件数が一致しました。
- 回帰テストは1,257件合格、2件skip、旧 pose HTTP テスト1件が失敗しました。#4643 との接続確認が残ります。

[PR の CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49029285304) と [main の CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49029288618) の失敗比較、変異検査を独立 job に渡しました。再開後に結果と #4630・#4643 の統合状況を確認します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T213848Z_019c8c4731ca_i4570-mutations-54d103d6e","20261212T213848Z_b46fc7bcf72f_i4570-ci-4651-54d103d6e"]},"pr":4651,"head":"54d103d6e5034c2706ca177a6b68bee20b4a1e39","verification":[{"status":"passed","summary":"pre-commitのruff・mypy、prepush14群373件（427.28秒）、出力配置110件、Node17件に合格"},{"status":"passed","summary":"指定3 digestとWeb・TrackNet・Meijiの全clip・frame・点種別件数が一致"},{"status":"passed","summary":"変更対象のpytest収集は基点882件から860件。移動・改名込みで追加95件、削除117件"},{"status":"failed","summary":"回帰1,257件合格・2件skip・1件失敗。#4643担当の旧pose HTTPテストが旧dataset IDで422"},{"status":"not_run","summary":"PRとmainの手動CI比較および変異検査は独立jobの結果待ち。#4630・#4643との接続確認が残る"}]}