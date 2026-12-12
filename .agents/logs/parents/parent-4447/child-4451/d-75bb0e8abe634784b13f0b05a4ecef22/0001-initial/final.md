5120 token の学習設定と再開手順を `a7e99d4d6b783a513d0b536fea64417608cc0606` にコミットしました。meiji-ia で混合 SFT epoch-03 と #4018 の train 5,047 件を照合し、48問ずつ2ラウンドの試行計画を確認しました。回帰テスト88件と pre-commit は合格です。 [#4451 の作業記録](https://github.com/Motoki0705/tennis-lab/issues/4451#issuecomment-7650183454)

長い系列に備えて参照計算を4系列、勾配計算を2系列に分割し、分割前後の対数確率と勾配をテストで照合しました。push 前の規約テストは共有 venv の SQLAlchemy 不足で止まったため、固定版を作業用ディレクトリに入れて独立ジョブで再実行中です。

合格後に push して排他 GPU 試行を投入します。試行が完走し、OOM・NaN・発散がなければ、同じ条件で1 epoch の本学習に進みます。GPU 計測、重みの Drive 保存、knowledge 登録は後続です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T104305Z_c1a24b16af1c_grpo-4451-prepush-a7e99d4d6"]},"pr":null,"head":"a7e99d4d6b783a513d0b536fea64417608cc0606","verification":[{"status":"passed","summary":"回帰テスト88件とpre-commitに合格"},{"status":"passed","summary":"meiji-iaで混合train 5047件、初期重み、DB QA再梱包、48問の試行計画を照合"},{"status":"not_run","summary":"LSF試行と1 epoch本学習はpush前検証の完了後に投入"}]}