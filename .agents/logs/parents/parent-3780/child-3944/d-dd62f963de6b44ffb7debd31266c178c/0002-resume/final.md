実試合で、DB全40表の行数、29表の行ID、統計3,412セル、Web APIの162応答が一致しました。空DBからの移行も成功し、列名・制約・インデックスに改名対象の旧名は0件でした。[照合結果と残存行](https://github.com/Motoki0705/tennis-lab/issues/3944#issuecomment-7508140704)

pytestは1,143件合格し、残る1件は対照でも再現した日本語ラベル4件の不足です。フロントエンド183件とサイト資産3件は合格しました。移行履歴の整理と日本語ラベルの追加を親判断に返します。

保管設定の #3932 を取り込んだため、push前規約テストを新しいHEADで再実行中です。結果を確認してから、readyのPRに検証結果を掲載します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T070836Z_ee83ca41996d_i3944-prepush-3932"]},"pr":null,"head":"31e3c5b7b3b1f7d8867e9e4a1eed89590787072d","verification":[{"status":"passed","summary":"実試合の全40表の行数、29表の行ID、統計3,412セル、Web API 162応答が一致。空DBからの移行後のスキーマに対象名0件"},{"status":"passed","summary":"pytest 1,143件、フロントエンド183件、サイト資産3件、実装差分のpre-commitに合格"},{"status":"failed","summary":"対照と候補で軌道の欠測理由4件の日本語ラベルが不足し、Web文言テスト1件が失敗"},{"status":"not_run","summary":"#3932取り込み後のHEADを対象にpush前規約テストを独立ジョブで実行中"}]}