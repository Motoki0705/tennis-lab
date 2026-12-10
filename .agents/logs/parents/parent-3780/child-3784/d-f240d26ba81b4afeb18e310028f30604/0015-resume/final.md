前回の変換はAI注釈の文面を書き換え、人のレビューが固定したハッシュと不一致にしました。作り直しでは復旧済みの注釈・評価145ファイルを入力として再利用し、公開前後にSHA-256を照合します。

新規書き込みの見積もりは1,003ファイル、74,539,605バイト以下でした。物理D:の空きは34,830,254,080バイトで、`tl d-capacity` は終了値0でした。前回増えた5,368ファイルは、`legacy_scene` の参照先とその依存componentでした。内訳と容量を担当Issueに記録しました。[容量の事前確認](https://github.com/Motoki0705/tennis-lab/issues/3784#issuecomment-7504054290)

失敗していたWeb回帰3件は、fixtureを検証対象の1クリップに絞って修正し、3件とも合格しました。ローカルHEAD `37e4e181622669c6ca3cf8730cb44cada7244024` のpre-commitも通りました。#3714の再現手順は計測時のコミットを明示し、個別のパス検査4件が通りました。

再構成ストアの作り直しとWeb用DBの再構築、PostgreSQL回帰、開発依存を含めたpush前検査を独立jobに渡しました。結果受領後に、旧配置の対照との比較と、実装・記録を統合したcheckoutの検査を行います。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T025343Z_3bc3c0b83e1d_scene-store-restored-annotations","20261208T025342Z_ed595ddc20e4_scene-store-single-clip-db-regressions","20261208T025342Z_69e7c472d586_scene-store-overlay-prepush"]},"pr":3873,"head":"18c9edd3476779e6901220aa08c9aa49174213a3","verification":[{"status":"passed","summary":"容量検査終了値0。新規書き込み見積もり74,539,605バイト以下"},{"status":"passed","summary":"単一クリップのWeb回帰3件とローカルHEADのpre-commitに合格"},{"status":"passed","summary":"計測版を明示したrun-i3808の再現パス4件を照合"}]}