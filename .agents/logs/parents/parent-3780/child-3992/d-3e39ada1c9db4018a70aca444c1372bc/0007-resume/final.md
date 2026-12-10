最終候補の学習準備は、#3927 の保存済み69アーカイブ・420配列と一致しました。適用dry-runでは置換210件、追加2,484件、取り除き2,484件を照合し、実行時ロックは0件でした。

候補DBの初回はPostgreSQLの起動待ちで終了値124になりました。専用コンテナとボリュームの片付けを確認し、起動待ちを45秒から180秒に延ばして1回再実行しています。このジョブで対照とのDB・Web比較まで行い、再開後に #4004 を更新します。 [#3992の作業経過](https://github.com/Motoki0705/tennis-lab/issues/3992#issuecomment-7515361094)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T112241Z_647a1105dc7d_i3992-active-web-retry"]},"pr":4004,"head":"de56e18eecb0ff515befaa42d908bc11ec2dfa80","verification":[{"status":"passed","summary":"最終候補から学習準備を再実行し69アーカイブと420配列が保存済み対照と一致"},{"status":"passed","summary":"適用dry-runで置換210件、追加2,484件、取り除き2,484件を照合し、実行時ロック0件を確認"},{"status":"failed","summary":"候補DBの初回はPostgreSQLの起動待ちで終了値124。起動待ちを180秒に延長して1回再実行中"}]}