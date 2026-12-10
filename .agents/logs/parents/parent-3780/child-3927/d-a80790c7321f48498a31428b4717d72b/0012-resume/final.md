記録PR #3938を更新しました。最新のmainを取り込み、レビュー4件の修正と、実データ276カメラ区間で分割間の重複が0件だったことを記録しました。 [記録PR #3938](https://github.com/Motoki0705/tennis-lab/pull/3938)

統合済みmainの完全なチェックアウトから試合69本を再準備しました。分割47/11/11、独立採点6本、69アーカイブ、420配列、準備目録のSHA-256が記録値と一致しました。照合を含むジョブは243.617秒、準備結果の書き込みは約120 MBでした。 [再準備の照合結果](https://github.com/Motoki0705/tennis-lab/blob/f546d8683d99c20ba0e1880f8b332fe15e20d83d/knowledge/runs/run-i3927-match-learning-inputs/evidence/post-merge-preparation.json)

ラベル変換の再現スクリプトは、記録に保存した6本のIDを参照するよう修正し、変換前後のSHA-256の一致を確認しました。最終HEADでKnowledge 928ノードと再現参照765件の検査も通過しました。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3938,"head":"f546d8683d99c20ba0e1880f8b332fe15e20d83d","verification":[{"status":"passed","summary":"統合済みmain 157ac36ef9992c396504bc1ccd3a7628d4641467で69本を再準備し、分割47/11/11、独立採点6本、69アーカイブ、420配列と準備目録のSHA-256が記録値と一致"},{"status":"passed","summary":"最終HEADの完全なcheckoutでKnowledge 928ノードと再現参照765件を検査し、エラー・欠落0件"},{"status":"passed","summary":"独立採点6本の読み取り専用再現で43,574バイトと変換前後のSHA-256が記録値と一致"}]}