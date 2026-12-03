前回失敗した9件を含む再試験は、**10件すべて成功**しました（114.16秒）。CPUワーカーの新規8ケースも初回で全件成功しています。pre-commitのruffとmypyを通し、`codex/parent-3226-issue-3300-primary` にコミットしました。HEADは `555cf111f2789072c6eee6f11595defa3967cb55` です。 [#3300の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3300#issuecomment-7365651866)

C1の宣言確認は、検証スクリプトで欠落していた `NodeDecision` を、本番の投入経路から取得する形に修正しました。合成ノードで確認し、固定7本の再試験とpush前の規約試験を登録しました。

pushとPRは未実施です。実データでの1・4ワーカーの成果物比較、wall、ピークRSSの計測は #3321 のマージ確認後に行います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T023549Z_352a740c2247_i3300-production-declarations-v3","20261203T023549Z_88a527e4bf01_i3300-prepush-cpu-workers"]}}