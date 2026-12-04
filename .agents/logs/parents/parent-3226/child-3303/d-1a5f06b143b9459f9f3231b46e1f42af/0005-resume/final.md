1分割・1スレッドの対照を、#3438 の検証済みHEAD `cc0211a415c2e4fc9036d73168e6d0b10214f89a` で投入しました。固定7本を単独と4 CPUワーカーで再生し、前回と同じ方法でwall・CPU秒・ピークRSSを測り、全5配列のバイト一致を確認します。 [PR #3438](https://github.com/Motoki0705/tennis-lab/pull/3438)

現在は共有CPU枠の空き待ちです。計測後にPR本文へ対照結果を追記し、既定値の判断を親へ返します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T142537Z_a6d0e9b50774_i3303-one-thread-control"]}}