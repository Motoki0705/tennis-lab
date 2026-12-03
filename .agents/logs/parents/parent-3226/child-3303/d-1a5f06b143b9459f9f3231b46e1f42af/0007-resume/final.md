PR #3438 の HEAD `cc0211a415c2e4fc9036d73168e6d0b10214f89a` で、CPU計測を投入しました。前回も同じ1スレッド上限で分割1が211.84秒、分割2が25.38秒だった `clip_022` の全1,044フレームを使います。

同じジョブで4条件を逆順で2回ずつ実行し、各回のwall・CPU時間・ピークRSS、実行前後のホスト負荷、py-spyのプロファイル、5配列のSHA-256を記録します。短い同一区間では、RSSを採取するスレッドの有無も比較します。予約はCPU 4枠、メモリ6,144 MiBです。

完了後、結果と既定値の判断材料を子issue #3303 に記録します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T151824Z_ecbcda66a658_i3303-superlinear"]}}