PR #3438 の HEAD `cc0211a415c2e4fc9036d73168e6d0b10214f89a` で、CPU再計測を投入しました。`clip_035` 単独と固定7本・4ワーカーのそれぞれで、1分割と2分割を順序を反転して2回ずつ測ります。予約はCPU 9枠、メモリ12,288 MiBです。

推論記録を有効にした実際のCPUワーカーでは、処理の前後ともPythonスレッドは `MainThread` のみで、nativeスレッドは5本でした。再計測では別プロセスが対象ツリーのPIDだけを読み、CPUとRSSを採取します。

#3300 の模擬は公開値の4,869.01秒を再現しました。ジョブ完了後に三角測量の計算時間だけを差し替え、指定のmakespanとRSSの基準を適用します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T163030Z_1a981c9f2951_i3303-external-rss"]}}