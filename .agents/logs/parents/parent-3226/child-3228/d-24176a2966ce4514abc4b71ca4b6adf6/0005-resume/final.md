CPUのみで7クリップの再実行と全69クリップの選手ID連結を完了しました。三角測量は合計845.09秒、最長クリップで328.79秒かかり、保存済みの5配列と全7本でバイト一致しました。人物対応付けはCLIPのforwardを除いて合計149.72秒で、選手IDは全7本で一致しました。S1身体配置には保存済み出力との配列差がありました。CUDA初期化はなく、共有GPU queueへの投入は0件です。

モデル前後のCPU処理・保存・nativeプロファイルのjobは実行中です。1・2・4・8並列を比較するjobはCPU・メモリ枠を待っています。4モデルの入出力形状と実データ1本の公開処理を短時間検証し、Ruffと既存テスト2件が通りました。

ブランチ `codex/parent-3226-issue-3228-primary` のHEADは `2fa842843a39a89f85aaf0b42c876540e9d23c2a` です。両jobの結果を受けて、DAGの模擬と短縮倍率の見積もりをまとめ、記録PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T042150Z_bfcca1541aab_i3228-host-profile","20261202T042156Z_0567d17ccaec_i3228-cpu-scale"]}}