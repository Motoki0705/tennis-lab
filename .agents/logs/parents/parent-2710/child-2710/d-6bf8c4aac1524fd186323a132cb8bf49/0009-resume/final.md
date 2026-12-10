共通天候箱のTSDFが完了しました。429撮影視点を9,218 blockに融合し、669,820頂点・1,133,806面のメッシュを出力しました。キュー占有87.861秒、プロセスRSS最大5.26 GiB、cgroup使用量最大6.02 GiBで、メモリ上限到達とOOMは0件でした。

W1への受け渡し用メッシュはNHT world座標の `fuse_post.ply` です。SHA-256は `3f85120cf6d6486d1670ad9f2b55483f543869f599d6737680ebf1c342240b64` です。 [fuse_post.ply](https://github.com/Motoki0705/tennis-lab/blob/361828869b3514daf13ac9fc8072894530f44611/outputs/court_detection/campaign/weather-sun-ablation-v1/w2-smoke-results/b00-tsdf-common/fuse_post.ply)

小型SDSは雨・霧ともVAE修正後に有限のlossとRGB勾配を確認しました。逐次CFGとバッチCFGの勾配差が雨11.93%、霧9.47%で、比較診断が重み更新前に停止しました。標準のバッチCFGで各3更新を再投入しました。T5キャッシュは固定revisionのBF16再計算と両方とも完全一致しました。

本番と同じ放出数でtick 250〜258を含む雨・霧MPMと、32校正視点のNHT深度および本番形状SDS用の4撮影視点を準備するジョブも投入しました。完了分の累計GPU占有は849.446秒（0.23596時間）です。メッシュQA、本番形状SDS、残り費用の推定は未確定です。

CPUテスト20件とナレッジ検証が通過しました。ローカルHEAD `361828869b3514daf13ac9fc8072894530f44611` はpre-push再実行中です。公開HEADは `78bbb2b0ef751379bc9379797dc3008bde23a2a9` で、実測とメッシュの受け渡し先はPR本文に追記しました。 [Draft PR #3233](https://github.com/Motoki0705/tennis-lab/pull/3233)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203803754476168272_2026-12-02T07-24-05-523831727Z_342582_i2710-w2-sds-small-rain-batch-v3.job","0-8203803753175822823_2026-12-02T07-24-06-824177176Z_342961_i2710-w2-sds-small-fog-batch-v3.job","0-8203803752372935374_2026-12-02T07-24-07-627064625Z_343626_i2710-w2-b00-nht-probe.job","0-8203803751025514575_2026-12-02T07-24-08-974485424Z_344018_i2710-w2-b00-mpm-rain-259.job","0-8203803750299370224_2026-12-02T07-24-09-700629775Z_344717_i2710-w2-b00-mpm-fog-259.job"]}}