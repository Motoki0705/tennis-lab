変更前は、0.5秒間隔の記録で `clip_022` の三角測量が平均 **9.150秒 → 14.106秒（+54.16%）** になりました。計算中の採取時間の97.4%はプロセスツリー走査でした。全8試行で5配列が #3303 の記録とバイト一致し、固定mainで `clip_027` のキャッシュ照合用storeも生成しました。 [#3450の計測結果](https://github.com/Motoki0705/tennis-lab/issues/3450#issuecomment-7387075081)

別プロセスで採取する実装と、開始失敗・正常終了・例外・強制終了時の回収試験を追加しました。関連45テスト、Ruff、mypy、固定main基点のknowledge検証が通過し、C1のレポートにも実測値を追記しました。差分は `codex/parent-3226-issue-3450-primary` に未コミットで残しています。

**親の判断が必要です。** 本番への接続に必要な `inference_recording.py` と `source_identity.py` は、どちらも作業中の #3438 が変更するファイルです。採取の開始・終了と互換表の適用に限定した変更の可否、および取り込み順を決めてください。変更後の2%判定、storeの `cached` 照合、PR作成は未実施です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}