#3303 のプロセス分割を実装し、`codex/parent-3226-issue-3303-primary` にコミットしました。HEAD は `ea1b7b44560877b956926765ae3802b2fd38c0be` です。連続するフレーム区間を子プロセスで計算し、元の位置へ書き戻します。12論理コア・CPUワーカー4・作業枠3 GiBでは2分割です。

合成入力では、分割1と2の全5配列・成果物ID・実行キーが一致しました。子の計測の取り込みと、中断・異常終了時の回収を確認しました。コミット時の ruff と mypy も通過しました。

固定7本のCPU再生、#3385 マージ時点のstoreの再利用、wall・CPU時間・ピークRSSの比較をローカルジョブに投入しました。現在は共有CPU枠の空き待ちです。実データの同値性と短縮幅は未確認で、PRは検証結果を確認してから作成します。 [#3303 の実行記録](https://github.com/Motoki0705/tennis-lab/issues/3303#issuecomment-7377183818)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T114703Z_d7f8d7796c7a_i3303-fixed-seven"]}}