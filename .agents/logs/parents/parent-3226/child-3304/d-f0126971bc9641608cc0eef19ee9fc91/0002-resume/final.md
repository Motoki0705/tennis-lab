#3304 のGPUジョブは、稼働中の共有queue workerが `--estimate-seconds 12600` に対応しておらず、登録を拒否されました。ジョブIDは発行されていません。委任ルールで子からのworker起動は禁止されているため、**親側で対応版のworkerへ切り替えた後、継続指示をお願いします。** [登録エラーと起動設定](https://github.com/Motoki0705/tennis-lab/issues/3304#issuecomment-7390830915)

固定7本の実行準備は完了しました。`clip_027` のCPU試験では、両版で固定ボールの5配列をバイト一致のまま引き継ぎ、候補生成・T2追跡・身体ビュー準備まで確認しました。GPUジョブは各段で前後を続けて測り、3時間30分を超えた場合は、両版の結果が揃った段の境界で止まる構成です。E2E実測・同値性判定・記録PRはGPU実行後に進めます。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}