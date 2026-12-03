全69クリップの HMR2・GVHMR 先行計算が完了しました。2段の実測は合計27.93分、照合を含むジョブ全体は32.96分でした。最大 VRAM は2.02 GiB、RSS は2.67 GiBです。9,365ファイルの SHA-256 と、全69本の T2 追跡参照が独立目視 GT と一致することを確認しました。[来歴目録](https://github.com/Motoki0705/tennis-lab/blob/a1ecf0dbd6341fe6089e37a430d9156c36f0cbda/outputs/meiji-v6-full/full-provenance.json) · [#3113 の実行記録](https://github.com/Motoki0705/tennis-lab/issues/3113#issuecomment-7319895433)

#3139 の API を接続し、GT の標準リンクを manifest と各 scene に結び付け、Auto の入力追跡を公開 manifest と照合するようにしました。ローカル HEAD `a1ecf0dbd6341fe6089e37a430d9156c36f0cbda` で関連61件と pre-commit が通過しました。[draft PR #3156](https://github.com/Motoki0705/tennis-lab/pull/3156)

作業 store 内で全69本の CPU 配置、GT 付き組立・再検証、analytics での読み戻しを起動しました。同じ HEAD の push 前規約テストも実行中です。両方の結果を確認してから push と ready 化に進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T175200Z_50058ed422b4_i3113-v6-full-verification","20261201T175203Z_a3c31660c7cd_i3113-prepush-integrated"]}}