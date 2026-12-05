E003 を `716d5a2349d22f1b452936b104f18cbbdee5b36f` にコミットしました。無介入と劣化入力は同じ区間判定を通り、E4 で従来の照合に落ちた候補も理由付きで渡します。主評価の δ は train の較正から 3 フレームに固定しました。単体テスト201件と pre-commit が通過しました。

再測定したベースラインは、両モードの全14条件で既存の train 集計と一致しました。終了時の HEAD 照合でラッパーは終了値1を返しましたが、移動したのは文書だけで、保存済み出力から入力ハッシュと全 train 集計の一致を確認しました。 [ベースライン照合結果](https://github.com/Motoki0705/tennis-lab/blob/716d5a2349d22f1b452936b104f18cbbdee5b36f/outputs/e003/baseline-parity.json)

短い確認では、`match_complete` の E4 ±1・seed 42 で勝者確定が 0 点から 28 点に戻り、誤確定は0件でした。無介入の M1〜M3 は減少しました。確定版の全条件比較、±3・±4のストレステスト、δ の感度、点別の誤確定比較を投入済みです。規約テストも独立ジョブで実行中です。push は結果確認後に行います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T003220Z_3e8e5a09a25d_e003-primary","20261205T003221Z_e600dcd90f06_e003-e4","20261205T003221Z_ca35148b3edb_e003-sensitivity","20261205T003237Z_42482a6fa1da_e003-prepush"]}}