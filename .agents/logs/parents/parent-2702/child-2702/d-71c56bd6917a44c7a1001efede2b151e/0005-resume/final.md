DINOv3担当の3ファイルを内容そのままで統合し、run READMEに公式7BのVRAM下限17.30 GiBと、RTX 5060 Tiで未計測であることを記録しました。別機材での実行は判断待ちです。

Co-DINOには固定96画像・B=1のCUDA PT32/PT16照合を追加しました。全人物行とスコア0.50以上の行を共通比較器で照合します。TRT buildはNVMLとホストRAMを計測し、資源上限に達した場合はplanの公開を止めます。

統合HEADは `829cda0d08fde4b5347a26e28a565d8f7c31266a` です。関連テスト118件が成功し、pre-commitのruffとmypyも通過しました。push前の規約テストが終わり次第、[PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197) を更新し、共有queueの空きを確認して第1段の10ジョブを投入します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T181520Z_b91d145d96a4_codino-stage1-prepush"]}}