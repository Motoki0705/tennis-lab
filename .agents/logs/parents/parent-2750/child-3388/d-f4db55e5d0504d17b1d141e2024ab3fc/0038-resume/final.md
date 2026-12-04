正式レビューの修正を ready の [PR #3473](https://github.com/Motoki0705/tennis-lab/pull/3473) にpushしました。HEADは `7492b5accb2fa94fbfcc3bc7d318abe122623ddb` です。

- **1. 再開時の重み照合**。モデルファイルのSHA-256を記録し、同じパスの重みを差し替えると、保存済み出力に触れる前に再開を拒否することを結合テストで確認しました。
- **2. 思考モードのseed**。Transformersでの思考モードを、releaseを読む前にCLIが拒否することを確認しました。
- **3. 回答境界**。終了トークンIDで切り出した回答を保存し、再採点でも使います。思考中に通常の文字列として `<[local path]>` が現れるケースを検証しました。LSF 3485の4件と3501の64件は、回答と再採点結果が全件一致しました。3501の1件では再トークン化した境界位置に差がありましたが、切り出した回答は一致しました。
- **5. M1の先読み**。生成と次のバッチの準備が重なり、候補と出力の順序が保たれることをCPUテストで確認しました。実機速度は次回のM1評価で計測します。

指摘4は #3445 の担当とし、評価CLIが両バックエンドでPEFT adapterを明示的に拒否することを確認しました。範囲の判断は [#3473本文の「正式レビュー round 1 の対応」](https://github.com/Motoki0705/tennis-lab/pull/3473) に記録しました。

pre-commit、関連pytest 44件（8件増、4.70秒）、push前規約テスト292件（214.15秒）が通過しました。修正コミットを [#3477](https://github.com/Motoki0705/tennis-lab/pull/3477#issuecomment-7404622860) と [#3479](https://github.com/Motoki0705/tennis-lab/pull/3479#issuecomment-7404623385) に通知済みです。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47288704903) は実行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}