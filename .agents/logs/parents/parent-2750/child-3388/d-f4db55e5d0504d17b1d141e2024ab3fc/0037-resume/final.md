PR [#3473](https://github.com/Motoki0705/tennis-lab/pull/3473) のレビュー修正を `7492b5accb2fa94fbfcc3bc7d318abe122623ddb` にコミットしました。pre-commitと関連pytest 44件が通過しました。既存テストに8件を追加しています。

- 再開前にモデルファイルのSHA-256を照合し、同じパスの重みを差し替えると停止することを確認しました。
- Transformersの思考モードをCLIで拒否し、PEFT adapterを渡すと統合済み重みが必要だと案内します。
- 思考の回答は終了トークンIDから切り出します。LSF 3485の4件と3501の64件は、回答文と再採点結果がすべて一致したため、記録PRの修正は不要です。
- M1では生成中に次のバッチを準備し、候補と出力の順序を保つことをCPUテストで確認しました。実機での速度計測は次回のM1実行に残ります。

push前の規約テストを起動しました。通過後に同じPRへpushし、#3477と#3479へ修正コミットを通知します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T071704Z_44840f7c9c63_prepush"]}}