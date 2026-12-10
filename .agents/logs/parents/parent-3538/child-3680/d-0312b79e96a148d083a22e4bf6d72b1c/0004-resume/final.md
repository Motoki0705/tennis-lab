[PR #3683](https://github.com/Motoki0705/tennis-lab/pull/3683) に統合結果を push しました。HEAD は `1c025d256a132cd0662b4c3d6458264e8fbbac2a` です。ready で競合がなく、CI が起動したことを確認しました。

13ファイルの競合を解消し、試合一覧・画面遷移の高速化、日本語化とスマホUI、4選手の比較・切り替えとローカルDBの表示名管理を統合しました。型検査、lint、フロントエンド単体179件、API構成ビルド、Python対象23件、OpenAPIと生成型の整合、pre-commit が通過しました。

統合前のV6再計測では選手別セルが1,904件から1,912件に増え、全3,412セルがAPIと一致しました。旧Playwright試行で発生した401に対し、テストはリクエストごとに再署名するよう修正しました。統合後のPlaywright・prepushは今回の指示に沿って省略しました。[final.md](https://github.com/Motoki0705/tennis-lab/blob/1c025d256a132cd0662b4c3d6458264e8fbbac2a/outputs/final.md)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}