#3590 の指標生成、ショット絞り込み API、版付き軌道を実装し、`7834ad1e9d13b726236fa666262d1e5b993e750e` にコミットしました。OpenAPI と TypeScript の型も更新しました。 [契約の共有](https://github.com/Motoki0705/tennis-lab/issues/3590#issuecomment-7438398951)

Python 156件、フロントエンド13件、型検査、pre-commit が通過しました。V6 の初回構築は Docker のサブネット枯渇で停止し、#3590 のテスト用ネットワークを解放して再投入しました。V6 全セル照合と prepush は実行中です。push と ready PR の作成は結果確認後に行います。

依存の #3597 は main にマージ済みです。実装開始時の基準との差分は、V6 照合スクリプトのテストファイル移動です。 [依存 PR](https://github.com/Motoki0705/tennis-lab/pull/3597)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T130518Z_71d128f1e3df_v6-shot-analysis","20261205T130419Z_5804b1035de9_prepush"]}}