#3669 を含む `origin/main` を取り込み、`package.json` の競合を解消しました。サーブ分析テストとOpenAPI生成型の照合が両方走るようにし、サーブ取得を生成OpenAPIクライアントに接続しました。 [PR #3671](https://github.com/Motoki0705/tennis-lab/pull/3671)

単体テスト166件、起動時検査6件、lint・型検査、デモとAPIの両ビルドが通過しました。PC・スマートフォンのPlaywright 6件でサーブ表示とポイント遷移を確認し、ローカルV6でも画面のサーブ件数が認可付きAPIの応答と一致しました。

ローカルHEADは `c08531d98befa5d51fb9682b4b56bcc929a5f214` です。規約テストとV6のポイント・映像再生テストを独立ジョブに投入しました。両方の成功を確認してから同じブランチへpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261206T041121Z_7994ca7ddd48_3671-main-prepush","20261206T041121Z_b373a7263a9e_3671-main-v6-playback"]}}