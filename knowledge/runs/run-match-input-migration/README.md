# 試合入力の移行とWeb基準

2026年12月7日に4カメラの1試合を `data/tennis_multiview/matches/match_001/` に収めた。時差4件、ラリー区間69件、確定カウント69件、試合設定を保存後に読み直し、元データと照合した。不一致は0件だった。 [対象Issue](https://github.com/Motoki0705/tennis-lab/issues/3782) · [照合結果](parity.json)

元動画4本、付属音声2本、クリップ映像276本はハードリンクにした。デバイスとinodeが一致する両パスへ同一のSHA-256を記録した。読み込んだ旧録画と旧切り出しの入力を対象に、元ファイル353件のパス・サイズ・更新時刻が一致した。 [移行前の媒体](media-before.txt) · [移行後の媒体](media-after.txt) · [移行前の一覧](old-before.json) · [移行後の一覧](old-after.json)

編集状態4ファイルの結合SHA-256は `202507f5b69b650c63ab240da76a51805bb06e161503bcccd26d41e9db2d3ab1` だった。保管ツールのscanは終了値0で `match_001` をローカルの管理対象として認識し、配置エラーは0件だった。 [scan結果](storage-scan.json)

## 移行前のWeb用DB

実装変更前の分岐元 `224c2fbd1ad622216d2773f963e8182a0fff0cfb` を固定して、PostgreSQL 17の専用コンテナと専用ボリュームに構築した。初回は依存パッケージのディレクトリ指定を誤り、Alembicを取り込めず終了値1だった。固定版の依存を確認してから、別の専用コンテナとボリュームで1回再試行した。 `build-v6.sh` とエクスポートの終了値はともに0だった。

統計の `reviewed_sequence` は69クリップ・3,412セルだった。フルの統計と主要14表のCSVを `.worktree-outputs/parent-3780-issue-3782-knowledge/web-baseline-retry/` に保存した。統計のSHA-256は `eafbe8f643ab06e6b10bbb830afbea5ef3ded29e5d88a2e8970fb4609a1b1858`。照合に必要な各表の行数、固定した観測ファイルおよびエクスポートのSHA-256を記録した。 [表の行数](web-table-counts.txt) · [基準ファイルのハッシュ](web-baseline-sha256.txt)

## 再現と照合

データ変換は実装PRのコードがあるcheckoutルートから実行する。作業対象に既存の `match_001` があると停止するため、再現時は元の入力を用意した別のDATA rootを指定する。ステージングは新しい試合ディレクトリと同じファイルシステムに置く。 [変換スクリプト](migrate.py)

```bash
export PYTHONPATH="$PWD"
.venv/bin/python knowledge/runs/run-match-input-migration/migrate.py \
  --data-root data --receipt outputs/match-input-migration --staging-root .cache/match-input-migration
```

Web用DBは分岐元SHAのcheckoutルートを使う。スクリプトは当時の `src/tennis_web/deployment/build-v6.sh` を呼ぶ。Docker、PostgreSQL 17、同期済みの依存、DATA root、固定した選手観測ファイルのパスを用意する。観測ファイルのハッシュは起動前に照合する。 [基準DB構築スクリプト](web-baseline.sh)

```bash
export DATA_ROOT="$PWD/data"
export C16_PLAYER="$PWD/outputs/web-baseline/match-default.json"
export OUT="$PWD/outputs/web-baseline-retry"
export TENNIS_WEB_DB_OWNER=retry
export TENNIS_WEB_DB_CONTAINER=tennis-web-3782-baseline-retry
export TENNIS_WEB_DB_VOLUME=tennis-web-3782-baseline-retry-pgdata
export TENNIS_WEB_DB_PORT=55682
bash knowledge/runs/run-match-input-migration/web-baseline.sh
```

基準DBを再現するときは、記録PRのスクリプトを分岐元checkoutに置くかパスで参照し、空いている専用名と新しい出力先を指定する。すでに保存済みの基準は記録PRのcheckoutで照合できる。

```bash
bash knowledge/runs/run-match-input-migration/verify-receipts.sh outputs/web-baseline-retry
```
