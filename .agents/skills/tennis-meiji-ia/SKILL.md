---
name: tennis-meiji-ia
description: Run tennis-lab GPU jobs on meiji-ia through LSF. Use for Meiji VPN access from WSL, setting up the pinned environment, submitting and monitoring jobs over SSH or Drive, and recovering runs after interruption.
---

# Tennis Lab on meiji-ia

GPU を使う処理はすべて LSF の gpu キューに投入し、ジョブ間の排他を保つ。
同一ジョブ内の複数プロセスで GPU を使う場合だけ [共有指定](references/jobs.md#投入) を付ける。投入の直前に
`nvidia-smi` で利用状況を確かめ、他の利用者が使っていれば空くまで待つ。

- [セットアップ・SSH・コードの同期](references/setup.md) で VPN、doctor、bootstrap、
  WSL またはサーバー上でのエージェント作業を確認する。
- [ジョブの投入・監視・回収](references/jobs.md) に従い、完全な commit SHA と
  Drive 上の入力を選んで投入する。出力と checkpoint は実行中から Drive へ送る。
- [復旧](references/recovery.md) では、状態と最後に照合できた checkpoint を確認し、
  環境と入力を再構築して再開を新しい attempt として記録する。

操作は SSH 上の Bash と LSF で行う。WSL から SSH が必要なときは親・ワーカーとも
[VPN 接続と終了手順](references/setup.md#vpn) に従う。Drive だけの監視では VPN を操作しない。
Drive の配置と回収は [tennis-drive](../tennis-drive/SKILL.md)、実験結果の登録は
[knowledge-control](../knowledge-control/references/record.md#meiji-ia-run-from-its-drive-record) を参照する。

公開記録にはホストを `meiji-ia`、個人のパスを `$USER` や `<user>` として記す。
認証情報はコマンド、ログ、Drive の運用記録に含めない。
