C5 の `f4fe92dca0b6f77cccde0358a8b45d2a9e34177a` を取り込み、統合 HEAD `72e0e6a51371c74237679cd3a86aa76cb7551641` をコミットしました。[実装 PR #2951](https://github.com/Motoki0705/tennis-lab/pull/2951) は統合検証後に push して ready にします。

12ファイルの衝突解消を [PR本文案](https://github.com/Motoki0705/tennis-lab/blob/72e0e6a51371c74237679cd3a86aa76cb7551641/.native/pr-2933.md) にファイルごとに記録しました。checkout の寿命ロックに関わる service と試験は C5 の削除を採用しました。`Store` と `ExpiryStore` は C5 のロック構成に Rust の FD 管理と journal 回復を接続し、controller・worker の試験では起動元の固定 source に `tl-registry` を配置しました。

入口・registry 契約などの140件と、衝突箇所の代表8件が通過しました。Rust の fmt・Clippy・テスト26件、コミット時の ruff・mypy も通過しました。

一時 runtime での世代生成・書込み・バイナリ欠落試験、C5 を baseline とする c5 の対比較、agents_ops E2E 全体（`-n 6`）を同じローカルジョブで起動しました。結果を受けて計測値と試験結果をPRに反映します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T065945Z_b3795f320c55_registry-c5-integration"]}}