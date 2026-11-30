#2917 を取り込み、S4 を v5 リリース自身の manifest・シーン・イベントコンポーネントで実行できるようにしました。再構築 fixture で公開コマンドの取込みから根拠照会まで通し、旧V4の来歴を混ぜた幾何行は保存時と集計時に拒否されることを確認しました。

- [実装 PR #2919](https://github.com/Motoki0705/tennis-lab/pull/2919) — HEAD `4a2b61c360be6891a2a9fe71d2e482df3bdd84a0`
- [監査記録 PR #2921](https://github.com/Motoki0705/tennis-lab/pull/2921) — HEAD `bd8f680950118d7ec61eaed822544bf98a31bcb3`、ノード120

multiview-v5 の全69クリップで31指標・1,358セルを生成しました。確認済み得点は69/69点、打球帰属は個人321/330、ペア・A/B各302/330。打点高ビンは163/330、初回着地は226/330でした。再生成2回（6.785秒[local path]）は計数・根拠ID・保留と除外理由・スナップショットIDまでバイト一致し、チーム・ペア・個人の3セルから元映像フレームを延べ340件照合しました。

S3 取り込み後、サーブ番号の確定は94試行中13件から7件、リプレー順の確定は3件から2件になりました。Bの第1サーブ成功率は先行統合の0/6から **0/3（`partial`）** となり、Aは分母0で `unavailable` です。

analytics 単体251件（6.73秒）、PostgreSQL結合28件（26.46秒）、Ruff・mypy・pre-commit・`db check` が通過しました。Alembic head は `0003` の1本です。記録側の `kg_validate` と `kg_repro_paths` も通過しました。両PRは base `main` の ready で、CIは進行中です。multiview-v6 の実データ監査は #2882 後に残ります。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}