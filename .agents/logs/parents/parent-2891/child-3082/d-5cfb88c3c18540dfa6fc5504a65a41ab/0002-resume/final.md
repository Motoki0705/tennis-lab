正式レビュー round 1 の修正を同じ ready PR に push しました。[PR #3094](https://github.com/Motoki0705/tennis-lab/pull/3094)

- Branch `codex/parent-2891-issue-3082-primary`
- HEAD `032436dc70ee7abf12a26b4c3e77916be740a631`

既存 DB の移行を世代の有効化に限定し、検査後に作られた旧版 DB も移行するようにしました。初回有効化・`update`・`pin`・`enable` では、移行確定後に切替が中断しても `tl-runtime update --recheck` で同じ世代へ切り替えられます。verifier の許可は起動引数で渡し、不正な成功応答を拒否します。ガード導入前の世代に残る書き込みの隙間は README に明記しました。

runtime 22件、board・Web 16件、CLI 境界・main guard 105件、Rust 28件、push 前規約211件と pre-commit が通過しました。PR CI は実行中です。

退避済み v6 実 DB のコピーでの再現と実運用の確認は親が行います。修正 HEAD を使う手順は PR に記載しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}