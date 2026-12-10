#3718 の実装と明治 V6 の監査を完了しました。実装 PR と記録専用 PR はどちらも ready です。

| PR | branch | 完全な HEAD |
| --- | --- | --- |
| [実装 #3726](https://github.com/Motoki0705/tennis-lab/pull/3726) | `codex/parent-3714-issue-3718-primary` | `1983c327e02e5a8c087bbd9b7c48a133d26cafff` |
| [knowledge #3727](https://github.com/Motoki0705/tennis-lab/pull/3727) | `codex/parent-3714-issue-3718-knowledge` | `4f43b32d4ef5fc4343785d7ea76081de2f31ff5e` |

当初の境界は `a157dc981aa8e88fac8d1282774fdbd4c8f48e89` です。先行 PR #3719 がレビュー修正 `2f190685717e2e783e3cb8eb45470597f1321a6d` を含めてマージされたため、実装を `main` の `4dd1ef731bb70652e0480d62f38180a3304dcf41` に載せ替えました。

| 構成 | train 保留予測の正解／比較 | val 保留予測の正解／比較 | 確定の誤り train / val | 場面 JSON |
| --- | ---: | ---: | ---: | ---: |
| `reviewed_sequence` | 42/72 | 24/33 | 2 / 0 | 1,174件 |
| `auto` | 371/441 | 100/112 | 5 / 1 | 2,342件 |

比較件数は独立参照と予測の両方が揃った件数です。test 11本は件数のみで、正誤は採点していません。終了原因は高確信度の人手レビューを採用し、着弾はイン・アウトで比較しました。train の `clip_006` は人間の確認待ちとして、該当する照合を保留しました。

レビュー済み構成の99件と Auto の109件に経路選択から予測を補いました。統計は3モードの全10,060セルで変更前後がバイト一致しました。保留 ID は全件が場面 JSON と一致し、各構成で36フレームを元の SceneResult と照合しました。対象テスト38件、Analytics・PostgreSQL・DB-QA の回帰831件、最終 HEAD の push 前規約検査289件、Ruff、mypy、`kg_validate.py`、`kg_repro_paths.py` が通過しました。

| ローカル出力 | SHA-256 |
| --- | --- |
| [reviewed_sequence 集計 JSON](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/outputs/issue-3718/deliverables/reviewed_sequence-audit.json) | `d1bbc61634fd64bb4f439d902275f7fa648fbab854392134b0d2a0a50af9fff6` |
| [reviewed_sequence 場面 JSON](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/outputs/issue-3718/deliverables/reviewed_sequence-scenes.json) | `f8e05169ab30f6c440e35d20bf744346e4c705058dfc5aa4ca70842479b906ce` |
| [Auto 集計 JSON](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/outputs/issue-3718/deliverables/auto-audit.json) | `9c8eeb91774f78dc258db0b003f5a898a43367ac628ecebec82a9ded709af081` |
| [Auto 場面 JSON](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/outputs/issue-3718/deliverables/auto-scenes.json) | `cc7e97dcb77d3a969fcc35f5ff0f33fc03ae1509bd7019d1ab62cb44c9ead216` |

構成 (b) は専用コンテナ `tennis-lab-3714-audit-v6` の `127.0.0.1:55618/tennis_analytics` にあります。所有者ラベルは `parent-3714`、`owner_team_id=1`、Auto の ingest run／match context は `1/1`、参照 GT は `2/2` です。初回構築時の GT v2 ハッシュの転記誤りは修正し、再実行で固定入力の一致を確認しました。DB-QA は既存 CLI のパス初期化エラーを記録し、同じ生成関数を直接実行して1,993問を照合しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}