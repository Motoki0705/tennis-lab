PR #3404 の major 3件を修正しました。検証中の HEAD は `321db02e98d5172138336025d45085c388446a6a` です。

- `2ada3b297a118118160cb9a3ef33b37ce8471634` — 本番組立、診断、Blender 書き出し、ランキングが同じ確定済み配置を使います。修正前に保存メッシュとの照合で落ちた両経路を含め、pytest 83件が通りました。
- `9d77c3b3641fdc585f848e0d0ee2bbd5a32342ee` — Hydra の既定をレシピ別に解決し、FastHMR への GVHMR 専用項目の明示指定を拒否します。設定関連の pytest 72件が通りました。
- `321db02e98d5172138336025d45085c388446a6a` — README に、採点用の空 override の基準と、SHA-256 照合用の無効値を明示した基準の作り方を記載しました。

最終 HEAD での再採点は、実行元を示す `evaluation_commit` 以外の全項目が E015 と一致しました。pre-commit は通過済みです。候補・基準の再生、関連 pytest 一式、規約テストの結果を確認してから push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T103608Z_c82b99772628_i3403-review-candidate","20261203T103608Z_cee4c19c8389_i3403-review-baseline","20261203T103608Z_cd58ffac50e3_i3403-review-pytest","20261203T103608Z_cdae4e2a7500_i3403-review-prepush"]}}