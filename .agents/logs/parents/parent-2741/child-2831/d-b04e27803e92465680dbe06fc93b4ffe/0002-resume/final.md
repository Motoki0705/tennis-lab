`loco_geometry:main` を実行境界の台帳に登録し、幾何データの読込前に入力パスと出力先を検証するようにしました。台帳の変更が入った main を取り込み、担当ブランチに `7c4090012f70c0759aafa1354ceee74696fea04e` をコミットしました。

CLIの回帰テスト5件を含む15件が14.25秒で通過し、pre-commitのRuffとmypyも通過しました。構成監査2件を含む回帰テストと、実データ69件の幾何manifestの再生成を実行中です。両方の結果を確認後、同じPRにpushします。 [PR #2837](https://github.com/Motoki0705/tennis-lab/pull/2837)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T044025Z_c0466d059357_2831-config-loco","20261129T044025Z_ddda0fa33e39_2831-geometry-replay"]}}