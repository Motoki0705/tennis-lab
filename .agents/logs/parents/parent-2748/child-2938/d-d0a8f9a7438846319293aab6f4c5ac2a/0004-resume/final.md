major 2件を修正し、両方の ready PR に push しました。

| PR | 完全な HEAD |
|---|---|
| [実装 #2977](https://github.com/Motoki0705/tennis-lab/pull/2977) | `c0f4cc0b65e33a75515b741785ca601ff64d80a3` |
| [記録 #2978](https://github.com/Motoki0705/tennis-lab/pull/2978) | `1b98f23b55854181e67807a4560be4f07f203f40` |

**停止条件**を明示しました。observed 境界の PostgreSQL 回帰テストでは、矛盾区間と後続区間の遷移がともに0件で、後続に `score_chain_interrupted` が保存されることを確認しました。

| C3 の保留理由の分類 | 代表例 | スコアの扱い |
|---|---|---|
| 保留なし | `null` | 復元を進める |
| 成立した点の勝者を決める証拠が不足 | `no_decisive_contact`、`tracking_gap` | A/B に分岐 |
| 点の開始・サーブ側を確立できない | `contact_side_unknown`、`serve_not_observed` | 理由を保存して停止 |
| サーブ順・ポイント数・プレーの連続性に矛盾 | `multiple_points_or_server_conflict`、`serve_restart_tracking_gap`、`terminal_landing_followed_by_contact` | 理由を保存して停止 |
| フォルトやレットで得点の成立が不明 | `first_fault_without_second_serve`、`service_let_without_replay` | 理由を保存して停止 |
| 未知の理由 | 定義外の値 | 入力エラー |

理由40種類の全分類を記載しました。 [analytics README](https://github.com/Motoki0705/tennis-lab/blob/c0f4cc0b65e33a75515b741785ca601ff64d80a3/src/tennis_scene/analytics/README.md#restore-scores-in-auto)

**再現手順**は、記録 checkout の隣にある C3 の `compare.py` をファイルとして明示する形に修正しました。パス検査がディレクトリ指定を拒否したためです。現行 HEAD で40.65秒、旧実装 `eda332d56` で36.40秒かかり、両方の最終 JSON が記録とバイト一致しました。

**Meiji v5 の再評価**では、test の `clip_004` で `contact_side_unknown` により1回停止し、後続64点を中断しました。内訳は train 44、val 10、test 10です。真のスコアを含む点は前後とも69/69から4/69、単一スコアの一致は前27/69・後26/69から前2/69・後1/69、ゲーム数の単一一致は前56/69・後55/69から各4/69になりました。ゲーム・スコア系24セルは上下限18→0、算出不可6→24で、確定値と参考推定は各0です。

**検証**は analytics 単体408件（13.12秒、前回比+7）、PostgreSQL 結合40件（41.90秒、+1）、境界検査48件（68.32秒）が成功しました。Ruff・mypy・pre-commit、両方式の `db check`、記録のパス検査657参照と knowledge 検証811ノードも通過しました。両 PR の CI は新 HEAD で起動済みです。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}