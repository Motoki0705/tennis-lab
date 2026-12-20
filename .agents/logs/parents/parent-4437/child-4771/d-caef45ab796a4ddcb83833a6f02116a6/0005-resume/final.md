[PR #4777](https://github.com/Motoki0705/tennis-lab/pull/4777) を rebase・push しました。**#4493 と並行して正式レビューを開始できる状態です。**

### 1. 新しい HEAD

`52146333c96d5c54280e0bc171c3f95464fa2d86`

rebase 先は `c9f6e388a` です。変更2コミットの内容は前回と同一です。#4493 の指定版との変更ファイルの重複は0件でした。

### 2. 結合テスト

`8cb5dddde` と合わせた tree `52349fa835639973b775eedc28378ea2b0a8a80b` で実行しました。

| 対象 | 合格 | 失敗 | skip |
|---|---:|---:|---:|
| test_external_windows | 8 | 0 | 0 |
| test_edge_targets | 5 | 0 | 0 |
| ball_detection unit | 1,015 | 0 | 2 |
| **合計** | **1,028** | **0** | **2** |

所要129.21秒。固定パスに TrackNet がないためスキップされた2件も、E ドライブを参照して同じテスト関数を直接実行し、両方合格しました。

- pre-commit 合格、prepush 100件合格（308.47秒）
- Web・TrackNet・Meiji の digest は前回と一致
- 結合した木は未公開。使い捨て worktree は削除済み

### 3. README

パッチは以下に保存しました。

`outputs/ball_detection/4771/rebase/coordinates-8cb5dddde.patch`

指定版と結合した木の両方で適用検査に合格しています。

**現行READMEに直接の矛盾はありません。** ただし、以下の説明が不足しています。

- `data/README.md` — 最終画素中心を超えた場合の Gaussian・反転・長系列の補正と、評価参照の区別
- `data/datasets/README.md` — 保存座標の半開区間と TrackNet の遠端値の扱い

#4777 のブランチでは両READMEを変更していません。先にマージした場合、この説明の追加が #4493 のマージ後まで残ります。

### 4. 全体CI

| 対象 | 合格 | 失敗 | エラー | 重複除外後の失敗ID |
|---|---:|---:|---:|---:|
| [PR](https://github.com/Motoki0705/tennis-lab/actions/runs/50562408775) | 23,060 | 22 | 88 | 30 |
| [main](https://github.com/Motoki0705/tennis-lab/actions/runs/50562412980) | 23,054 | 22 | 88 | 30 |

両方とも CI の結論は failure ですが、**PR固有の失敗は0件**です。失敗22件・収集エラー8種類のIDと発生回数が一致しました。合格数の差は追加6件分です。

PR本文に検証結果を反映しました。正式レビューの開始判断を親に返します。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":4777,"head":"52146333c96d5c54280e0bc171c3f95464fa2d86","verification":[{"status":"passed","summary":"c9f6e388aへrebase・push済み。変更内容は同一、8cb5ddddeとの変更ファイル重複0件。ruff・mypyとprepush100件合格"},{"status":"passed","summary":"結合した木で境界13件とunit1015件が合格。固定データパスによるskip2件もEドライブ参照の個別実行で合格。使い捨てworktree削除済み"},{"status":"passed","summary":"Web・TrackNet・Meijiのdigest一致。READMEパッチはoutputs/ball_detection/4771/rebase/coordinates-8cb5dddde.patchに保存し適用検査合格。現行READMEに直接の矛盾なし、端の補正規則の説明が不足"},{"status":"passed","summary":"全体CIのPR 50562408775とmain 50562412980を比較。両方とも既存失敗によりfailureだが、失敗22件と収集エラー8種類は一致しPR固有0件。合格数はPRが6件多い"},{"status":"not_run","summary":"READMEパッチの適用は#4493のマージ後。#4777の正式レビュー開始判断は親に委ねる"}]}