# 削除・移設対象の実測

容量表は第1段適用前の計測です。保管側の試合を完全なミラーにした結果は第1段の実行結果に、第2段のdry-runと実際の削除結果は第2段の実行結果に記録しています。 [第1段](README.md#2026-12-08-の実行結果) · [第2段](README.md#2026-12-08-の第2段の実行結果)

各表のパスはD・Eそれぞれのcheckout相当パス直下にある `data/` からの相対表記です。論理量は通常ファイルの `st_size` の合計です。割当は各行で `(st_dev, st_ino)` を一意にし、 `st_blocks × 512` を合計しました。単独回収はその行で同じinodeの全リンク名を取り除く場合の通常ファイルの割当です。別行の合計には、全対象で重複を除いた第2段の集計を使います。ディレクトリ・リンク自身の管理ブロックは含めません。E上での改名は保管先に同じブロックを保持します。

### D:

| パス | ファイル／リンク | 論理量 | inode重複除外の割当 | 単独削除時の回収見積り | 扱い |
|---|---:|---:|---:|---:|---|
| `tennis_multiview/matches/match_001` | 36,600／0 | 135.82 GiB | 96.06 GiB | 61.37 GiB | 保持。Dは稼働中の試合、Eは第1段後に完全なミラーへ更新 |
| `tennis_multiview/processed/meiji_3cam` | 0／1 | 0 | 0 | 0 | 第1段でDのリンク解除 |
| `tennis_multiview/processed/meiji_3cam.tar` | 0／1 | 0 | 0 | 0 | 第1段でDのリンク解除 |
| `tennis_multiview/processed/meiji_4cam/benchmarks` | 0／1 | 0 | 0 | 0 | 第2段でDの旧リンクを解除 |
| `tennis_multiview/processed/meiji_4cam/dataset/dataset.json` | 1／0 | 19 KiB | 20 KiB | 20 KiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/dataset/videos/video_000/clip_000-068_ball_events` | 209／0 | 281.83 MiB | 282.37 MiB | 282.37 MiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/dataset/videos/video_000/clip_000-068_ball_events_v2` | 70／0 | 703 KiB | 852 KiB | 852 KiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/dataset/videos/video_000/clip_000-068_ball_positions` | 138／0 | 40.66 MiB | 41.07 MiB | 41.07 MiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/dataset/videos/video_000/clip_000-068_ball_positions_rev1` | 66／0 | 11.54 MiB | 11.66 MiB | 11.66 MiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/dataset/videos/video_000/clips` | 345／0 | 2.87 GiB | 2.87 GiB | 276 KiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/point_outcome_gt/observations_v1` | 2／0 | 14 KiB | 20 KiB | 20 KiB | 第1段で削除。レビュー・サービスを試合内で照合 |
| `tennis_multiview/processed/meiji_4cam/point_outcome_gt/review_v1` | 13／0 | 158.90 MiB | 158.92 MiB | 158.92 MiB | 第1段で削除。レビュー・サービスを試合内で照合 |
| `tennis_multiview/processed/meiji_4cam/point_outcome_gt/review_v2` | 39／0 | 758.56 MiB | 758.64 MiB | 758.64 MiB | 第1段で削除。レビュー・サービスを試合内で照合 |
| `tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.draft.v1.json` | 1／0 | 88 KiB | 92 KiB | 92 KiB | 第1段で削除。レビュー・サービスを試合内で照合 |
| `tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v1.json` | 1／0 | 88 KiB | 92 KiB | 92 KiB | 第1段で削除。レビュー・サービスを試合内で照合 |
| `tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json` | 1／0 | 89 KiB | 92 KiB | 92 KiB | 第1段で削除。レビュー・サービスを試合内で照合 |
| `tennis_multiview/processed/meiji_4cam/projects.json` | 1／0 | 37 KiB | 40 KiB | 40 KiB | 第2段で削除 |
| `tennis_multiview/processed/tennis_clip` | 0／1 | 0 | 0 | 0 | 第1段でDのリンク解除 |
| `tennis_multiview/processed/tennis_clip_source` | 0／1 | 0 | 0 | 0 | 第1段でDのリンク解除 |
| `tennis_multiview/raw/meiji_3cam` | 0／1 | 0 | 0 | 0 | 第1段でDのリンク解除 |
| `tennis_multiview/raw/meiji_4cam` | 6／0 | 31.83 GiB | 31.83 GiB | 0 | 第2段で削除 |
| `tennis_multiview/raw/tennis_clip` | 0／1 | 0 | 0 | 0 | 第1段でDのリンク解除 |
| `tennis_multiview/raw/tennis_clip_source` | 0／1 | 0 | 0 | 0 | 第1段でDのリンク解除 |
| `tennis_multiview_linux_retained` | 0／1 | 0 | 0 | 0 | 第1段で別名を解除。Eの11リンクは移設対象RAWと同じ相対名 |

### E:

| パス | ファイル／リンク | 論理量 | inode重複除外の割当 | 単独削除時の回収見積り | 扱い |
|---|---:|---:|---:|---:|---|
| `tennis_multiview/matches/match_001` | 497／0 | 34.73 GiB | 34.73 GiB | 34.73 GiB | 保持。Dは稼働中の試合、Eは第1段後に完全なミラーへ更新 |
| `tennis_multiview/processed/meiji_3cam` | 592／0 | 6.58 GiB | 6.58 GiB | 6.58 GiB | 第1段でE上で改名 |
| `tennis_multiview/processed/meiji_3cam.tar` | 1／0 | 1.62 GiB | 1.62 GiB | 1.62 GiB | 第1段でE上で改名 |
| `tennis_multiview/processed/meiji_4cam/benchmarks/.multiview-v3-555a246aa` | 18,927／0 | 73.64 GiB | 59.15 GiB | 13.04 GiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/benchmarks/.multiview-v3-59a62db3c` | 18,927／0 | 73.64 GiB | 59.15 GiB | 13.04 GiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/benchmarks/.multiview-v3-cba442a2d` | 18,927／0 | 73.64 GiB | 59.15 GiB | 13.04 GiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/benchmarks/.multiview-v5-before-p2786-round1` | 21,413／0 | 114.24 GiB | 85.21 GiB | 13.03 GiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/benchmarks/README.md` | 1／0 | 3 KiB | 4 KiB | 4 KiB | 第1段で削除。旧公開版の案内 |
| `tennis_multiview/processed/meiji_4cam/benchmarks/multiview-player-evaluation-v1` | 67／0 | 202.40 MiB | 202.55 MiB | 202.55 MiB | 第2段で削除。人物pose固定採点bundle |
| `tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v1` | 16,616／0 | 46.07 GiB | 46.11 GiB | 2.92 GiB | 第2段で削除。人物pose固定bundleの生成元 |
| `tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v2` | 16,443／0 | 46.07 GiB | 46.11 GiB | 3.50 MiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v3` | 18,927／0 | 73.64 GiB | 59.15 GiB | 4.55 MiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v4` | 21,342／0 | 101.21 GiB | 72.19 GiB | 5.05 MiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5` | 21,413／0 | 114.24 GiB | 85.21 GiB | 0 | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6` | 14,959／0 | 87.01 GiB | 72.50 GiB | 69.64 GiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6-identity` | 5／0 | 3.65 MiB | 3.66 MiB | 3.66 MiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/dataset/dataset.json` | 1／0 | 19 KiB | 20 KiB | 20 KiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/dataset/videos/video_000/clips` | 345／0 | 2.87 GiB | 2.87 GiB | 2.87 GiB | 第2段で削除 |
| `tennis_multiview/processed/meiji_4cam/projects.json` | 1／0 | 9 KiB | 12 KiB | 12 KiB | 第2段で削除 |
| `tennis_multiview/processed/tennis_clip` | 7／0 | 50.09 MiB | 50.11 MiB | 50.11 MiB | 第1段でE上で改名 |
| `tennis_multiview/processed/tennis_clip_source` | 58／0 | 19.30 MiB | 19.45 MiB | 19.45 MiB | 第1段でE上で改名 |
| `tennis_multiview/raw/meiji_3cam` | 21／0 | 65.79 GiB | 65.80 GiB | 65.80 GiB | 第1段でE上で改名 |
| `tennis_multiview/raw/meiji_4cam` | 6／0 | 31.83 GiB | 31.83 GiB | 31.83 GiB | 第2段で削除 |
| `tennis_multiview/raw/tennis_clip` | 1／0 | 911 KiB | 912 KiB | 912 KiB | 第1段でE上で改名 |
| `tennis_multiview/raw/tennis_clip_source` | 1／0 | 188.13 MiB | 188.13 MiB | 188.13 MiB | 第1段でE上で改名 |
| `tennis_multiview_linux_retained` | 0／11 | 0 | 0 | 44 KiB | 第1段で別名を解除。Eの11リンクは移設対象RAWと同じ相対名 |

## 第2段を同時に実行する場合の回収量

| ディスク | 通常ファイル | 論理バイト | inode重複除外後の割当バイト | 対象外の別名が保持するバイト | 回収見積り |
|---|---:|---:|---:|---:|---:|
| D | 836 | 37,606,105,356 | 37,608,112,128 | 37,255,528,448 | 352,583,680 B（336.25 MiB） |
| E | 188,319 | 900,112,963,942 | 262,888,837,120 | 91,495,600,128 | 171,393,236,992 B（159.62 GiB） |

第1段でDの終了原因57件から962,433,024 B、Eの案内文書1件から4,096 Bを回収する見込みです。Dの第2段には旧 `benchmarks` へのシンボリックリンクの解除も含みます。旧RAWの動画4本・音声2本と旧切り出し映像276本の282 inodeは試合側の名前で残ります。Eの旧4カメラとEにある497ファイルの試合の部分コピーは、共有inodeが0件です。

### Eで別名が残る場所

| ディレクトリ | 対象inodeへの別名数 | inode数 | 共有割当バイト |
|---|---:|---:|---:|
| `.worktree-outputs/parent-1722-issue-2605-primary` | 3,675 | 220 | 288,948,224 |
| `.worktree-outputs/parent-2742-issue-2742-solver` | 855 | 235 | 851,304,448 |
| `.worktree-outputs/parent-2748-issue-2939-primary` | 21,413 | 17,963 | 91,495,600,128 |
| `.worktree-outputs/parent-2882-issue-3113-primary` | 1,050 | 345 | 3,080,896,512 |
| Eのマウント直下 `tennis-lab-demo.xcx2PbVb/` | 1,106 | 1,106 | 17,078,992,896 |

Eの別名は28,099件です。対象外のリンクを持つ17,963 inodeすべてで `第2段の名前数 + 別名数 = st_nlink` が一致しました。最も大きい行が全17,963 inodeを含み、他の行は同じinodeの集合の一部です。Eで残る割当は重複を除いた85.21 GiBです。表の別名ディレクトリはいずれも操作対象の外に置きます。 [別名集計の出力](dry-run.txt)

## 人手作業と採点の由来

- Dの旧 `projects.json` から同期4件、区間と確認済みスコア各69件、試合設定を新しい `human_annotation/` と `match.json` に照合しました。Eの旧 `projects.json` にある同期4件と区間69件も一致しています。両ディスクで旧切り出し69件の区間、フレーム数、fps、解像度、カメラ順は新しい記述と一致しました。 [試合入力の移行](../run-match-input-migration/README.md)
- 終了原因の人手作業は所有者訂正1件と次の人手レビュー37件です。両方の回を `human_annotation/point_outcome_review.json` で確認し、第2回の37件の確定値とメモを全件照合しました。試合内のAI注釈に保存したサービス観測25件も一致しました。 [注釈の移行](../run-i3783-match-annotation-migration/README.md)
- 学習・評価の分割47/11/11はV6と同じです。V6の参照選手IDはハッシュと69クリップ276行が `evaluation/player_identity.json` と一致しました。目視打者111件は試合内に保存され、旧CSVのハッシュが一致しました。 [注釈の移行](../run-i3783-match-annotation-migration/README.md)
- 明治3カメラと単眼には別収録の区間・レビュー・派生データがあるため、7件のツリーをまとめてEの保管先へ移します。旧別名の11件は移設する明治3カメラRAWと同じファイルへのシンボリックリンクです。
- 人物pose固定bundleへの人間の寄与は、6クリップ（003、057、004、013、040、028）の評価対象としての合意と、6クリップ×4カメラの重ね描き動画24本の採用判断です。manifestに6件の選定理由と集合が収録されています。手入力の関節座標・box・マスクは0件です。評価用の1,711フレーム、6,844視点画像、固定身体入力6件は、保存GVHMRフレーム・SMPLのCOCO17回帰とカメラ投影・bbox生成・品質マスクのコードから生成されています。固定bundleの67ファイルには疑似GT NPZ 6件、身体入力NPZ 6件、確認動画24件、代表静止画24件、目録や監査など7件があります。実体の目録ピン `3dc496513380a39d4511ff7f8711f4192eababa5109f6a0506f88a60baa70580` を通し、既存の `load_reference_frames` と `load_body_input_manifest` で件数を照合しました。 [選定・採用の記録](https://github.com/Motoki0705/tennis-lab/issues/2492) · [生成と目視確認の記録](https://github.com/Motoki0705/tennis-lab/issues/2495) · [生成コード](../run-meiji-multiview-player-evaluation/build.py)
- 固定採点bundleと生成元V1は第2段の対象です。削除後は `src/tennis_scene/evaluation/player_pose/` の `load_reference_frames` と `load_body_input_manifest` に渡していたこの固定入力が失われます。採点の再実行には別の固定bundleが必要です。 [現行の入力契約](../../../src/tennis_scene/evaluation/player_pose/README.md)

## 実行順と読取経路

| 対象 | 条件 |
|---|---|
| 明治3カメラ・単眼、Dの旧参照、Eの11別名、終了原因の旧57件と案内1件 | #3932のマージ後に第1段を実行済み。固定参照の撤去は実装PRの `rg` で確認済み |
| V3–V6、途中生成版、旧RAW、旧切り出し・注釈 | #3927マージ後。ball_refiner_3d の目録・旧scene、VLM上流の予測参照、SFTの旧RAW `video_000/cam*.mp4`、wide_domain_corpusの旧目録・イベントディレクトリの切替を `rg` で検査して第2段 |
| V1・V2、人物pose採点データ、選手ID連結、残りの旧ディレクトリ | 第2段の同じ確認に合わせて取り除く。人間の固定採点データの削除判断とラベル内訳は上記 |
| Eの試合データ | 第1段後にEの既存497件を保全し、完全なミラーを作成済み。第2段の適用時にD/Eを再検証する |

#3932の版では現行コードから旧参照を検出しました。第2段の適用はこの結果が0件になり、#3927の統合コミットが実行checkoutの祖先になったときに進みます。キャプチャ内の収録名や一時ディレクトリを使うテストfixtureは、既知の行に限って検査から外しています。 [#3932上のrg結果](reader-gate-3932.txt) · [旧学習入力の対応](../run-i3784-match-scene-store/training-inputs.md)

Dの試合は `SHA256SUMS` 自身を含む36,600ファイルでした。チェックサム一覧36,599件とパス集合が一致し、目録を含む10件の照合が通っています。旧ディレクトリを扱う操作パスは `data/tennis_multiview/{raw,processed}/` と旧別名ツリーに固定します。 [前回の容量・照合記録](https://github.com/Motoki0705/tennis-lab/issues/3785#issuecomment-7507215523) · [前回の第1段スクリプトとdry-run](https://github.com/Motoki0705/tennis-lab/issues/3785#issuecomment-7507218664)
