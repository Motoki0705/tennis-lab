# 試合内の学習入力と独立採点ラベルの照合

実装PRでは広域コーパスの評価入力とプロセッサのテスト映像を試合ディレクトリへ移した。後処理学習の準備と詳細イベントの固定SFT入力には、下記の比較で入力の差と参照の連鎖が見つかった。 [#3927](https://github.com/Motoki0705/tennis-lab/issues/3927) · [実装PR #3936](https://github.com/Motoki0705/tennis-lab/pull/3936)

## モーション特徴

同じCPU抽出コードと固定SMPL-Xを使い、採用中の試合シーン、旧公開版シーン、#2600で固定した準備済み配列を3本で比較した。旧公開版を読む現行準備入口の分割は47/11/11。比較した全ての配列で旧公開版シーンからの抽出結果は固定済み配列とバイト一致した。 [配列ごとのSHA-256](evidence/motion-comparison.json)

| 試合内のクリップ | 選手特徴の不一致要素数 | 特徴の最大絶対差 |
| --- | ---: | ---: |
| `match_001/clip_000` | 30,301 | 4.1440×10⁻⁵ |
| `match_001/clip_027` | 19,624 | 3.2868×10⁻⁵ |
| `match_001/clip_043` | 51,256 | 4.0014×10⁻⁵ |

3本とも球の位置、有効mask、選手のroot・SMPL有効mask、選手枠のIDは一致した。現在の試合注釈と #2600 当時の注釈の比較では、3本のcoverageは一致し、採用イベントの行は異なった。

## 独立採点ラベル

#2542 で GPT-6.2 Sol が元の4視点映像を使って独立に採点したAIラベル。6本の旧ラベル、旧目録、試合内クリップをSHA-256で結び、同じFPS、フレーム数、4視点の媒体を確認した。試合内の保存先は `evaluation/independent_ball_events/clip_NNN.json`。採点イベント・区間・根拠を保ち、出所を `source: ai`、クリップIDを試合形式で記録した。 [採点の実行記録](../run-i2542-meiji-ball-events/inputs.json) · [ラベル変換](migrate_independent_labels.py)

変換後の6ラベルは計43,574バイト。`match_manifest generate` と `match_manifest verify` は69クリップ・36,605件で同じ結果を返した。独立ジョブの終了値は0、所要は1,884.011秒だった。再生成した `SHA256SUMS` から追加6件を除いた36,599行は #3784 の照合済みファイルとバイト一致した。`manifest.json`、既存の評価ファイル3件、人とAIの注釈142件もバイト一致した。 [ラベルの変換前後と目録の検証結果](evidence/scoring-labels.json) · [#3784 の目録](../run-i3784-match-scene-store/evidence/post-merge-main.json)

## 詳細イベントの固定入力と評価除外

固定リプレイは #3135 のGPU成果で、69予測と目録を合わせて923,338バイト。#3135の短窓はリプレイのmanifest、#3142の教師は短窓のmanifest、#3144のSFTは短窓と教師の両manifestを固定する。実ファイルのSHA-256と目録の参照を照合した。#2750 はこのSFTのvalを継続評価に使用している。 [#3135の実行記録](../../reports/meiji-v4-event-vlm-inputs.md) · [#2750の評価計画](https://github.com/Motoki0705/tennis-lab/issues/2750#issuecomment-7504913532) · [入力のSHA-256と走査件数](evidence/event-inputs.json)

| 固定済みデータ | 旧IDを含む行 | 試合の評価ID判定で遮断する行数（旧IDあり → 試合IDのみ） |
| --- | ---: | ---: |
| #3135 短窓候補 | 1,347 | 444 → 0 |
| #3142 教師候補 | 40 | 0 → 0 |
| #3142 採用教師 | 22 | 0 → 0 |
| #3144 SFT train | 903 | 0 → 0 |
| #3144 SFT val | 240 | 240 → 0 |
| #3144 SFT test | 204 | 204 → 0 |

この比較は行に対するクリップID判定を数えた。ハッシュ、URL、文言による照合は実装上の別条件である。#3146の固定計画が参照する119ソースに対する `blocked_source` の対象は、どちらの条件でも0件。#3146と#3275の既存計画の外部教師リストは空。広域コーパスの実装PRでは現在の試合の22評価注釈と固定SFTの評価1,512行を読めることを確かめた。

## 旧IDと旧配置の検索

初回の実装 `d7727bc9377f25f11964dd5070b4de35c6db1340` では `rg -n 'published_clip|video_000|multiview-v[0-9]|benchmarks/multiview' src scripts tests` は134行に一致した。後処理準備、リプレイ、評価除外、対応モジュールとその契約テストは当時の親判断の対象。人物追跡・選手検出の明治3カメラ入力や独立したベンチマーク、テスト内の仮ID、注釈から旧名を拒否する規則、`unpublished_clips` の統計名にも一致した。実プロセッサテストの旧公開版へのパスは実装PRで試合内の素材に切り替え、同じSHA-256の4フレームを読んだ。 [検索結果](evidence/legacy-path-scan.txt)

試合ディレクトリへの切り替え後の実装 `d6a65b79ebdeb17d486c91aa175be94344158452` では同じ検索に124行が一致し、旧公開版と旧RAW配置を読む入口は0件だった。 [切り替え後の検索結果](evidence/post-migration-legacy-scan.txt)

ストレージ移行の #3932 を取り込んだ `e571db6fce3d50a47fb42d995f9e6b0479c2a098` では121行が一致し、旧公開版と旧RAW配置の読込口は0件だった。検索件数の差は別の3カメラデータセットを参照していた文書の3行。 [統合後の検索結果](evidence/post-integration-legacy-scan.txt)

| 種類 | 残った箇所 |
| --- | --- |
| 固定Event VLM成果物 | `frozen_meiji.py` が固定リプレイ・SFTと評価除外で使う録画IDを定義する。`sft/statistics.py` の `unpublished_clips` は保存済みSFT統計のフィールド名で、検索に部分一致する。 |
| 他のデータセット | 人物追跡・選手検出の明治3カメラ入力、その可視化・関連文書、独立した比較ベンチマークの動画ID。 |
| 合成fixture・例・検証規則 | `tests` と `src/tennis_web` の契約テスト、入力例の動画ID、注釈文に旧来歴を残さない検証規則。旧4カメラのRAWと処理済みパスを明記する `test_storage_resident_data.py` は一時ディレクトリにデータを作って保存規約を検証する。 |

SFTの入口を変更する前に、main `eca20f6efe3ba9e176d3d5486b1022db38439d37` と #2750 の作業ブランチ `cacbb20e13798cc16068a2d60a4cb5e2024a1c7f` のマージベースから `sft/release.py` の差分を確認した。該当ファイルの変更は0件だった。

## 試合ディレクトリへの切り替え後の実データ検証

実装 `d6a65b79ebdeb17d486c91aa175be94344158452` で `post_train prepare` を実行し、試合内のシーン・注釈・評価データから69クリップを準備した。分割47/11/11の所属と、独立採点6本のイベントおよび有効フレームは #2600 の固定入力と一致した。固定済みの準備ファイル70件と学習済み重み9件は、シンボリックリンクを解決したパスでも旧シーンのツリーの外で読み出せた。 [準備結果のハッシュと比較](evidence/consumer-migration.json)

| #2600 の学習時の準備結果と比較した項目 | 一致したクリップ数 |
| --- | ---: |
| ボール座標・ボール有効マスク・FPS・採点対象範囲 | 各69/69 |
| 選手root有効マスク | 56/69 |
| 選手SMPL有効マスク | 55/69 |
| 選手枠のID | 63/69 |
| 選手特徴・イベント教師（未知イベントを含む） | 各0/69 |

イベント教師が全69本で異なるのは、#2600 で固定した学習当時の注釈と、現行の準備が `ai_annotation/ball_events/` から読む採用注釈の版が異なるためである。採点対象範囲は両方の注釈で全69本が一致した。

最新公開版を対照にした `clip_000`、`clip_027`、`clip_043` では、選手特徴・ボール・有効マスクの全配列と選手枠のID、イベント教師が試合内の準備結果と一致した。3本の選手特徴は学習時の保存配列とそれぞれ30,301、19,624、51,256要素が異なる。親は、最新公開版と試合内シーンの一致と、固定の準備70ファイル・重み9件の保存場所を根拠に、#2600 の学習時との差を試合入力の版更新として受け入れた。今後の準備には採用中の試合入力を使い、#2600 の再現には固定の準備配列と重みを使う。

実装 `f1160aa12ab6d324057020f122eb94266f40315b` で最新公開版との比較を全69本に広げた。ボール座標、ボール有効マスク、選手特徴、選手root有効マスク、SMPL有効マスクの型・形状・SHA-256はすべて一致した。FPS、選手枠のID、イベント教師、採点対象範囲も全69本で一致した。試合側は保存済み配列を再利用し、公開版側はメモリ上で抽出した。CPUジョブの終了値は0、所要は238.317秒、新規出力は108,926バイトだった。 [全クリップのSHA-256](evidence/latest-scene-arrays.json) · [照合スクリプト](compare_latest_scenes.py)

短窓を2本生成した。`clip_000` で14候補、`clip_027` で8候補を得た。試合内IDに対応させた候補の属性、照合行、見逃し行、リプレイ予測のSHA-256は固定短窓と一致した。候補の比較ではカメラ映像の資産参照を省いた。SFTは試合内のRAW 4本から再計算したハッシュを公開目録へ反映して再シリアライズし、既存目録とのバイト一致を確かめた。CPUジョブの終了値は0、所要は291.784秒、出力は約430 MBだった。 [生成と照合の実行記録](evidence/consumer-migration.json)

実装 `0ce28bfd39196829ffa72fbdd6567587607c68ea` で固定コーパス・教師・SFTの走査を再実行した。固定SFTのval 240行・test 204行を含め、評価IDで遮断した行の件数と対象は記録値と一致した。実データ検証を実行した版からの差分は、後処理のテストにあるimport 1行。 [評価除外の走査結果](evidence/event-inputs.json)

## 正式レビューの修正

- 準備は試合時刻に加え、カメラごとの元動画フレーム範囲も検査する。切り出し時の丸めで分割間のクリップが同じ元フレームを共有すると拒否する。実データ69本の276カメラ区間で分割間の重複は0件だった。
- 独立採点の対象は試合目録の `SHA256SUMS` に載る `evaluation/independent_ball_events/` の6本から決める。全6本がtestに属することを検査する。実データでは既存の準備結果と6本の注釈SHA-256が一致した。
- 広域コーパスは、試合入力の設定に `meiji.manifest` または `meiji.gt_dirs` が混在すると母集団を作る前に拒否する。
- SFTの公開生成は `match.json` の登録IDと、RAW 4本のSHA-256を固定SFTの元録画と照合する。実データから公開目録を再シリアライズし、固定SHA-256 `6676ad3a2b895449a1b8f2e04b1531caec91eafe3d0b101063b5c0c13629c285` と一致した。

修正 `15a6849e55caa9ebea7b0185fc7dd69efa901709` で影響範囲16件と規約テスト272件が合格した。実装は `9248e23b734f8eef8f731fcf99a44b3446fadb73` でmainにマージされた。 [実装PRの検証結果](https://github.com/Motoki0705/tennis-lab/pull/3936)

## マージ後の再準備

統合済みmain `157ac36ef9992c396504bc1ccd3a7628d4641467` の完全なチェックアウトで、試合ディレクトリから69本を再準備した。分割は47/11/11で、独立採点6本を含む420配列のSHA-256と、69個の準備アーカイブが記録値と一致した。イベント教師と来歴を格納する `inputs.json` もSHA-256 `61c1f63fe37834e594a62edd472e3aef9e99835aa88631827350c27e1542c43c` で一致した。CPUでの準備は228.077秒、照合を含む独立ジョブ全体は243.617秒、終了値は0。準備結果は120,325,040バイトだった。 [全配列とアーカイブの照合結果](evidence/post-merge-preparation.json)

## 再現

`repro.sh` は実行記録にある6本をメモリで変換して元と変換後のSHA-256を出力する。6本がすべてtestに属することも照合する。`--apply` を付けると試合内に公開し、`match_manifest generate`、`match_manifest verify` を実行する。既存ラベルが変換後のバイトと一致する場合は再実行できる。入力の配置は `SCORING_MATCH`、`SCORING_BENCHMARK`、`SCORING_REFERENCES` で指定できる。

```bash
bash knowledge/runs/run-i3927-match-learning-inputs/repro.sh
```

`compare_motion.py` は旧公開版を読む準備入口を保持したソース版 `a63a889585a45bfa114aefb9b73ff0be54702dae` のコードを使う。旧シーンの目録と準備済み配列の実体は [#2600の照合記録](../group-i2600-motion-fusion/verified-inputs.json) に従う。`audit_event_inputs.py` にはローカルまたは正本ミラーの `event_vlm` ディレクトリと、#3135 の固定リプレイ目録を渡す。

```bash
export PYTHONPATH="$PWD"
.venv/bin/python knowledge/runs/run-i3927-match-learning-inputs/compare_motion.py \
  --match "$MATCH_DIRECTORY" --benchmark "$TRAINING_SCENES" \
  --prepared "$TRAINING_PREPARED" --smplx "$SMPLX_MODEL"
.venv/bin/python knowledge/runs/run-i3927-match-learning-inputs/audit_event_inputs.py \
  --match "$MATCH_DIRECTORY" --event-root "$EVENT_VLM_ROOT" \
  --replay-manifest "$REPLAY_MANIFEST" --corpus-root "$CORPUS_ROOT"
```

試合ディレクトリへの切り替え後は下記のコマンドでCPU準備、短窓の試験生成、固定SFT目録のRAWハッシュ照合を行う。出力には新規ディレクトリを指定する。

```bash
.venv/bin/python knowledge/runs/run-i3927-match-learning-inputs/verify_match_consumers.py \
  --match "$MATCH_DIRECTORY" --smplx "$SMPLX_MODEL" \
  --frozen-prepared "$TRAINING_PREPARED" --weights "$TRAINING_RUNS" \
  --latest-scenes "$LATEST_PUBLISHED_SCENES" --fixed-windows "$FIXED_WINDOWS" \
  --fixed-sft "$FIXED_SFT" --output "$VALIDATION_OUTPUT"
```

全69本の追加比較は、前回の実行が生成した `prepared` を再利用する。最新公開版のアーカイブをクリップ単位で検証・抽出し、配列をメモリ上でハッシュ化する。実装PRのチェックアウトで実行し、`RECORD_CHECKOUT` に記録PRのチェックアウトを指定する。

```bash
export PYTHONPATH="$PWD"
.venv/bin/python "$RECORD_CHECKOUT/knowledge/runs/run-i3927-match-learning-inputs/compare_latest_scenes.py" \
  --prepared "$VALIDATION_OUTPUT/prepared" --latest-scenes "$LATEST_PUBLISHED_SCENES" \
  --smplx "$SMPLX_MODEL" --output "$ARRAY_COMPARISON_JSON"
```

マージ後の再準備は統合済みmainの完全なチェックアウトで実行し、`RECORD_CHECKOUT` から記録済みの配列SHA-256を読む。新規出力ディレクトリには準備結果と照合JSONを保存する。

```bash
export PYTHONPATH="$PWD"
.venv/bin/python "$RECORD_CHECKOUT/knowledge/runs/run-i3927-match-learning-inputs/verify_main_preparation.py" \
  --match "$MATCH_DIRECTORY" --smplx "$SMPLX_MODEL" --output "$POST_MERGE_OUTPUT"
```
