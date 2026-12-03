正式レビュー round 1 の major 5件を修正し、[PR #3156](https://github.com/Motoki0705/tennis-lab/pull/3156) に `73d2b8fdc3ff57fb8ccac7e9aa787759d61a9c02` を push しました。関連テスト43件、pre-commit、push 前の規約テスト293件が通過しました。PR 本文と [#3113 の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3113#issuecomment-7343539270) を更新し、[CI の起動](https://github.com/Motoki0705/tennis-lab/actions/runs/46868328676) を確認しました。

作業 store の69本は初回 `built`、再実行 `verified` で、manifest と SHA256SUMS が一致しました。全14,959ファイル、ボール345配列、イベント620件、47/11/11 split、人物の raw mask、凍結 v4/v5 を照合しました。

- manifest SHA-256 `ee00d3503ed878cb812deed3598541e65b31d6b8f82702559420a956db83e323`
- SHA256SUMS の SHA-256 `418e69a11ef562b408f9fb32b87ae7f43e0fdc4ff8ac92a0b1d2a908e9d488cf`

### Major 5件の対応

| Major | 変更点と回帰テスト | 実データでの確認 |
| --- | --- | --- |
| 1. 照合した固定入力の読込 | `inputs.py` の `_clip_documents`・`FileChecks.open`、共有の `read_component_descriptor`・`_read_array`、`PinnedHMR2.process_with_models`、`release.py` の `_snapshot_annotations`・`_verify_annotation_pins` を修正。JSON・配列の差し替え、GPU 処理前後の映像差し替え、注釈スキーマ違いを検出する7ケースを追加。 | 69本で固定入力の照合、HMR2、イベント再生成が通過。映像が前後二回の照合の間だけ入れ替わり、元に戻る場合の制約は README に記載。 |
| 2. 身体の段別実行キー | `reconstruction.py` の `body_implementations`・`offline_gpu_settings`・`verify_current_body_keys` と `release.py` の `build_release` を修正。`test_v6_place_and_release_rebuild_gpu_keys_without_cuda` と `test_v6_placement_source_does_not_change_gpu_stage_keys` で、古いコード・モデル設定の拒否と配置変更時の GPU キー維持を確認。 | CPU 配置で69本すべての GPU 成果物を再利用。組立・再実行の両方で現在のコードとモデル資産からキーを照合し、生成 commit を manifest に記録。 |
| 3. Auto の全設定と GT | `identity.py` の `validate_match_default` と `export.py` の `identity_link_settings` で完全な設定と集約 digest を照合。既存の sidecar 公開テストに `match_default_settings`・`tracking_inventory` の拒否ケースを追加。 | `match_default` の全設定と GT の追跡一式を照合し、manifest に結び付いた69参照を採用。 |
| 4. 品質監査の分母 | `audit.py` の `confirmed_2d_frames`・`measured_four`・`body_flips`・`missing_gaps`・`identity_report` と `tracking_evaluation.py` の集計を追加。実測率の二つの分母、角度の折り返し、欠落をまたがない集計をテスト。 | 標準の5入口ですべて69本を読み戻し、全体・split・クリップ別の集計と GT 照合を出力。 |
| 5. 比較動画の矢印 | `render_comparison.py` の `body_heading`・`body_arrow_tips`・`panel` で補償回転と有効性 mask を使用。`test_v6_comparison_arrow_decodes_upright_front_and_skips_invalid` で直立時の −Y と無効行の除外を確認。 | `clip_013`・`clip_014`・`clip_049`・`clip_062` の比較動画4本を生成し、各 SHA-256 を監査 JSON と照合。 |

修正コミットは `cee875d069f072bcd65e71098f925d830c12d292` と `63083db51291518e6e24e42d74869a7af857c5b9` です。

### 段ごとの来歴

実行キーはクリップ別です。表は `clip_062` の実行キーで、全69本分は [照合記録](https://github.com/Motoki0705/tennis-lab/blob/73d2b8fdc3ff57fb8ccac7e9aa787759d61a9c02/outputs/meiji-v6-review-round1/round1-verification.json) と [manifest](https://github.com/Motoki0705/tennis-lab/blob/73d2b8fdc3ff57fb8ccac7e9aa787759d61a9c02/outputs/meiji-v6-review-round1/release/manifest.json) にあります。

| 段 | 処理と生成 commit | 実行キー |
| --- | --- | --- |
| T2 追跡 | 再利用。`2182918d6975e783a7595e30a7f0a6affdd2f3aa` | `0658af78090ff4d7db6362127f584a79cf24768818be5370b1caa2e5d0533231` |
| 身体入力 | push HEAD で再計算し、後続段で再利用 | `caa01a111c19da85985ec7a04b4d074ac57ba10332cfca64a7d623ab8dc4c8f8` |
| 代表視点 | push HEAD で再計算し、後続段で再利用 | `a8dc4afed58fbd015e199288384b90365beb9619b4f8287cb2b3c5ad4112a258` |
| HMR2 | push HEAD で再計算し、CPU 配置で再利用 | `fcf64ecde7e852acd955d716fb3cbb7ba6aa74fef357f260ec1cc0efa2137fdb` |
| GVHMR | push HEAD で再計算し、CPU 配置で再利用 | `ebc104708ea570260af5f68ae2c5236ed70e06d7b4cfa1646b766118e1b7f2bd` |
| 身体配置 | push HEAD で再計算 | `e7677b3adaa4b28f738f7c4c956f5bf4fae277ae5b9f2715bd3c193b485c1ad2` |
| SceneResult 組立 | push HEAD で再計算 | `c0a13fc6ac021c58d2750511b48951765ad387c6c435d18c322de7c718d40366` |
| イベント注釈 | push HEAD で再生成 | `3e5560e7f4101215a17cb5d05465e7fdceae9b8b921efb922a9c20c42889896c` |

### 69本の監査結果

| 指標 | v5 | v6 |
| --- | ---: | ---: |
| 4人実測・全元フレーム | 43,726 / 46,228（94.59%） | 45,878 / 46,228（99.24%） |
| 4人実測・独立2D確認で4人がそろったフレーム | 4,385 / 6,811（64.38%） | 6,537 / 6,811（95.98%） |
| 4人配置済みメッシュ | 41,949 / 46,228（90.74%） | 44,996 / 46,228（97.33%） |
| メッシュ欠落・選手フレーム | 4,534 / 184,912（2.45%） | 1,351 / 184,912（0.73%） |
| 身体正面が120°を超えて変化した有効隣接ペア | 0 / 179,909 | 0 / 183,082 |
| 胴体の最大再投影残差の p95 | 17.58 px（180,968行） | 17.64 px（184,176行） |

欠落区間は331→330件、最長は1,007→62フレームでした。同じ GT ID で照合できた位置差の p95 は約3.07 µm（179,216組）、身体正面角の差の p95 は約0.000164°（178,619組）でした。最大差はそれぞれ0.162 m、94.46°です。

Auto は確定 GT 271/271行に一致し、クリップ間ペアの適合率・再現率はともに9,047/9,047でした。GT の混合2行と保留3行は別途記録しました。ボールの外れ値と連続性は、配列のバイト一致により v5 と同一です。 [全指標と分母](https://github.com/Motoki0705/tennis-lab/blob/73d2b8fdc3ff57fb8ccac7e9aa787759d61a9c02/outputs/meiji-v6-review-round1/quality-audit/quality-audit.json)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}