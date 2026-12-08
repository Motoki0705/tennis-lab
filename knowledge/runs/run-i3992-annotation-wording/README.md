# 試合内の注釈文言と参照の付け替え

対象は `match_001` のAIイベント注釈69本。依存先と検索方法を先に照合し、適用済みのシーンとレビューの参照の更新を範囲に含めた。 [依存調査](https://github.com/Motoki0705/tennis-lab/issues/3992#issuecomment-7511713981)

| 欄 | 変更前の例 | 変更後の例 | 件数 |
| --- | --- | --- | ---: |
| `notes` | `[v2再注釈] 奥の水色短パン選手の左手` | `[再注釈] 奥の水色短パン選手の左手` | 69 |
| `excluded_events[].reason` | `元v1注釈でポイント外` | `元の注釈でポイント外` | 249 |
| `events[].recheck_notes` | `元v1のstatus=uncertain` | `元の注釈のstatus=uncertain` | 1 |
| `point_outcome.rationale` | `V4注釈なし。` | `移行元の注釈なし。` | 7 |

4欄に対する語句の置き換えを元のJSONのバイト列上で行った。69本で置き換え結果と候補が完全一致し、4欄を除いた正規化JSONも完全一致した。対象欄に版を指す文言は0件。レビューは第1回の訂正1件と第2回の37件を順に再生して入力SHA-256を計算した。ハッシュ38欄をマスクするとレビューのバイト列が一致し、合成後の終了原因も69ポイントで一致した。 [照合結果と変換前後のSHA-256](evidence/staging.json)

## 試合とシーン

作業開始時の main `259f5a4fffcb65d1ecedfbc5f70446b4c9176ad4` を固定した。既存の組み立て済みシーンを読み込んで、CPUでイベント成分を更新した。標準の成分書き出しを `clip_027` で実行し、ハードリンクを使う経路の記述子とバイト単位で照合した。候補を標準の `read_annotated_match` で読み、69クリップのアクティブな依存鎖を確認した。

変換前36,605ファイルと候補39,089ファイルの目録検証が通った。元の配列と映像32,975パスのSHA-256はすべて一致し、新しい参照先の配列は元のファイルのハードリンクである。新しい参照先はイベント成分の2,208 NPYと69シーンのNPZで、NPZ全体が同一なので内容の配列も同一になる。候補は書き出しの世代を追加し、旧世代の記述・設定・書き出しも保持する。新しい世代の作成で書いたJSON・YAML・目録は47,827,806バイトだった。全体の事前見積もりは351,421,537バイトで、同じディスク上での再実行用配列とディレクトリ分を含む。 [アクティブなイベント配列のSHA-256](evidence/event-array-sha256.json)

## 分析DB・Web・学習入力

固定したmainで対照と候補を作り、全40表・10,200行の件数、IDが一意な26表の行ID、`analytics_statistics.v19` の全3,412セルを比較した。統計の値、分子・分母、区間、状態、根拠が一致し、Web APIの検証出力も一致した。 [全表と統計の比較](evidence/web-comparison.json)

DBの比較では、置き換えた文言、対応する入力SHA-256、シーンの参照、構築時刻を読み替えた。C16は入力の参照を読み替えた上で全文書を照合し、その実バイトと設定から系列入力・Web一覧のハッシュを検証した。`clips` の来歴は両側とも標準APIで読み込んだ各69クリップの記述と一致した。現行のイベント段で発行する来歴を候補に採用し、旧来歴の4ハッシュは候補に保持した過去のイベント成分から照合できる。公開一覧は入力23表の行一覧のハッシュが一致した。独立DBのトランザクション行世代と、各世代の内容ハッシュの差も記録した。

学習準備の69アーカイブは #3927 の保存結果とバイト一致した。420配列は配列単位のSHA-256でも一致した。`inputs.json` の差分は、今回発行した目録、チェックサム、クリップごとのシーン索引と注釈の参照で、変換後のファイルのSHA-256は `0c724b29cb2f4155c80beffb6b7af6816ea26204f064132cd5185a0c9982b5f6`。 [学習準備の照合結果](evidence/preparation.json)

単体テストはポイントレビュー、試合目録、イベント段の31件が1.85秒で合格した。適用と復旧は試験データで通し、復旧後の目録とチェックサムを照合した。実データではdry-runが2,694パスのハッシュ検査に合格した。置換210件はJSON 208、目録・チェックサム2。追加2,484件はJSON 138、YAML 69、NPY 2,208、NPZ 69だった。 [dry-runの内訳](evidence/apply-dry-run.json) · [ジョブとテストの実行記録](evidence/validation-jobs.json)

対照DBの初回起動はボリュームの初期化で止まり、専用ディレクトリの初期コピーを外して再開した。その構築は統計とWeb検証まで成功したが、表の書き出しは1表で止まっていた。表一覧・行数・保存ファイルの揃いを検査するように直し、両側の40表を再取得した。両方の構築に使ったコンテナとボリュームの片付けは終了記録で確認した。 [途中経過](https://github.com/Motoki0705/tennis-lab/issues/3992#issuecomment-7513606109)

## 再現コマンド

`CONTROL` は上記のGitコミットのcheckout、`BUNDLE` はこのrunディレクトリ。`MATCH` に変換前の試合、`STAGE` に同じファイルシステム上にある作業worktreeのGit管理外の新規ディレクトリを指定する。`STAGE` の親ディレクトリは作成しておく。以下のPythonコマンドは `CONTROL` で `PYTHONPATH=.` を設定して実行する。

```bash
.venv/bin/python "$BUNDLE/rebind.py" estimate --source "$MATCH"
.venv/bin/python "$BUNDLE/rebind.py" stage --source "$MATCH" --output "$STAGE"
```

候補は `$STAGE/match_001`、適用用の全ファイル対応は `$STAGE/receipt.json` に保存する。

分析DBとWebは、同一の `CONTROL` から対照と候補を別々に構築する。`OUT` は試合と別ファイルシステムの作業用ディレクトリ。各構築が作成した専用PostgreSQLコンテナとボリュームは終了時に片付ける。依存は `uv.lock` の版を使用する。

```bash
bash "$BUNDLE/snapshot_web.sh" "$CONTROL" "$MATCH" "$OUT/baseline"
bash "$BUNDLE/snapshot_web.sh" "$CONTROL" "$STAGE/match_001" "$OUT/candidate"
.venv/bin/python "$BUNDLE/compare_outputs.py" \
  --baseline "$OUT/baseline" --candidate "$OUT/candidate" \
  --match "$MATCH" --stage "$STAGE" --output "$OUT/web-comparison.json"
```

`PREPARED_INPUTS` は #3927 の変換前 `prepared/inputs.json`。`SMPLX` は当時の準備と同じモデルファイルを指定する。 [保存済み準備との比較方法](../run-i3927-match-learning-inputs/README.md#マージ後の再準備)

```bash
.venv/bin/python "$BUNDLE/verify_preparation.py" --stage "$STAGE" \
  --baseline-inputs "$PREPARED_INPUTS" --smplx "$SMPLX" --output "$OUT/preparation"
```

## 親による適用と復旧

`dry-run` は両目録と対象ファイルのSHA-256を確認し、追加・置換するファイルの一覧と種類別の件数を出す。親が結果を確認した後、試合と同じファイルシステム上の新規ディレクトリ `BACKUP` を指定して適用する。対象ファイルを試合の外へ退避し、候補のファイルを配置する。最後に候補で再生成した目録と `SHA256SUMS` を置き、標準の目録検証を実行する。

```bash
.venv/bin/python "$BUNDLE/transfer.py" dry-run --match "$MATCH" --stage "$STAGE"
.venv/bin/python "$BUNDLE/transfer.py" apply \
  --match "$MATCH" --stage "$STAGE" --backup "$BACKUP"
```

適用前に戻すときは、退避した世代とライブ側のファイルのSHA-256を確認した上で、元のファイルを戻し、今回追加したファイルを外す。元の試合目録とチェックサムで全ファイルを検証する。

```bash
.venv/bin/python "$BUNDLE/transfer.py" restore --match "$MATCH" --backup "$BACKUP"
```

保管ディスクへの反映は、親が適用後の目録を確認してから既存の保管手順で行う。 [常駐入力の保管手順](../../../.agents/ops/storage_tier/README.md#resident-inputs-and-unmanaged-e-references)
