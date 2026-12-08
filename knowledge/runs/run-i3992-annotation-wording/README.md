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

作業開始時の main `259f5a4fffcb65d1ecedfbc5f70446b4c9176ad4` を固定した。組み立て済みのシーンを読み込んで、CPUでイベント成分を更新した。標準の成分書き出しを `clip_027` で実行し、ハードリンクを使う経路の記述子とバイト単位で照合した。

シーン索引から標準の依存鎖をたどり、`multiview_scene_inputs` が参照する元のシーンとその上流、成分の配列、完了マーカーの設定を照合した。変換前から参照の外れたパスは0件だった。中間候補39,089件から今回参照が外れた2,484件を取り除き、候補を組み直した。各クリップ36件で、全体の内訳はJSON 138、YAML 69、NPY 2,208、NPZ 69。取り除いたファイルの論理サイズは29,903,379,290バイトで、配列2,277件は候補の新しいパスと同じinodeを共有する。中間候補の実行時ロック69件も除き、最終候補のロックは0件だった。 [件数・バイト数と目録の対応](evidence/retirement-summary.json) · [クリップ000–034の対象一覧とSHA-256](evidence/retirements-clip-000-034.json) · [クリップ035–068の対象一覧とSHA-256](evidence/retirements-clip-035-068.json)

候補の目録を再生成して全36,605項目の `match_manifest verify` を通し、標準の `read_annotated_match` で69クリップを読み込んだ。候補の目録とすべての収録ファイルは、中間候補の同じパスとSHA-256が一致した。再利用した検証は、注釈69本の文言、レビューの入力38件、確定版の終了原因69ポイント、`clip_027` の標準書き出しとのバイト照合である。元の配列・映像32,975パスと新しい参照先の配列は、候補で対応する各ファイルのSHA-256を照合した。取り除いた2,484パスと置換する210パスは、組み直し後の元の試合でSHA-256を再確認した。 [変換と目録検証](evidence/staging.json) · [採用したイベント配列のSHA-256](evidence/event-array-sha256.json)

候補を組み直すときは、目録とチェックサム一覧の7,146,220バイトを再生成し、収録ファイルをハードリンクで再利用した。作業ディスクへの新規書き込みの事前見積もりは、ディレクトリと記録の領域を含めて189,531,891バイトだった。

## 分析DB・Web・学習入力

固定したmainで対照と候補を作り、全40表・10,200行の件数、IDが一意な26表の行ID、`analytics_statistics.v19` の全3,412セルを比較した。統計の値、分子・分母、区間、状態、根拠が一致し、Web APIの検証出力も一致した。 [全表と統計の比較](evidence/web-comparison.json)

系列入力とC16が `SHA256SUMS` のハッシュを参照するため、最終候補のDBとWebを再構築した。対照側は元の目録とチェックサムの入力値が一致することを確かめ、同じコミットで構築した結果を再利用した。

DBの比較では、置き換えた文言、対応する入力SHA-256、シーンの参照、構築時刻を読み替えた。C16は入力の参照を読み替えた上で全文書を照合し、その実バイトと設定から系列入力・Web一覧のハッシュを検証した。`clips` の来歴は両側とも標準APIで読み込んだ各69クリップの記述と一致した。旧来歴の4ハッシュは元のイベント成分と照合し、適用後に参照できるようクリップ別の対応表に記録した。公開一覧は入力23表の行一覧のハッシュが一致した。独立DBのトランザクション行世代と、各世代の内容ハッシュの差も記録した。

最終候補から学習準備を再実行した。69アーカイブは #3927 の保存結果とバイト一致し、420配列は配列単位のSHA-256でも一致した。`inputs.json` の差分は、今回発行した目録、チェックサム、クリップごとのシーン索引と注釈の参照で、変換後のファイルのSHA-256は `292e1052fd92f665182e01cda8e4c418dc212e38072ba3c1decfd583176ac435`。 [学習準備の照合結果](evidence/preparation.json)

ポイントレビュー、試合目録、イベント段と、今回追加した2件の回帰テストは計33件が2.06秒で合格した。試験データで置換・追加・取り除きを適用して復旧し、元の目録とチェックサムへ戻ることを確かめた。実データのdry-runは置換210件、追加2,484件、取り除き2,484件の計5,178件を照合した。置換はJSON 208、目録・チェックサム2。追加と取り除きはいずれもJSON 138、YAML 69、NPY 2,208、NPZ 69で、実行時ロックは0件だった。 [dry-runの内訳](evidence/apply-dry-run.json) · [ジョブとテストの実行記録](evidence/validation-jobs.json)

対照DBの初回起動はボリュームの初期化で止まり、専用ディレクトリの初期コピーを外して再開した。その構築は統計とWeb検証まで成功したが、表の書き出しは1表で止まっていた。表一覧・行数・保存ファイルの揃いを検査するように直し、両側の40表を再取得した。両方の構築に使ったコンテナとボリュームの片付けは終了記録で確認した。 [途中経過](https://github.com/Motoki0705/tennis-lab/issues/3992#issuecomment-7513606109)

最終候補のDB構築では初期化中に45秒の起動待ちを超え、終了値124になった。起動待ちを180秒に延ばした1回の再試行で対照との比較まで完了し、専用コンテナとボリュームを片付けた。 [再試行の記録](evidence/validation-jobs.json)

## 再現コマンド

`CONTROL` は上記のGitコミットのcheckout、`BUNDLE` はこのrunディレクトリ。`MATCH` に変換前の試合、`STAGE` に同じファイルシステム上にある作業worktreeのGit管理外の新規ディレクトリを指定する。`STAGE` の親ディレクトリは作成しておく。以下のPythonコマンドは `CONTROL` で `PYTHONPATH=.` を設定して実行する。

```bash
(
  set -e
  scratch=$(mktemp -d "$(dirname "$STAGE")/i3992-intermediate.XXXXXX")
  trap 'rm -rf -- "$scratch"' EXIT
  .venv/bin/python "$BUNDLE/rebind.py" estimate --source "$MATCH"
  .venv/bin/python "$BUNDLE/rebind.py" stage --source "$MATCH" --output "$scratch/rebound"
  .venv/bin/python "$BUNDLE/prune_stage.py" --match "$MATCH" \
    --previous "$scratch/rebound" --output "$STAGE"
)
```

候補は `$STAGE/match_001`、適用用の全ファイル対応は `$STAGE/receipt.json`、クリップ別の退避対象と参照の対応は `$STAGE/retirements.json` に保存する。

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

### 適用前の照合

親が `staged-active` の36,606ファイルを、`SHA256SUMS` を含めて変換前の試合と照合した。同じinodeが33,912、置換210、追加2,484、取り除き2,484だった。追加した配列2,277件はすべて試合の既存ファイルと同じinodeで、取り除く配列2,277件の内容はすべて候補の別パスに残った。ロックファイルは0件で、採用中の索引から参照されない書き出し・イベント成分も0件だった。

注釈69本は、元のファイルに4種の語句の置き換えを適用した結果とバイト一致した。人のレビューは入力ハッシュ38件だけが異なった。置換・追加したJSON・YAMLには、版を指す文言、旧収録名、旧公開版名、旧クリップID、絶対パスがいずれも0件だった。チェックサム一覧の項目は候補のファイルと一致し、文字ファイルのSHA-256は一覧の記録と一致した。

### 作業ディスクへの適用

2026-12-08に親が `match_001` に適用した。`transfer.py dry-run` は置換210件、追加2,484件、取り除き2,484件の計5,178パスと、ロック0件を表示した。共有キューの実行中・待機中のジョブが0件であることを確かめ、保管タイマーを停止してから `transfer.py apply` を実行した。終了値は0だった。

実行時は、試合と同じファイルシステム上にあり、試合と候補の両方から独立したディレクトリを `BACKUP` に指定した。置換・取り除きの対象2,694ファイルと受領記録 `receipt.json` 1件を退避した。退避は人間の確認まで保管し、その後に親が削除する。

```bash
.venv/bin/python "$BUNDLE/transfer.py" dry-run --match "$MATCH" --stage "$STAGE"
.venv/bin/python "$BUNDLE/transfer.py" apply \
  --match "$MATCH" --stage "$STAGE" --backup "$BACKUP"
```

適用後の `match_manifest verify` は69クリップ・36,605項目で成功した。AI注釈69本の版を指す文言は0件だった。標準の読み込みで人のレビューを合成した69ポイントを確認し、分析用の `read_annotated_match` で69クリップを読み込んだ。

- 目録のSHA-256 `d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d`
- `SHA256SUMS` のSHA-256 `e73d4ce5b4ce3f08ea5de0cd0d951f2641c2ce80f343527f0f98ffcff95cd390`

### 保管ディスクへの反映

親が `storage-tier index` と `storage-tier mirror` を実行した。`mirror` の所要は約3時間52分だった。保管ディスクの `match_manifest verify` は作業ディスクと同じ目録のSHA-256で成功し、両ディスクの `SHA256SUMS` は `cmp` で一致した。`storage-tier verify` の終了値は0だった。検証後に保管タイマーを `start` で再開した。 [常駐入力の保管手順](../../../.agents/ops/storage_tier/README.md#resident-inputs-and-unmanaged-e-references)

### 復旧

`restore` は、退避した2,694ファイルと受領記録が `BACKUP` に揃っている間だけ使える。退避と作業ディスクのファイルのSHA-256を確認し、置換・取り除き前のファイルを戻して、今回追加したパスを外す。元の試合目録とチェックサムで全ファイルを検証する。

```bash
.venv/bin/python "$BUNDLE/transfer.py" restore --match "$MATCH" --backup "$BACKUP"
```
