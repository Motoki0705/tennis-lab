# 保存形式・shard共有・RGB cacheの比較

同じ全入力・読出し行順・attempt数・pass数から12方式を測定する。小さなfixtureの結果から
運用方式を自動採用しない。実動画の測定も通常の資源scopeを使い、停止中の予算を迂回しない。

| 軸 | 比較する値 |
|---|---|
| 形式 | taskのnative store、同じJPEGとlabelを格納したImageRecord store |
| shard | attemptごとのcopy、元の不変shardへのhardlink |
| cache | 毎passで復号、attemptごとのRGB保持、全attemptでRGB共有 |

元形式のadapterは[composition層](../../../../annotation/storage_comparison.py)が所有する。
共通測定層はlabelの意味を解釈しない。

| adapter | rootに指定する入力 | 行とkey |
|---|---|---|
| `ball_frames` | `clips.jsonl` を持つ[ボールdataset](../../../../ball_detection/data/datasets/README.md)の1出自。出自は `clips.jsonl` の `dataset` で決まる | `clips.jsonl` 順の全camera-clipの全frame。keyは `<clip ID>:<clip内frame番号>` |
| `player_frames` | [`PlayerFrameStore`](../../../../player_detection/data/store.py)が開く選手のframe store | storeのframe行とframe key |
| `image_records` | 共通ImageRecord。`descriptor` にそのdescriptor全文を指定する | record行。keyは行番号 |

変換形式は**比較専用**で、既存training readerにそのまま渡せる公開datasetではない。

## 固定と実行

1. `StoreSpec(adapter, root, descriptor)` を固定rootに保存しhashで参照する。
   rootは既存storeのrole相対ディレクトリ。共有するshardはadapterが列挙する。
2. `InspectStorageOperation(specification, limits)` を標準CLIの `submit` へ渡す。
   全ファイルのhash/size、shard区分、全frame数とmetadata digestを `CapturedStore` に固定する。
   未知のadapter、symlink、special file、上限超過は拒否する。
3. `ComparisonRequest(source, rows, attempts, passes, limits,
   maximum_written_bytes, converted_shard_bytes)` を保存する。sourceはcaptureの参照。
   rowsは重複しない0始まりの読出し行順、attemptsは1〜50、passesは2〜100。
   変換はsample行だけでなく全frameを含む。
4. `CompareStorageOperation(request)` を `submit` し、完了receipt内のreportを読む。
   plan/runtimeに `inspect_storage` と `compare_storage` のCPU/I/O枠とcostを明示する。
   CLIの使い方は[標準入口](../../../../annotation/README.md)を参照する。

limitsには走査entry数、source file bytes、frame数、各frameのpixel数を指定する。
file/frame上限は受け入れる素材量の上限であり、readerの最大PSS保証ではない。
PSS・割当容量・空き容量・timeoutはstage supervisorが別に管理する。
`maximum_written_bytes` は新しく書く画像・index・cache等のpayloadの保守的な予約上限。
hardlinkの共有payloadは重ねて予約しない。directory・receipt・inventoryの容量は資源scopeに
含める。npz indexとnpy headerは上界を予約するため、予約量は実測容量と一致しない。

保存先は `campaigns/<campaign>/jobs/<job>/comparison/`。sourceへのwrite、move、
unlinkは行わない。hardlink作成によるsource inodeのlink数とctimeの変化は生じる。
失敗したattemptの途中成果は保持する。新しいjob attemptから再測定し、成功済み操作の再送は
既存receiptを返す。hardlink不可能時のcopy代替、壊れたcacheの再復号代替は行わない。

## 同一性と計測の解釈

全行のkey・JPEG bytes・label digestとstore metadataを変換前後、各attemptで照合する。
ballのlabelはclip ID、出自別の型付き行、Meijiの同期情報・イベント文書で、metadataは出自、
dataset digest、全clipの `clips.jsonl` の行とsplitである。ballのdatasetは教師を保存せず、
[教師判定](../../../../ball_detection/data/README.md#教師と評価参照)は学習・評価の読込時に行うため、
教師は比較対象に含まれない。playerのlabelはclip metadataとframe/instance表の全列で、
`teacher_supervision` 列は含まない。配列はdtype・shape・bytesで保存するので、空bbox、
NaNの位置、`confirmed_empty` も維持する。
sample行では復号RGBのshape・dtype・画素digestを全passで照合する。cache keyはsource
capture、row identity、JPEG/label/画素digest、OpenCV/NumPy版とRGB契約を結び付ける。

reportは変換時間、attemptごとのcopy/link時間・reader構築時間、各passのread時間、
復号回数とcache hit数を記録する。初回cache missの時間にはcache書込を含む。
各sampleの画素hash照合はread timerの外で行う。
全方式は固定順で逐次実行し、hash確認やcloneがfilesystem cacheを温める。
OS cacheの破棄やfsyncによる永続化待ちは行わないため、初回passをcold read、
結果を並列throughputや耐久書込の測定とは呼ばない。

各方式のinventoryは「形式のtemplate + その方式の全attempt/cache」の和集合を数える。
native templateは元store、変換templateは新規ImageRecordであり、両方の総保持量を求める
場合は別途全体inventoryを取る。sourceと変換templateのinventoryも保存する。
logical bytes、inode重複除外後のallocated bytes、files、hardlink数を確認できる。
方式間で共通のtemplateを持つため、各方式の容量を単純加算しない。
これはGCの削減可能量や実解放量の保証ではない。

reportの `adopted_policy` は常にnull。測定は運用方式を自動で変更しない。
実素材・実attempt数での結果、利用readerとの整合、予算と保持方針を確認した後、
`decisions.record_decision(layout, PolicyDecision(...))` で明示した選択を不変保存する。

`PolicyDecision` はdecision ID、report参照、選んだ `PolicyChoice(format, shards, cache)`、
採用理由、利用範囲、保持理由、reader互換性の根拠参照を必須にする。reportに無い方式、
固定rows/attempts/passesと異なる測定、根拠のhash変更、同じIDへの決定の上書きを拒否する。
決定は `storage/decisions/<ID>.json` に保存し、測定要求・capture・inventory・reader根拠と
ともに台帳で保護する。保存後・保護前の中断は同じ決定の再送で回復できる。
小さな合成fixtureの選択にはその利用範囲を記録し、実素材で採用したとは扱わない。
