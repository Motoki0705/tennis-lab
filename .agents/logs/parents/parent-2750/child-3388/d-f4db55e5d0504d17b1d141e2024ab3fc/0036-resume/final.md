実装PR [#3473](https://github.com/Motoki0705/tennis-lab/pull/3473) をreadyにし、`Closes #3388` と受入条件ごとの証拠を反映しました。記録PR [#3480](https://github.com/Motoki0705/tennis-lab/pull/3480) も更新し、両HEADでCIの成功を確認しました。

| 成果 | ブランチ | HEAD |
|---|---|---|
| 実装 | `codex/parent-2750-issue-3388-primary` | `47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9` |
| 記録 | `codex/parent-2750-issue-3388-knowledge` | `db898d979b4e075240b5b2a43275750b351dc539` |

- **共通CLI**。入力条件の反映を結合テストで、4モデルへのcheckpointの引き渡しを模擬バックエンドで確認しました。固定snapshotは4モデルとも実機で評価済みです。学習済みcheckpointの実機評価は未確認です。
- **保存・再採点**。逐次保存、中断後の再開、候補ごとのseedを検証しました。採用した5 runで生出力のSHA-256と再採点結果が一致し、`parse_error` と `invalid_label` を区別して集計できました。
- **testの隔離**。releaseを開く前に `--split test` が拒否され、転送用bundleにはvalの参照媒体だけが入ることを結合テストで確認しました。
- **推論経路と速度**。M1はTransformers、M2〜M4はvLLMで実行しました。M4非思考の同一64件は厳格採点が64/64件一致し、いずれも `parse_error` でした。生成文は43/64件で完全一致し、準備待ちと推論の処理量は2.74倍でした。LSF 3514では同時24件・バッチ上限8,192・MTP無効で478.33生成トークン/秒、KV使用率p95は69.4%、押し出しは0件でした。持続的なCPU飽和は観測されませんでした。 [速度計測](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7403526482)
- **A0の記録**。非思考は4モデル各848件、M4思考はLSF 3501の64件を保存しました。思考64件の打ち切りは0件で、思考長は中央値6,388.5、p95 11,560、最大13,314トークンでした。由来別指標、時間、トークン数、VRAM、SHA-256、無効な旧run（LSF 3473〜3475）の扱いを記録しました。 [実行記録](https://github.com/Motoki0705/tennis-lab/pull/3480)

実装のpre-commit、関連pytest 36件、push前規約テスト292件と、記録の規約テスト188件が通過しました。最新の `origin/main` に対する `kg_validate.py --check-summary --base-ref origin/main` は876ノードで連番重複、エラー、警告が0件でした。 [実装CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47251319924) · [記録CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47282285326) · [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/47282285334)

M4思考のval全848件と本番構成の決定は、tool call経路を扱う #3474 以降に移りました。本番条件は `xhigh`、生成上限65,536です。 [範囲変更](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7403634275)

**実行費用**。A100のLSF実行時間は試行を含めて8時間17分26秒、うち採用した6 runは3時間52分45秒でした。Codexセッションは12月4日15時47分 JSTの記録で計110,316,771トークンです。入力109,871,214（うちキャッシュ106,741,760）、出力445,557でした。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}