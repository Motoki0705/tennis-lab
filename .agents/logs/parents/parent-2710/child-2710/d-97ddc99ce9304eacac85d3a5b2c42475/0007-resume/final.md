B00の共通基盤とA0の100更新計測を、[ready PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188) に反映しました。ブランチは `codex/parent-2710-issue-2710-primary`、HEADは `2c8f85a9e6db8d765c8c9bb2fe777e9b7b9e3701` です。

**凍結と公開。** 既存のB00描画キャッシュ6,935枚を再利用し、新規描画0枚で `court-000` の学習2,048視点を公開しました。学習18軌道に対し、QA 32枚、合成stress 32枚、fit用合成val 16枚は別々の保留軌道です。W/Sの共通編集対象は1,024 IDです。A0 JPEGを使った差し替え試験では、全2,048件のJPEGバイト列と疎教師が一致しました。

| 凍結ファイル | SHA-256 |
|---|---|
| [共通manifest](https://github.com/Motoki0705/tennis-lab/blob/2c8f85a9e6db8d765c8c9bb2fe777e9b7b9e3701/outputs/court_detection/campaign/weather-sun-ablation-v1/inputs/view-manifest.json) | `a253af5aff4927cc5dabdca095149e8bf7662e4d3136222637333ac89504494b` |
| [A0学習視点](https://github.com/Motoki0705/tennis-lab/blob/2c8f85a9e6db8d765c8c9bb2fe777e9b7b9e3701/outputs/court_detection/campaign/weather-sun-ablation-v1/inputs/pool/A0.train.subset.json) | `1a87b296bb5cd812bd3d9fb3269ae44ccebb3467ebdb499d551c6173a1f95382` |

**実画像。** `real-video-v1` seed 42の元store全8 shardを検証しました。valは4,468枚、testは4,372枚で、各249動画、分割間の動画重複は0件です。B00撮影491フレームとTCD全画像の照合で近似一致は0件でした。会場名単位の照合は未実施です。両splitを動画単位で確認する層別タグの案と、約10〜20人時の見積もりを記録しました。[再現手順と層別案](https://github.com/Motoki0705/tennis-lab/blob/2c8f85a9e6db8d765c8c9bb2fe777e9b7b9e3701/knowledge/runs/run-court-weather-sun-foundation/README.md)

**速度と予算。** RTX 5060 Tiで定常 **1.102秒/更新**、CUDAピークは割当10.54 GiB・予約11.17 GiB、checkpointは書込5.17秒・CPU読込3.63秒でした。実val 256枚の計測から、全件処理をval約433秒・test約424秒と推定しました。起動・入力再検証・checkpointを含む5条件の見積もりは `5 × (2,478秒 + U × 更新秒)` です。**U=1,200、warmup 120、最終更新でvalidationとcheckpointを各1回、compile無効**を候補とします。平均速度で約5.28時間、最遅ブロック換算で約5.70時間です。1条件のfitは約36〜41分を見込みます。本番のUとGPU枠は親が確定します。[実測と計算根拠](https://github.com/Motoki0705/tennis-lab/blob/2c8f85a9e6db8d765c8c9bb2fe777e9b7b9e3701/knowledge/nodes/court_detection/000085-run-court-weather-sun-a0-speed-20261202.md)

push前検査212件、対象テスト18件が通過し、knowledge検証はエラー0件でした。4方式の編集画像生成とQA、層別タグ付け、本番の全件採点とH後処理は後続作業です。[PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46710724239)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}