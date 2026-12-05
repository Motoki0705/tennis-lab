# Court Detection 実画像の天候・光条件タグ

Issue #2710 の実画像評価に使う `real-video-v1`（seed 42）の8,840枚を固定した。判定はTCDの元画像を使い、モデル予測を参照せずに1名で行った。判定基準は土台のcommit `5fa265e3d80ea31b4f5a3056d2728feb66850d2c` の表に従った。 [実画像の層別案](../run-court-weather-sun-foundation/README.md#実画像の層別案)

## 判定と確認範囲

各動画の先頭・末尾とその間の等間隔な時点に近い元フレームを計6枚選んだ。6枚以下の動画は全枚を代表とした。代表でタグ・撮影条件が変わる動画、判定が境界的な動画、判定不能候補の動画は、registryにある全フレームを時系列で見直した。代表で一様と判断した動画は、動画のタグを全IDへ展開した。以下の画像数は確認範囲を示す。原寸の107枚は表示済み画像の再確認を数えた。

| 確認範囲 | val | test | 計 |
|---|---:|---:|---:|
| 代表を見た動画数 | 249 | 249 | 498 |
| 代表画像数 | 1,334 | 1,326 | 2,660 |
| 代表確認後に全フレーム確認へ回した動画数 | 74 | 90 | 164 |
| 上記164動画の画像数 | 1,297 | 1,683 | 2,980 |
| 全フレームを確認した動画数（短尺の代表のみも含む） | 119 | 138 | 257 |
| 確認した異なるTCD画像数 | 2,228 | 2,516 | 4,744 |
| 原寸JPEGを再確認した画像数 | 63 | 44 | 107 |
| 代表からタグを展開した動画数 | 130 | 111 | 241 |

最初の参照画像を開いてから原寸確認と判定修正を終えるまで約22分（経過時間）。暗部、白線上の影、雨筋・奥行きに沿ったかすみの候補を原寸で見直し、前後の登録フレームとも比較した。一様と判断した動画の短いカットや、動画内のregistry採録間隔より短い現象は見落とし得る。

判断が分かれやすい箇所は次のように扱った。

- 選手の足元の局所的な影や、ネット本体に沿う細い影、コート外だけの影では `strong_shadow` を付けなかった。審判台や客席などの濃い投影影が白線を横切る場合は、狭い範囲でも付けた。一様な日陰や屋内照明でも、判定材料が十分なら `normal` とした。
- 逆光は光の方向の手がかりと、その反対側に見える暗いコートや人物を併せて判断した。濡れに見える表面の白斑や、画面全体の低コントラストは周辺の時点と比較した。
- 通常のスコア表示がある画像は、表示の周囲に残る手がかりで判定した。画面切替の合成やリプレイで元の光・天候を読み取る手がかりが不足した5枚は `unknown` とした。

## 集計とB00照合

数値は画像数 / 当該タグの画像を1枚以上含む動画ID数。動画内でタグが変わるため、動画数はタグ間で重複する。同一画像の複数タグとタグ対の重複は両splitとも0件だった。

| タグ | val | test |
|---|---:|---:|
| 全件 | 4,468 / 249 | 4,372 / 249 |
| `normal` | 4,256 / 243 | 4,220 / 245 |
| `strong_shadow` | 208 / 28 | 151 / 29 |
| `backlight` | 0 / 0 | 0 / 0 |
| `rain` | 0 / 0 | 0 / 0 |
| `fog` | 0 / 0 | 0 / 0 |
| `unknown` | 4 / 4 | 1 / 1 |
| 2タグ以上の画像 | 0 / 0 | 0 / 0 |

逆光・雨・霧は0枚のため、この集合でそれぞれの実環境での頑健性を評価できない。

B00の `view-manifest.json` の `scene.captured_frames` にある抽出JPEGから、撮影時点を均等に選んだ24枚をハッシュ照合して表示した。並列した緑のコートと淡褐色の外周、緑の防風幕、フェンス、樹木、背後の白い多層建物を手がかりに、評価集合の498動画すべての代表と全フレーム確認分を見比べた。同じ会場に見える動画IDは見つからなかった。会場外を映さない画角では識別の手がかりが限られる。既存の画像ハッシュ照合でも近似一致は0件だった。 [B00元動画との照合](../run-court-weather-sun-foundation/README.md#実画像の層別案)

## 入出力と再生成

出力 `outputs/court_detection/campaign/weather-sun-ablation-v1/real-tags/real-tags.csv` は1,039,345 bytes、SHA-256 は `740be273214b8b7c597cc5fe9ccc6d20e04639963f2e8948fe087d64e4ad56c2`。runの1ファイル上限256 KiBを超えるため、worktreeのoutputsに置いた。Gitに保存した `test-review.csv`（152,416 bytes）と `val-review.csv`（125,673 bytes）から、同じバイト列を再生成できる。コンタクトシートと抽出JPEGの保存先もoutputs。 [run成果物の保存基準](../../docs/artifacts-and-maintenance.md#run成果物の保存基準)

判定表は `id,tags,evidence`。一様な動画は動画IDを1行、全フレームで判定した動画は各sample IDを1行に記録した。展開後のCSVはregistryと同じ順序の `sample_id,video_id,split,tags,evidence`。代表による展開行に `representatives_expanded:`、当該動画の全フレームを見た行に `all_frames:`、原寸で再確認した行に `(native JPEG)` を記録した。

| 入力 | SHA-256 |
|---|---|
| `registry.json` | `b642a2dd84e4b9d0d68cdd61747dade1ef449cf86174daa163f6fc28ec7ede93` |
| registryの正規化内容 | `d943d569c87e0974590eeaf01cdc1b526da4f6eeb0ca65bbd54c05a12c32d60a` |
| `tcd/dataset.json` | `fd0aa741a66ce6f47f85cadc798658be7a7a06a7729f21adf324f8b360771f41` |
| `tcd/index.npz` | `31c1f71e57f4575bd0d72491fa65af31467e226c84045fcfaa0784bf7c13982b` |
| `view-manifest.json` | `a253af5aff4927cc5dabdca095149e8bf7662e4d3136222637333ac89504494b` |

作業worktreeのルートで実行する。入力はprimary worktreeの `inputs` を参照する。別の場所にコピーした場合は上のSHA-256を照合して `inputs` を指定する。

```bash
export PYTHONPATH=.
run_dir=knowledge/runs/run-court-weather-sun-real-tags
inputs=../parent-2710-issue-2710-primary/outputs/court_detection/campaign/weather-sun-ablation-v1/inputs
out=outputs/court_detection/campaign/weather-sun-ablation-v1/real-tags

.venv/bin/python "$run_dir/real_tags.py" assemble \
  --registry "$inputs/registry.json" \
  --decisions "$run_dir/test-review.csv" "$run_dir/val-review.csv" \
  --csv "$out/real-tags.csv"
.venv/bin/python "$run_dir/real_tags.py" validate \
  --registry "$inputs/registry.json" --csv "$out/real-tags.csv"
sha256sum "$out/real-tags.csv"
```

`validate` は全IDとの1対1対応、順序、split、タグの排他規則を検証し、split別の画像数・動画数・重複を再集計する。画像確認の再現では `ImageRecordStore.jpeg` がTCDの各JPEGのハッシュを照合する。代表・全フレーム・B00のシートと、原寸で見るJPEGを次で生成する。

```bash
.venv/bin/python "$run_dir/real_tags.py" sheets \
  --registry "$inputs/registry.json" --store "$inputs/tcd" \
  --output "$out/representatives"
for split in test val; do
  mapfile -t videos < <(cut -d, -f1 "$run_dir/$split-review.csv" |
    sed -nE 's/^(.+)_[0-9]+$/--video=\1/p' | uniq)
  .venv/bin/python "$run_dir/real_tags.py" sheets \
    --registry "$inputs/registry.json" --store "$inputs/tcd" \
    --output "$out/full-$split" "${videos[@]}"
done
.venv/bin/python "$run_dir/real_tags.py" b00 \
  --manifest "$inputs/view-manifest.json" \
  --scene data/synthetic_data_generation/scenes/B00 \
  --output "$out/b00-reference.jpg"
mapfile -t native < <(rg '\(native JPEG\)"?$' "$out/real-tags.csv" |
  cut -d, -f1 | sed 's/^/--sample-id=/')
.venv/bin/python "$run_dir/real_tags.py" extract \
  --registry "$inputs/registry.json" --store "$inputs/tcd" \
  --output "$out/native" "${native[@]}"
```

CSVの件数・順序、タグ規則、動画単位の展開とフレーム単位の判定を、既存のregistryテストと併せて検証する。`-B` でrun配下のPythonバイトコード生成を抑止する。

```bash
PYTHONPATH="$run_dir:." .venv/bin/python -B -m pytest -q -n 0 \
  "$run_dir/test_real_tags.py" \
  tests/unit/tasks/court_detection/scaling/test_real_split.py
```
