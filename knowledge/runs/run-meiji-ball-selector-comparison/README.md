# Meiji-4camのボール観測選択比較

[#2833](https://github.com/Motoki0705/tennis-lab/issues/2833) の固定入力による比較。

## 評価前の検証計画

- 4foldの除外cameraと固定分母は `test_fourfold_callback_and_geometry_are_invariant_to_heldout_evidence_and_labels` と `test_paired_bootstrap_resamples_whole_clips_with_their_support` を再利用する。run側では同じcameraの選択が全視点と全retained foldで一致し、Cの採否・座標・confidence・平滑化前座標が保存済みv4と一致することを全clipで照合する。
- 2D幅は小さな手計算入力で検証する。4・10・20 pxの厳密な境界、欠測・確認済み不在の分母とTPの変化、LOCO・gross error不変、同じ予測から得た候補上限を確認する。評価基盤の画像境界は `test_2d_scoring_uses_native_image_bounds_before_and_after_loess` を再利用する。
- 事前固定の検証は、Kペア共通設定、G8-contの一差分、val完了への束縛、選択commitと再起動ガードを確認する。短時間のCPUテストと、valの1 clip（各方式、全4view＋4fold）による入出力の試走を使う。固定testは選択commitの後に一度だけ開く。

## 固定入力と採点

検出器はConvNeXt T8の既定 `i935-mixed-ft-s42-epoch09.ckpt`、score ≥ 0.5。候補枠の先頭はnative heatmapから復号したargmax。K=8は同じargmaxに保存済みの局所peakを最大7個加える。Kごとに同じ閾値を適用する。4台の元映像のSHA-256とフレーム軸を照合し、提示時刻をselectorへ渡す。現行Cは保存されたlinear gate後の観測から再生し、v4の出力と照合する。W/Gは閾値を通った候補を選び、同じ座標LOESSを適用する。再捕捉点でLOESSの区間を分ける。三角測量の入力は採用した実観測に限る。 [共通検出入力と参照来歴](../run-i2741-meiji-ball-evidence/README.md) · [実験計画とSHA-256](plan.json)

幾何は #2831 の全69clipのコート・人物由来inventoryに固定。Meiji-4cam multiview-v5の47/11/11分割のうちvalとtestを評価する。1台の選択をそのcameraの証拠と提示時刻だけで計算し、全視点およびそのcameraを含むfoldで同じ配列を使う。全視点と4foldは同じ三角測量設定で別々に再構成する。foldごとに入力cameraのSHA-256を記録し、除外cameraへの投影は採点段で計算する。 [評価基盤](../../../src/tennis_scene/evaluation/ball3d/README.md)

2Dの主評価はFHD相当10 px未満。元画素換算は `10 × hypot(W,H) / hypot(1920,1080)`。全映像1920×1080なので10 pxに一致する。4 px未満は既定の元画素幅、20 px未満はFHD相当。3幅を同じ選択・座標に適用する。外部2D参照の `observed` を主にし、`candidate_supported`・`estimated`・`interpolated`・`approved_all` とAI目視を個別に集計する。grossは出力のある参照点で10・20・40 FHD相当pxを超える場合。4fold LOCOは参照のある固定分母で欠測・無効投影・20 FHD相当px超をfailureとし、誤差分位数の母数は投影有効点。真の接触近傍は独立したイベント列のshot・bounce・netの±3 source frame。clip bootstrapは両条件を対にして2,000回、seed 42。同一収録内11clipの差を推定する。 [採点スクリプト](measure.py) · [外部参照とAI目視の由来](../run-i2741-meiji-ball-evidence/README.md)

下流は `event_detection.method=rule` の既定 `RuleThresholds` と同じ関数を全視点・各foldへ適用し、shot・bounce・net接触を±2 source frameで1対1照合する。#2363の球依存を含まない3D関節列から左右hipの中点と両wristを作り、全条件・foldで共有する。#2363の人物再構成失敗clipは同じruleの球単独経路を使う。人物入力のdescriptor、来歴、共通幾何への座標一致を照合する。全イベント注釈を使う評価に加え、外部参照の各statusまたはAI目視で既知のcamera-frameが1台以上あるフレームに評価coverageを絞った値を出す。後者ではcoverageから外れた事象・予測も落ちるため、少数の監査フレームでの感度として扱う。 [#2363の人物再構成](../run-i2363-trt-player-video/README.md) · [event呼び出し](predict.py)

## valの設定選択規則

W系は既定の約60 FHD pxのゲートを中心に約40・60・80 pxを比較する。G系はfitとlinkの許容幅を同方向に動かした3設定を比較する。各設定でK=1・8を実行し、外部2D参照 `observed` のshot・bounce・netの各窓について、2D F1・2D欠測率・LOCO failure・coverageのC比を使う。1ポイントを超える最大劣化が最小になる設定を優先し、同値ならKペアの全体quality平均で選ぶ。qualityは10 px F1、LOCO coverage、`1 − LOCO failure` の平均。G8-contは確定したG8の `enable_turns` だけをfalseにする。方式の推奨には3つの全体指標でC以上、いずれかで1ポイント以上改善、かつイベント窓の最大劣化1ポイント以内を求める。該当がなければCを選ぶ。設定・幅・規則の正本は固定計画。 [固定計画](plan.json)

## 再現手順

固定検出store・#2831の幾何inventory・#2363のアーカイブを読み取り専用で使う。`--output` は `outputs/` 配下の新しい作業ディレクトリ。予測・視認用動画はそこで保存し、Gitには集計とdigestを残す。準備と各評価は親CLIの独立ローカルjobとして実行する。 `repro.sh` はCPUの数値計算スレッドを1にし、1分割分のchecksummed mmapを保持できるようopen fileのsoft limitを確保する。 [実行入口](repro.sh)

```bash
run=knowledge/runs/run-meiji-ball-selector-comparison
shared=/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs
out="$PWD/outputs/meiji-ball-selector-comparison"
inputs=(
  --evidence-root "$shared/parent-2741-issue-2741-data/tennis_scene/precompute/meiji-ball-evidence/i2741-v1"
  --geometry-root "$shared/parent-2741-issue-2741-eval/loco-geometry/inventory-main"
  --archived-clips "$shared/parent-2278-issue-2363-primary/i2363/i2363-all-v1/inputs/dataset/videos/video_000/clips"
)

PYTHONPATH=.agents/ops .venv/bin/python -m parent.local_jobs start --name meiji-val-inputs -- \
  bash "$run/repro.sh" prepare "${inputs[@]}" --output "$out/prepared/val"
PYTHONPATH=.agents/ops .venv/bin/python -m parent.local_jobs start --name meiji-val-search -- \
  bash "$run/repro.sh" val "${inputs[@]}" --output "$out"
```

準備の終了後にval探索を開始する。val完了時の `val/selection-candidate.json` を `selection.json` としてコミットすると、固定testを起動できる。新しい場所での独立再現では、valログと新しい選択候補を照合し、その実行用branchに採点前の選択ファイルをコミットして `test` を一括起動する。日時・実測コストの違いを含めて別実行として保存する。 `test` は既存のtestディレクトリへの再実行を拒否する。比較動画にはvalの保存予測を用いる。

```bash
PYTHONPATH=.agents/ops .venv/bin/python -m parent.local_jobs start --name meiji-fixed-test -- \
  bash "$run/repro.sh" test "${inputs[@]}" --output "$out"
PYTHONPATH=.agents/ops .venv/bin/python -m parent.local_jobs start --name meiji-review-clips -- \
  bash "$run/repro.sh" review "${inputs[@]}" --output "$out"
bash "$run/repro.sh" record --output "$out" --record-dir "$out/recorded-tables"
```

費用は各条件を別プロセスで実行し、各cameraの選択と全4viewの三角測量のCPU時間をclip・source frameあたりで集計する。4foldとイベント規則のCPU時間、プロセス最大RSSを別に記録する。検出証拠の準備は共通で、detector GPU時間は #2832 の再計測に対応する。Rのargmaxは現在フレームの保存mapから求める。Wのgateは過去の観測を使い、Wの出力には対称LOESSの未来文脈も入る。LOESSの公称窓は0.35秒。近傍が疎なときは同じ区間の最寄り8点まで用いる。Cのconsensus・turn restorationとGのclip単位のDPもオフライン。保存map自体の生成には共通のT8入力窓がある。 [LOESS仕様](../../../src/utils/geometry/temporal_smoothing.py) · [共通detectorの費用](../run-i2741-meiji-ball-evidence/gpu-resource-summary.json)

## valの結果

Wの共通設定は `wide`（ゲートは画像対角の0.036、FHDで79.3 px）。Gは `loose`（fit 0.006、link 0.018、FHDで各13.2、39.7 px）。Kペアで最大のイベント窓の劣化は、Wで8.47ポイント（bounceのLOCO coverage）、Gで8.97ポイント（netのLOCO coverage）。15条件のval再生で、5つの新方式すべてがC比の推奨基準を下回った。推奨はC。探索は実行commit `2334ae799c57c9827816cf6b54f1d10b41d8c64f` で2026-11-29 08:03:04–08:18:59 UTC。選択commit `223683e058e0ce275a5711032f23e8ca957b154d` は08:20:33 UTC。固定testは08:20:58 UTCに11clip・7条件で起動した。 [条件・規則・入力と予測の照合値](selection.json)

| 条件 | 外部 observed F1 4 / **10** / 20 px (%) | 外部 LOCO failure / coverage (%) | AI目視 F1 4 / **10** / 20 px (%) | AI目視 LOCO failure / coverage (%) |
| --- | ---: | ---: | ---: | ---: |
| R | 19.35 / **53.67** / 63.28 | 72.87 / 43.44 | 14.12 / **40.00** / 49.41 | 81.36 / 29.94 |
| C | 29.33 / **59.33** / 63.81 | 71.22 / 44.89 | 21.86 / **45.34** / 50.20 | 80.23 / 29.38 |
| W1 | 27.64 / **56.24** / 60.68 | 74.22 / 41.06 | 17.96 / **38.37** / 44.08 | 85.88 / 22.60 |
| W8 | 27.72 / **56.19** / 60.69 | 74.26 / 41.14 | 18.78 / **38.37** / 44.08 | 85.88 / 22.60 |
| G1 | 29.39 / **58.34** / 62.16 | 73.08 / 42.04 | 21.67 / **43.33** / 48.33 | 85.31 / 23.73 |
| G8 | 29.43 / **58.46** / 62.34 | 72.93 / 42.33 | 21.67 / **43.33** / 48.33 | 83.05 / 25.99 |
| G8-cont | 29.54 / **58.41** / 62.30 | 72.99 / 42.21 | 21.67 / **43.33** / 48.33 | 83.62 / 25.99 |

- **現行の採否とLOESS**。外部 `observed` 22,747点で、10 px F1はR 53.67%、Cの平滑化前54.41%、後59.33%。Cの採用点でLOESSが1,143点を10 px未満に移し、271点が境界を越えた。R→Cの全体差はF1 ＋5.66ポイント（clip bootstrap 95%区間 ＋4.75〜＋6.27）、LOCO failure −1.64（−2.19〜−1.19）。AI目視177点でもF1 ＋5.34（＋0.39〜＋9.99）。監査では位置を確定した印自体が座標になるため、平滑化で数px動いた同じ球の位置も一致幅に影響を受ける。
- **候補数**。外部 `observed` の一致候補は閾値前54.14%／68.24%（@1／@8）、score 0.5後42.94%／43.32%。W8は全camera-frameで第2位以下を100回選び、外部 `observed` では平滑化後に28点が一致、42点が誤位置だった。W1→W8の新規一致50点・失われた一致47点で、F1差は−0.04ポイント（−0.19〜＋0.10）。G8は第2位以下を112回選び、31点が一致・37点が誤位置。G1→G8は新規一致70点・失われた一致18点、F1差＋0.12ポイント（丸め前の95%下限はわずかに負）、LOCO failure −0.15ポイント（−0.29〜−0.02）。閾値0.5を通る候補だけを使うと、候補数の効果は小さい。
- **時間モデル**。G8はW8よりF1が2.26ポイント高く、LOCO failureが1.32ポイント低い。C→G8は外部でF1 −0.88（−1.49〜−0.33）、failure ＋1.71（＋0.69〜＋2.71）、coverage −2.57ポイント。AI目視でもF1 −2.01、failure ＋2.82ポイントとなり、両区間は0を含む。外部の20 px超の誤観測はCの1,375/12,678点からG8の1,071/11,857点へ減った。同時に固定分母の2D欠測は821点増え、LOCO投影の新規349点に対して喪失933点、failure境界の改善236点に対して悪化625点だった。
- **方向転換遷移**。G8-cont→G8で、外部のF1差は＋0.04、LOCO coverageは＋0.12、failureは−0.06ポイント。shot窓のfailureは87.12%から86.41%へ低下し、net窓は両方75.86%。採用された転向理由のうちshot窓8点、bounce窓2点、net窓1点、away 32点。転向を許す局所効果はある。Cとの比較ではG8のbounce窓F1は53.93%対56.42%、net窓LOCO coverageは31.03%対40.00%。

## valからの条件付き追加判定

- **M**。閾値後に10 px未満の一致候補がある外部 `observed` 点で、G8の平滑化前は533点を欠測化し、62点を誤選択した。第2位以下にしか一致候補がなくG8が失敗した59点のうち、除外cameraの球を使わないLOCO投影に最も近い適格候補が一致したのは45点（22,747点の0.20%）。事前固定のAI目視177点では適格候補があったのに欠測化した2点のうち1点をLOCOが支持した。第2位以下だけで一致するケースは0件。外部参照とLOCOが支持する回復候補はある。現行Cに対する劣化、確認されたケースの少なさ、目視側の支持を踏まえ、Mの追加実行は見送る。
- **Ilin**。Cの外部 `observed` 欠測10,069点のうち、実観測で両端を挟め、両端間が0.20秒以内なのは2,149点。raw誤位置からの欠測は367点（raw欠測1,705、raw一致77）。AI目視では同じ条件を満たす21点のうちraw誤位置は5点。判定対象をこの短いgapと失敗の由来に限り、I0と線形補間を別の診断として比較する根拠がある。実際の補完精度は今後の比較で確認する。
- **Ilearn**。短gapだけを対象にした独立なtrain参照が得られていない。AI目視のラベルはval/testに限定される。線形との差を検証できる学習参照と、補完価値の確認を前提に保留する。

## 比較動画

valの元フレームと提示時刻で同期した4本。各動画は73フレーム、H.264、1720×990。R/C/W8/G8を同時に表示し、実映像の拡大・全体位置、候補順位と採否理由、平滑化前後、外部参照、同じ時刻の全4view三角測量を収録した。動画で色分けした軌道はコート座標のXYとYZ。前18 source frameを描く。 [保存と再生成](repro.sh)

| 動画 | 代表フレーム | 比較 |
| --- | --- | --- |
| `recovery.mp4` | clip_023 cam1 frame 1376 | W8の第2位候補が1.06 pxで一致し、RとCは10 px以上離れる |
| `contact-loss.mp4` | clip_032 cam1 frame 329（shot） | Cは10 px未満で一致、W8は位置を外す |
| `wrong-recovery.mp4` | clip_033 cam1 frame 196 | Cは10 px未満で一致、W8が第2位候補を採用して366.86 px離れる |
| `long-gap.mp4` | clip_023 cam3 frame 141 | G8はソースframe 0–405が連続欠測。外部参照 `observed` は169点 |

保存先の実体はメインcheckout配下の `.worktree-outputs/parent-2741-issue-2833-primary/meiji-ball-selector-comparison/review/`。 `review-manifest.json` に媒体を確認した元フレーム範囲・動画SHA-256・対応する予測manifestを保持する。

## 固定testの結果

2026-11-29 08:33:34 UTCに11clip・7条件の77組の予測と採点が完了した。全条件の設定は選択コミットと一致する。同じ試合を分割したtestの外部 `observed` は19,404 camera-frame、事前固定のAI目視では位置を確定した166点を採点した。 [固定testの実行記録](tables/test-receipt.json)

| 条件 | 外部 observed F1 4 / **10** / 20 px (%) | 外部 LOCO failure / coverage (%) | AI目視 F1 4 / **10** / 20 px (%) | AI目視 LOCO failure / coverage (%) |
| --- | ---: | ---: | ---: | ---: |
| R | 19.37 / **52.80** / 62.43 | 76.11 / 39.94 | 12.93 / **36.21** / 46.55 | 86.14 / 31.33 |
| C | 30.59 / **58.97** / 63.00 | 74.25 / 41.60 | 25.97 / **41.56** / 46.75 | 85.54 / 31.33 |
| W1 | 28.48 / **56.28** / 60.28 | 76.02 / 39.54 | 24.45 / **39.30** / 44.54 | 86.14 / 31.33 |
| W8 | 28.50 / **56.31** / 60.38 | 75.99 / 39.59 | 24.56 / **39.47** / 44.74 | 86.14 / 31.33 |
| G1 | 30.15 / **57.83** / 61.40 | 76.58 / 38.65 | 25.78 / **41.78** / 45.33 | 87.35 / 28.92 |
| G8 | 30.24 / **58.12** / 61.68 | 76.30 / 39.04 | 25.78 / **41.78** / 45.33 | 87.35 / 28.92 |
| G8-cont | 30.22 / **58.04** / 61.62 | 76.38 / 38.92 | 25.78 / **41.78** / 45.33 | 87.35 / 28.92 |

Cを維持するval判定を固定testも支持した。外部 `observed` でR→Cは10 px F1 ＋6.17ポイント（95%区間 ＋5.38〜＋6.91）、LOCO failure −1.86（−2.43〜−1.31）。Cの平滑化前53.41%から平滑化後58.97%へ改善し、採用点の988点が一致幅に入った一方で156点が外れた。C→G8はF1 −0.85（−1.34〜−0.42）、LOCO failure ＋2.05（＋1.44〜＋2.88）、coverage −2.56（−3.91〜−1.55）。AI目視では同じ差がF1 ＋0.22（−3.68〜＋3.74）、LOCO failure ＋1.81（−1.23〜＋6.06）。小さい監査subsetの区間は広く、外部参照と同じF1順位までは確認できない。 [testのpaired bootstrap](tables/test-bootstrap.csv) · [valのpaired bootstrap](tables/val-bootstrap.csv)

| C→G8 | 参照 | 共通投影 | 回復投影 | 喪失投影 | failure→success | success→failure |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val | 外部 observed | 9,279 | 349 | 933 | 236 | 625 |
| val | AI目視 | 43 | 3 | 9 | 2 | 7 |
| test | 外部 observed | 7,271 | 305 | 802 | 145 | 542 |
| test | AI目視 | 45 | 3 | 7 | 1 | 4 |

G8は外部参照との20 px超の観測をCの1,110/10,543点から839/9,866点へ減らした。固定分母で2D欠測は677点増え、全4viewの有効3D率は40.72%から37.88%に下がった。LOCOで投影できた点の中央値・p90・p95はCが15.10・51.85・84.22 px、G8が15.47・55.18・86.66 px。真の接触窓でも、C→G8のLOCO failureはshot 90.68→92.16%、bounce 86.70→88.97%、net 81.61→89.66%。それぞれ外部参照の分母は944・707・87点。 [全視点と4foldの集計](tables/test-loco.csv) · [新規・喪失した観測と投影](tables/test-2d-pairs.json) · [投影の共通・回復・喪失点](tables/test-projection-pairs.csv)

閾値前のtest候補上限は@1 51.83%、@8 65.87%、閾値後は41.75%、41.94%。raw誤位置3,182点のうち37点に閾値後の一致候補が残った。W1→W8は48点を新規に一致させ32点を失い、F1差は＋0.03ポイント。G1→G8は57点の新規と2点の喪失、F1 ＋0.29（＋0.12〜＋0.46）、LOCO failure −0.28（−0.54〜＋0.05）。W8→G8はF1 ＋1.81（＋1.16〜＋2.31）、LOCO failure ＋0.30（−0.41〜＋1.13）で、3D側の優位はsplitで変わった。G8-cont→G8はF1 ＋0.08（−0.01〜＋0.15）、LOCO failure −0.08（−0.17〜−0.01）。明示的な方向転換は小さな改善にとどまる。 [候補上限](tables/test-oracle.csv) · [平滑化前後と選択理由](tables/test-cost-and-traces.json)

固定ruleによるtestの全視点イベント評価はshot 51件、bounce 40件、net接触4件。下表は参照イベントに対する±2 frameのF1。CPU時間は選択と全4view再構成を含み、追加の4fold再構成・イベント算出は個別に記録した。プロセスごとの最大RSSは共有入力の読込も含む。valには既存の人物再構成がある8件、testには9件を使用した。残り5件には共通して球単独のruleを適用した。 [イベントのP/R・時刻誤差とfold別結果](tables/test-rule-events.csv) · [CPU・RAMの詳細](tables/test-cost-and-traces.json)

| 条件 | test rule F1 shot / bounce / net (%) | val CPU 秒/clip · ms/frame · MiB | test CPU 秒/clip · ms/frame · MiB |
| --- | ---: | ---: | ---: |
| R | 5.35 / 48.28 / 28.57 | 1.20 · 1.45 · 525.2 | 0.79 · 1.16 · 554.4 |
| C | 15.87 / 45.28 / 40.00 | 8.51 · 10.29 · 527.1 | 5.37 · 7.84 · 556.2 |
| W1 | 11.17 / 33.96 / 33.33 | 1.64 · 1.99 · 526.5 | 1.35 · 1.97 · 554.4 |
| W8 | 11.17 / 33.96 / 33.33 | 1.68 · 2.04 · 526.3 | 1.30 · 1.89 · 555.1 |
| G1 | 15.12 / 42.31 / 0.00 | 3.41 · 4.12 · 528.6 | 2.71 · 3.95 · 554.6 |
| G8 | 14.86 / 42.31 / 0.00 | 3.45 · 4.17 · 529.0 | 2.72 · 3.97 · 554.7 |
| G8-cont | 15.03 / 36.00 / 0.00 | 3.25 · 3.93 · 541.9 | 2.49 · 3.64 · 554.9 |

Ryzen 7 9700XのWSL2で実行し、local jobの経過時間はval探索974.26秒、固定test768.64秒。追加GPU時間は0秒。testの既存利用や外部参照の位置ずれ、印から座標を採るAI目視監査の性質は共通入力の記録に従う。clip bootstrapの範囲は同一収録の11clip。 [検出証拠・参照来歴](../run-i2741-meiji-ball-evidence/README.md)

固定testでKを1から8に増やしたときの候補上限の差は、閾値前の約14ポイントから、全方式に共通のscore閾値0.5の適用後は0.19ポイントに縮み、候補再選択で回復できる余地はほぼ消えた。今後は今回の共通閾値での結果を基準に、検出器側の改善やscoreを考慮した候補比較を通じて、閾値の扱いを別実験で検討する。 [固定testの候補上限](tables/test-oracle.csv)

## 集計ファイル

- 観測選択、平滑化前後、誤棄却・改悪、gross error、イベント窓。 [val 10 px](tables/val-2d.csv) · [test 10 px](tables/test-2d.csv) · [val 4・20 px](tables/val-2d-sensitivity.csv) · [test 4・20 px](tables/test-2d-sensitivity.csv)
- 候補上限、4fold LOCO、ruleイベント、共通・回復・喪失点。 [val候補](tables/val-oracle.csv) · [val LOCO](tables/val-loco.csv) · [valイベント](tables/val-rule-events.csv) · [val 2D対比較](tables/val-2d-pairs.json) · [val投影対比較](tables/val-projection-pairs.csv)
- 選択規則、15設定のval集計、条件付き追加の根拠。 [選択記録](selection.json) · [val探索](tables/val-search-summary.json) · [条件付き追加](tables/val-conditional-additions.json)
- 実行時刻・予測・動画の照合値、CPU/RAMと選択診断。 [test実行記録](tables/test-receipt.json) · [動画manifest](tables/review-manifest.json) · [valコスト](tables/val-cost-and-traces.json) · [testコスト](tables/test-cost-and-traces.json)
