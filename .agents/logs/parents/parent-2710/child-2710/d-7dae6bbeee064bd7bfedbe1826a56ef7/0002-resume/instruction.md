# #2710 weather担当 ターン2: 32視点QAと生成shardの共通基盤をCPUで実装する

あなたの設計 `tmp/i2710-weather-design.md` を受け取りました。親の判断: 公式コード(WeatherEdit/Let it Snow![local path])の取得・ビルド・改変は、人間へのライセンス質問とW2(霧のVideo-SDS欠落)の範囲質問の回答まで**引き続き禁止**。GPUも使わない。その間に、4手法すべてが使うtennis-lab側の部品をCPUで実装する。

## 土台
- 統合担当(primary)のPR #3188 (branch `codex/parent-2710-issue-2710-primary`, HEAD `b78fc49a4e5d56ab64cd320b1fbd7d4c248c037a`) が、視点・編集ID・天候/太陽割当を凍結し、W/S条件のJPEG公開器 `knowledge/runs/run-court-weather-sun-foundation/publish.py`(入力: `--edited-jpegs` ディレクトリと `--provenance` JSON)を用意済み。まずこのHEADを自分のbranchへ取り込む(merge可)。primaryのファイルとsrc/、tests/は**変更しない**。
- 凍結入力(読み取り専用): `[local path]`。`view-manifest.json` の `samples.calibration`(QA用32視点、1軌道)、`samples.train[].edit`、各rowの `a0_jpeg`(store・row・sha256)と `target_projection`(v3のKP14と可視性)を使う。
- 別担当(sun)が並行して `knowledge/runs/run-court-weather-sun-scene/` にB00のCOLMAP exportと共通の光・表示変換を作る。そこには触れない。

## 作るもの(置き場所: `knowledge/runs/run-court-weather-sun-generation/`。run同梱の実験コードで、src/は変更しない)
1. **32視点QAの基準固定** (`qa_anchors.py`): calibration 32視点のA0 JPEGについて、設計と同じ物理ID(baseline×doubles/singles sideline、service line×singles sideline、service T)の交点のうち、画面内で可視なものを選ぶ。v3投影を初期値に、A0画像上で線の両縁を局所窓で当てはめて中心線交点を求める。失敗した点は欠測理由付きで残す。ROI(両コート面、線の近傍帯、空、フェンス・ポスト候補)をmaskとして固定する。出力は `qa-anchors.json`(A0 JPEGハッシュ、view-manifestハッシュ、点・ROI・理由)。ROIのうち自動で決められないもの(フェンス・ポストなど)は、候補と「人が確認すべき」フラグを残す(推測で確定しない)。
2. **QA計測器** (`qa_metrics.py`): 同じ32視点の方式出力(JPEGまたはlinear EXR)とA0を比べる。長辺512へ写像した後の交点変位 `||q_vendor-q_A0||` のp50/p95/maxと欠測数、finite・黒穴・クリップ率、線とコート面の輝度コントラスト、指定パッチの輝度中央値とΔE00を出す。閾値は引数(事前案はp95 ≤2 px)で、判定と生の数値の両方をJSONへ書く。
3. **生成shard runner** (`shards.py`): 方式名・条件・編集ID一覧(view-manifestから)・shardサイズ(64〜128)・vendor CLIコマンドを受け、shardごとにschema付きJSON要求(ID、K、N座標のカメラ、weather/sun条件、出力dir)を書いて、subprocessでvendor CLIを呼ぶ。出力ごとにID・959x539・JPEG妥当性・finiteを検査し、一時領域から原子的にshardを確定し、receipt(入力ハッシュ、checkpoint/設定ハッシュ、経過時間、ピークVRAMの申告値)を残す。失敗はbase_sample_id・方式・条件・checkpoint・試行・エラーを記録し、**同じIDでのみ**再試行する。再開時は確定済みshardを再利用する。最後に、publish.pyが受け取る `--edited-jpegs` と `--provenance` を組み立てる。フォールバック(未編集のコピー、失敗IDの穴埋め)は禁止。
4. **天候の合成** (`composite.py`): 設計(b)の `I = P_w + T_w·I_NHT`(粒子層のpremultiplied RGBと透過率、遮蔽proxyのdepthで粒子を隠す)を純関数として実装する。NHTのRGBがlinear lightではない点(`src/synthetic_data_generation/rendering/nht/README.md`)を踏まえ、どの色空間で合成するかを明示して引数化する。弱/中の強度は後で校正するので、定義(schema)と既定値の `pending` を置くだけにする。

## テスト(run dir内の `test_*.py`、各数秒以内)
- 交点: 合成画像に既知の線を描き、既知量だけずらした「vendor出力」で変位p50/p95/maxを期待どおりに測れる。欠測が理由付きで数えられる。
- shard runner: 公式コードの代わりの偽CLIで、正常完了・k個目のshardでの失敗→再開(成功済みshardを再実行しない)・サイズ違い・壊れたJPEG・ID漏れ・余分なID・未編集(A0とバイト一致)をそれぞれ検出し、終了コードが伝わる。組み立てた出力をprimaryの `publish.py` に通して受理されること(小さなfixtureで。実データ1,024件は不要)。
- 合成: T_w=1・P_w=0で元画像と一致、遮蔽proxyより奥の粒子が消える、色空間変換が1回だけ。
- 実データ: calibration 32視点で `qa_anchors.py` を実行し、視点ごとの採用交点数・欠測理由を報告する。

## 返すもの
- `.venv/bin/python` でテストを実行し、pre-commitを通してcommit。branchをpushし、**base=`codex/parent-2710-issue-2710-primary` のdraft PR**を作る(本文は日本語、`Refs #2710, #3188`)。
- 最終メッセージに draft PR番号・完全HEAD・テスト結果・32視点の交点採用数の要約を書き、`PARENT_RESULT` は `state: "done"`。
