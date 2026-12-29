# 再投影と再描画を用いた単眼テニス映像からの選手の全身動作とボール軌道の同時3次元復元

**[日本語草稿（PDF）](build/main.pdf)** ・ [原稿の入口](main.tex) ・ [研究 #4891](https://github.com/Motoki0705/tennis-lab/issues/4891) ・ [論文 #4892](https://github.com/Motoki0705/tennis-lab/issues/4892)

## 現在の版

2026年12月29日 00:33 JST の[本人設計](https://github.com/Motoki0705/tennis-lab/issues/4891#issuecomment-8155312120)を受けた **E035** の草稿です。[PRMUの募集要項](https://cvim.ipsj.or.jp/index.php?id=cvim249)に合わせて図表と参考文献を含め6頁以内とします。著者・所属は未設定です。投稿用の書式確認と最終結果の反映が残ります。

E033のレシピ比較は中止、E034は本学習前に撤回しました。E029 combを本学習に使う計画も失効しています。LSF 4973は動作確認です。LSF 4974（`20261228T224446Z-4578`）が唯一の本学習であり、5万更新は設定値です。初期計時、検査や過去の評価値を成績欄に入れません。実測は依頼者からの引渡し後に照合します。

| 対象 | 原稿・根拠 |
|---|---|
| 問いと先行研究 | [概要](chapters/01_abstract.tex) ・ [はじめに](chapters/02_introduction.tex) ・ [関連研究](chapters/03_related_work.tex) ・ [参考文献](references.tex) |
| 提案手法 | [第3節](chapters/04_method.tex) ・ [事前登録][reg] ・ [固定設定][cfg] ・ [推論][sampler] ・ [ネットワーク][net] ・ [投影点][geo] |
| 学習 | [時刻と頻度][draw] ・ [損失と勾配][loss] ・ [最適化][optim] ・ [反転][flip] |
| 教師と分割 | [第4節](chapters/05_dataset.tex) ・ [表1](tables/dataset_sources.tex) ・ [教師の読み分け][teachers] |
| 評価 | [第5節](chapters/06_results.tex) ・ [主指標の表](tables/results_match.tex) ・ [推論時の比較](chapters/07_ablation.tex) ・ [結論](chapters/08_conclusion.tex) ・ [生成条件][score] ・ [採点][tables] |

実装の固定コミットは `6e9aca7caf61686bc5386c117f47a33c22270d40` です。旧版と共用する関数のコメントよりも、E035の呼出し元・設定・実際に渡すデータを優先しています。学習側の記録はリポジトリ直下の `outputs/mono_scene_fm/sunday-20261228/training/`、原稿引継ぎは同階層の `recipe/` で管理します。いずれもローカル専用で、組版には不要です。

## 図の読み方

- [図1](figures/rally.tex) は出力形式を示す旧モデルの参考図です。下記に由来を残します。E035の対応する実例を受領した時点で差し替えます。
- [図2](figures/method_overview.tex) はE035の推論です。入力写真は図1と同じラリーの3フレーム（117、121、125）です。校正値は予測の投影と再描画に使います。再描画後に符号化した特徴と元の特徴との差を併用し、直後の1歩だけ独立した交差注意で参照します。[描画の実装][render]と[窓設定][window]に対応します。
- [図3](figures/observation.tex) は学習時にフィードバックを使う組の計算です。初回推定を条件に変換する枝だけで勾配を止め、初回の損失からは勾配を戻します。
- [図4](figures/dataset_pipeline.tex) は多視点による教師作成の模式例です。教師作成時の2D検出や三角測量は図2の単眼推論の入力には含めません。

### 図1の出典

[研究 #4891 の E029](https://github.com/Motoki0705/tennis-lab/blob/f19adf3b22e33ebc774c62c45b49cc0e8fcaebcc/src/tasks/mono_scene_fm/inference/euler.py) の検証例 `match001-v1 / clip_033-cam1` を使いました。テスト映像は使用していません。

- `e029-vjepa-comb` の学習シード42、最終EMA、生成シード0です。学習は `20261224T133419Z-af1c`、評価は `20261225T040303Z-5332` です。E035の推定結果には含めません。
- Drive の `outputs/mono_scene_fm/evaluate/fm-evaluate-group/20261225T040303Z-5332/e029-vjepa-comb/predictions/clip_033-cam1.npz` と固定後処理 `post2-a1024` への入力の SHA-256 はともに `c0f42cfab349fb1b1f89d48277753e8bd3ad4f371013e44c0f1a1cded1ed9b7a` です。図1の出力に使った補正後の予測の SHA-256 は `ce34816fbda71534e36fa0964be7408229a57c91068f13efe84d3afbb8c80163` です。
- 30 Hzの時刻番号は0始まりです。図1は時刻125〜197（元映像のフレーム250〜394）。球の線は全時刻を順につなぎ、奥側で推定Yが最大になる時刻168で色を変え、各区間で3時刻ごとに点を打っています。点の半径は視認のため拡大しています。打球時刻の推定精度を示す図ではありません。点線は球をコート面に下ろした位置と高さの手掛かりです。左の上面図は同じ区間の4人の骨盤のXY座標で、手前の選手を下側に描きました。
- 上段は [GVHMRの図1](https://arxiv.org/pdf/2409.06662#page=1) の表示方法を参考に、元動画の切り出しと各選手の推定姿勢を並べました。番号1〜4はモデルの選手枠に対応し、時刻は順に125、133、169、155です。身体はSMPL-Xの回転・体型・配置倍率の推定値を使い、評価と同じ骨盤基準で配置しました。拡大図の右側は下段の色枠に対応するメッシュを同じ方向から拡大したものです。ラケットはモデルの出力に含みません。
- コートは幅10.97 m、長さ23.77 mで、中央が原点です。カメラ中心は入力の校正から求めたコート座標（−6.565, −18.530, 2.939）m。入力の内部・外部パラメータでコートと球、身体の全頂点を画像平面に投影し、原動画と同じ画素縦横比に戻しています。

### 図4の出典

[研究発表資料V6](https://github.com/Motoki0705/tennis-lab/releases/tag/tennis-scene-presentation-v6) の通常版スライド4の構成と素材を使用しました。`assets/04-pipeline/steps.mp4` のフレーム91（元映像のフレーム250）を6枠に分け、校正図には `calibration.png` を使いました。コート検出だけはV6の区間先頭の静止画です。映像の明るさ、球や線の強調、表示用の身体の簡略化はV6に従います。球はAI注釈、骨格は観測した関節です。「身体の復元と配置」は同じ時刻の4人の多視点疑似教師を描いたものです。右上ではカメラ1の映像と多視点再構成を対にしています。

## 結果の受領後に照合する項目

1. 学習run、終了時刻、実際の更新数、最終checkpointのSHA-256、評価run、教師・画像・2種類の特徴の版と照合値を確認します。学習seedは42、採点は最終EMA 0.999、生成seedは0に固定しています。
2. 表1の学習用174クリップ640視点にだけ反転640例を追加します。試合001の開発11本44視点と、006の全37本111視点を別々に集計し、006は前半23本と追加14本も併記します。練習008と最終testは使いません。球教師の件数は30 Hz・反転前・視点ごとの合計（学習側引継ぎの `experiment.teacher` と [採用版の件数][counts]）です。収録時刻で集計した品質側の件数と区別します。
3. 表2、3は16歩・4歩ごとの再描画で得た未補正値です。入力視点を含む疑似教師に対して、球は直接復元時刻、骨盤・関節は全身有効時刻を使います。視点をクリップ内で平均し、クリップを1万回再抽出した95%区間を添えます。単一seedから学習のばらつきは推定できません。
4. 表4の9条件は同じ重み・入力・初期雑音を使う推論時の比較です。学習アブレーションと解釈しません。処理時間に元動画の復号と最初の特徴抽出を含めず、これらは別途明示します。006は同日・同一設置で選手共有と校正の再利用があります。未知環境や未知選手への汎化を主張しません。
5. 試合別の実測、誤差の大きい例、計算量、限界を反映した後に概要と結論を合わせます。E005とE029は教師を揃えて再採点しても学習条件が違います。前稿の `tables/ablation_*.tex` と `tables/results_web.tex` は履歴用で、このPDFでは読み込みません。`07_ablation.tex` は既存のファイル名を維持し、内容を推論時比較に改めました。

## 再組版

日本語対応TeX Live（LuaLaTeX、LuaTeX-ja、和文フォント、[使用パッケージ](preamble.tex)）とlatexmkを用います。`paper/mono_scene/` で `latexmk` を実行してください。[latexmkrc](latexmkrc) により出力は `build/` にまとまります。最終ログは `build/main.log` です。図は同梱素材とTikZで組版し、モデル、動画、外部データには依存しません。

[reg]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/knowledge/research/4891-qwen4-fm/experiments/E035.md
[cfg]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/src/tasks/mono_scene_fm/configs/e035.json
[sampler]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/src/tasks/mono_scene_fm/selfcorrect/sampler.py
[net]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/src/tasks/mono_scene_fm/selfcorrect/network.py
[geo]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/src/tasks/mono_scene_fm/selfcorrect/geometry.py
[draw]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/src/tasks/mono_scene_fm/selfcorrect/schedule.py
[loss]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/src/tasks/mono_scene_fm/selfcorrect/objective.py
[optim]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/src/tasks/mono_scene_fm/selfcorrect/optimizer.py
[flip]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/src/tasks/mono_scene_fm/redraw/flip.py
[teachers]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/src/tasks/mono_scene_fm/allmatch/teacher.py
[score]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/src/tasks/mono_scene_fm/selfcorrect/score.py
[tables]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/src/tasks/mono_scene_fm/selfcorrect/tables.py
[render]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/src/tasks/mono_scene_fm/redraw/scene.py
[window]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/src/tasks/mono_scene_fm/features/backbones.py

[counts]: https://github.com/Motoki0705/tennis-lab/blob/6e9aca7caf61686bc5386c117f47a33c22270d40/knowledge/research/4891-qwen4-fm/experiments/E034.md#L164-L190
