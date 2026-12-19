# CPT・SFT・RLの学習戦略と評価

[調査の概要](README.md) · [表1　研究別比較](#研究別比較) · [表2　判断の規則](#判断の規則) · [表3　Pass@k](#passkの数値) · [6指標の由来](#指標の由来) · [テニス実測](#テニス実測) · [根拠箇所](#根拠箇所)

- **CPT/DAPT** は、競技用語・規則・観測条件の知識を学ばせる候補。映像と説明を合わせた継続学習にはサッカーで直接の比較があり、動画SFTの前に置くとQAが伸びた一方、継続学習単独ではQAが低下した。テニスの接触認識への転移は未検証。
- **SFT** は、動画指示、出力形式、根拠時刻、合成QAを教える候補。データ混合の効果は評価項目によって異なる。CoTは多段のQAに効く場合があり、時刻定位では直接出力の方が良い比較もある。
- **RL** は、正誤・部分点・時刻を検証できる課題で有力。Video-R1ではcold startが有利、Time-R1では7Bの直接RLも有効だった。時刻の精度が伸びても、その時刻の映像に依存して答えるようになるとは限らない。
- **Pass@k** では、RL後に小さい $k$ で勝ち、大きい $k$ で負ける例と、両方で勝つ例を原文表で確認した。結果は課題・RL手法・チェックポイント・採点器・出力上限に依存する。
- **開始点**について、SFT後のPass@64がRL後のPass@1の順位を予測した直接証拠は数学にある。Pass@64−Pass@1、Cover@τ、両エントロピー、ゼロ分散率を合わせた動画での予測は未検証。ゼロ分散率が直接示すのは、指定した報酬と群サイズでGRPOの群内学習信号が消える頻度。
- **テニスへの推論**として、同じ映像・採点・生成予算で未調整とSFT済みの候補を比較し、正誤と構文、時刻と映像根拠、単発精度と複数試行での到達を別々に測る。報酬の許容幅は注釈の再現性から決める。

## 研究別比較

**表1　研究別の証拠（30件、出典確認）**

既存資料の略記は、Aが [軸A](../tennis-vlm-cpt/axis-a-domain-adaptation-review.md)、Eが [軸E](../tennis-vlm-cpt/axis-e-dapt-scale-review.md)、RLカードが [読書ライブラリ](../../reading_library/papers) を指す。既存行の主張欄には、今回の実験判断に関係する差分を記した。既存レビューと共通の結果はリンク先で参照できる。証拠欄の数値は原文表から採った。

| 研究(年・会議/arXiv版) | 段階（CPT/DAPT・SFT・RL・評価法） | モダリティ（テキスト/画像/動画） | 設定（基盤モデル・データ・規模） | 主張（原文の要旨） | 証拠（数値と表・図番号） | 適用条件・限界 | 確認状態 | 一次資料URL |
|---|---|---|---|---|---|---|---|---|
| 01 Don’t Stop Pretraining（ACL 2020） | CPT/DAPT | テキスト | RoBERTa、4領域、英語分類 | 既存: [軸A#dont-stop-pretraining](../tennis-vlm-cpt/axis-a-domain-adaptation-review.md#dont-stop-pretraining)。差分は領域文書とタスクに近い未ラベル文書の併用を候補にできること | 表5 SciERC macro-F1のDAPT／TAPT／併用比較は軸A | 領域外TAPTでは悪化例。映像認識・事実の保持は未測定 | 本文・表確認 | [ACL本文](https://aclanthology.org/2020.acl-main.740.pdf) |
| 02 PIT（ACL 2024、2402.12847v2） | CPT/DAPT・SFT | テキスト | Llama-2 7B／70B、Wiki2023の映画記事 | 既存: [軸A#pit](../tennis-vlm-cpt/axis-a-domain-adaptation-review.md#pit)。差分はSFT→CPTも比較順序に入れる根拠 | 表1 7BのEMと学習順の比較は軸A | 学習時に読んだ文書の未見質問。別出典・映像への転移は未測定 | 本文・表確認 | [原文v2](https://arxiv.org/html/2402.12847v2#S4) |
| 03 Ibrahim et al.（TMLR 2024、2403.08763v2） | CPT/DAPT | テキスト | 405M／10B、PileからSlimPajama・ドイツ語コーパスへ | 既存: [軸A#lr-replay](../tennis-vlm-cpt/axis-a-domain-adaptation-review.md#lr-replay)。差分は保持と適応を個別に測ってreplay量・学習率を選ぶ根拠 | §5–6の学習曲線。旧領域lossの改善と高replay比での新領域適応の悪化 | 大規模テキスト継続学習。テニスVLMの最適比は未測定 | 本文・図確認 | [原文v2](https://arxiv.org/html/2403.08763v2) |
| 04 Beyond Captions（2026、2606.01049v3） | CPT/DAPT・SFT | 画像・テキスト | Qwen3.5-4B-Base、医療論文の図・キャプション・本文 | 既存: [軸A#beyond-captions](../tennis-vlm-cpt/axis-a-domain-adaptation-review.md#beyond-captions)。差分は同一SFTを後段に置き、図と本文の対応付けの価値を比較する設計 | 既存資料の参照先は§4・表1。数値は今回未転記 | 医療画像。スポーツ動画への効果は未検証 | v3の書誌と表1の比較設計を索引で照合。本文の直接取得はできず | [arXiv v3](https://arxiv.org/abs/2606.01049v3) |
| 05 Domain Adaptation of VLM for Soccer Video Understanding（CVPRW 2025、2505.13860v2） | CPT/DAPT・SFT | 動画・テキスト | LLaVA-NeXT-Video、SoccerNet／WyScout、短窓、LoRA | クリップ→説明の継続学習と合成QAによる指示学習の併用が有効 | 表3 QA相対スコアは初期58.57、説明学習のみ54.85、指示学習のみ79.09、併用85.80 | 相対スコアは判定モデルによる評価。説明学習の効果には合成教師の影響を含む | 本文・表確認 | [原文v2](https://arxiv.org/html/2505.13860v2) |
| 06 MMProLong（2026、2605.13831v1） | CPT/DAPT | 画像・テキスト、動画評価 | Qwen2.5-VL-7B、長文書中心、5B tokenの継続学習 | 長文書での長文脈適応が、動画専用学習データなしでも長動画ベンチへ転移 | 表19 Video-MME 65.1→67.78、MLVU 70.2→73.55 | 長文脈への転移。短窓の打球・接触の視覚認識への効果は未測定 | v1本文・表確認。v2表未取得 | [原文v1](https://arxiv.org/html/2605.13831v1) |
| 07 VFA（ACL 2026） | SFT | テキスト、画像評価 | 4B–8BのVLM、多言語テキスト指示10万件 | 既存: [軸A#vfa](../tennis-vlm-cpt/axis-a-domain-adaptation-review.md#vfa)。差分は保持を総合平均と知覚評価の両方で判定する根拠 | 表2 Qwen2.5-VL-7Bの多言語画像平均は軸A | テキスト指示SFT。自然文CPTや動画への効果は未測定 | 本文・表確認 | [ACL本文](https://aclanthology.org/2026.acl-long.407.pdf) |
| 08 MLAN（ACL KnowFM Workshop 2025） | SFT | 画像・テキスト | 画像整合済みLlama 3B／8B、18.6万指示例 | 既存: [軸A#mlan](../tennis-vlm-cpt/axis-a-domain-adaptation-review.md#mlan)。差分は画像・テキスト混合比の比較で、件数と処理tokenの両方を記録する根拠 | 表1 テキスト比率別の画像平均は軸A | 固定例数でも処理tokenが異なる。動画での最適比は未測定 | 本文・表確認 | [ACL本文](https://aclanthology.org/2025.knowllm-1.6.pdf) |
| 09 Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?（EMNLP 2024） | SFT | テキスト | PaLM 2、closed-book QA、既知・未知例を操作 | 既存: [軸E#動画での知識利用と能力保持](../tennis-vlm-cpt/axis-e-dapt-scale-review.md#動画での知識利用と能力保持)。差分は合成QAの事実性と早期停止を別々に点検する根拠 | §4・図1の学習経過、表1の既知・未知例の係数 | 学習前に未知だった事実を教える設定。映像と正しい根拠を同時に与えるSFTへの転移は未測定 | 本文・表確認 | [ACL本文](https://aclanthology.org/2024.emnlp-main.444.pdf) |
| 10 LLaVA-Video（2024、2410.02713v3） | SFT | 動画・画像・テキスト | 7B、LLaVA-Video-178K、合成説明・自由回答・選択QA | 合成動画指示が複数のQAを改善。既存QAや画像例の追加効果は評価先による | 表3 LLaVA-Hound→合成動画追加でNExT-QA 64.4→80.1、VideoMME 54.1→63.2。QA追加後のVideoMMEは61.9、画像も追加した行は63.4 | 同じ画像を見ているか、時間順序を使ったかは精度だけでは判定できない | 本文・表確認 | [原文v3](https://arxiv.org/html/2410.02713v3#S4.SS2) |
| 11 Continual Video-MLLM Adaptation over Evolving Domains（2026、2607.18716v1） | SFT | 動画 | InternVideo2.5-8B等、10領域のVideoQA、凍結backbone＋領域別アダプター | 領域別に更新を隔離し、推論時に入力からルーティングすると逐次適応時の保持を改善 | 表1 10領域の平均精度はSeq-FT 61.63、DAER 67.59 | 保持は同表のBWFも参照。単一アダプターでの自然文CPTとは更新方式が異なる | 本文・表確認 | [原文v1](https://arxiv.org/html/2607.18716v1) |
| 12 DeepSeekMath（2024、2402.03300v3） | CPT/DAPT・SFT・RL | テキスト | DeepSeek-Coder由来7B、数学CPT→指示調整→GRPO | GRPOは学習済みcriticの代わりに同一問の応答群から相対的な利得を計算。SFT後に数学精度が伸びた | 表5 Instruct→RLのCoT条件でMATH 46.8→51.7%、GSM8K 82.9→88.2% | 数学の段階比較。三段階それぞれの寄与を直交比較した設定ではない | 本文・表確認 | [原文v3](https://arxiv.org/html/2402.03300v3) |
| 13 DeepSeek-R1（Nature 2025、2501.12948v2） | SFT・RL | テキスト | DeepSeek-V3-Base、R1-Zeroとcold startを含む多段のR1 | RLのみでも数学成績は高い。cold startと後段の混合SFT・RLは、指示追従と汎用応答を整える役割を持つ | 表3 Zero／Dev1／最終R1でAIME24 pass@1 77.9／59.0／79.8、IF-Eval 46.6／71.7／83.3 | Zeroと最終R1では複数工程が異なる。Dev1時点では数学が低下 | 本文・表確認 | [原文v2](https://arxiv.org/html/2501.12948v2) |
| 14 DAPO（2025、2503.14476v2） | RL | テキスト | Qwen2.5-32B-Base、整数回答の数学、GRPO改良 | 全正解・全不正解群を動的に除外。clipの上側緩和、token単位損失、長すぎる応答の処理も組み合わせる | 表1 AIME24 avg@32はnaive GRPO 30、Dynamic Sampling追加直前42、追加後50 | 累積アブレーション。avg@32は32試行の平均精度で、pass@32とは定義が異なる | 本文・表確認 | [原文v2](https://arxiv.org/html/2503.14476v2#S4) |
| 15 Video-R1（2025、2503.21776v4） | SFT・RL | 動画・画像 | Qwen2.5-VL-7B、CoT-165K、RL-260K、画像と動画を混合 | CoT cold start、画像混合、時系列順の利得を使うT-GRPOが同じ実験で寄与 | 表2 VSI-BenchはRLのみ31.8、画像なし32.3、通常GRPOへの置換（wo-temporal）32.7、全構成34.6。すべて16フレーム | 順序シャッフルに対する利得は時間依存の代理指標。長さ報酬は付録A.2の図による比較 | 本文・表確認 | [原文v4](https://arxiv.org/html/2503.21776v4#S4.SS3) |
| 16 VideoChat-R1（2025、2504.06958v5） | SFT・RL | 動画 | Qwen2.5-VL-7B中心、18K規模の複数視空間・時系列タスク | タスク別のIoU・分類正誤等を用いた混合GRPOで時刻定位と追跡を改善。CoTの効果はタスクによる | 表1 Charades-STA mIoUは初期29.0、単一タスクSFT 46.3、混合GRPO 60.8、thinking版59.9 | 表1の主要比較は方式とタスク混合が同時に変わる。学習は短動画中心 | 本文・表確認 | [原文v5](https://arxiv.org/html/2504.06958v5) |
| 17 Time-R1／TimeZero（NeurIPS 2025、2503.13377v3） | SFT・RL | 動画 | Qwen2.5-VL-7B中心、2.5K例、区間定位。TimeZeroは同論文v1 | 7Bでは直接RL、3Bでは時刻付きCoTのcold startも採用。報酬はtIoU＋形式 | 表2 TVGBench R1@0.7はtIoU追加のみで13.2→12.9、tIoU＋複数epochで16.4。全構成は16.4 | 区間の重なりで採点。打球のような瞬間イベントへの許容幅は別途必要 | 本文・表・改版履歴確認 | [原文v3](https://arxiv.org/html/2503.13377v3) · [TimeZero v1](https://arxiv.org/abs/2503.13377v1) |
| 18 DeepVideo-R1（2025、2506.07464v5） | RL | 動画 | Qwen2.5-VL-3B、Reg-GRPO、難易度に応じてヒントや映像を調整 | 報酬同値で利得が消える問題に対し、易問・難問の入力を調整して報酬差を得る | 表2 初期→最終でVideo-MMMU 36.1→40.7、Video-MME 54.4→51.1 | 方法全体の比較。報酬差が増えても汎用動画精度が改善するとは限らない | PDF本文・表確認 | [PDF v5](https://arxiv.org/pdf/2506.07464v5) |
| 19 SVQA-R1（2025、2506.01371v1） | RL | 画像 | Qwen2.5-VL-3B、単眼画像空間QA、VQASynth由来 | 視点の整合性を報酬へ取り入れた空間推論。数値の許容幅を定義して評価 | 表2 Q-Spatial++成功率は初期・直接出力48.51%、SpaceThinker SFT 27.72%、SVQA-R1 58.42% | 静止画と比率ベースの許容幅。複視点動画への外挿は未検証。変換後の学習例数は本文に確定値なし | 本文・表確認 | [原文v1](https://arxiv.org/html/2506.01371v1) |
| 20 Accuracy Is Not Evidence（2026、2611.30320v1） | SFT・RL・評価法 | 動画 | Qwen2.5-VL-7B-Instruct、Charades-STA、根拠フレームと対照フレームの介入 | 定位精度と映像根拠への依存を独立に測定。精度向けの学習だけでは後者が伸びないことがある | 表1 16フレーム、IoU-GRPOでR@0.5が+13.6 pt、起点と学習後の両方で正しく定位した共通例での根拠依存の変化は0.00 nats/token［−0.03, 0.04］ | 介入は区間定位向け。一部の監査はテスト集合の部分標本 | 本文・表確認 | [原文v1](https://arxiv.org/html/2611.30320v1) |
| 21 Yue et al.（NeurIPS 2025、2504.13837v5） | RL・評価法 | テキスト・画像 | Qwen、Llama等、数学・コード・画像数学、複数RL法 | 既存: [RLカード](../../reading_library/papers/paper-2025-does-rl-incentivize-reasoning.md)。差分は同じ論文の表にも、設定によって大きい $k$ で伸びる例があること | 表3 GRPOのOmni-MATH-Test pass@1/256は10.2/69.1→25.1/68.3。MATH500は34.5/96.2→74.4/97.2 | 有限試行、共通プロンプト、採点器、出力上限下の結果。§4.5で温度とエントロピーも比較 | 本文・表確認 | [原文v5](https://arxiv.org/html/2504.13837v5) |
| 22 ProRL（2025、2505.24864v1） | RL | テキスト | DeepSeek-R1-Distill-Qwen-1.5B、136K問、長期RL、KL参照を更新 | 既存: [RLカード](../../reading_library/papers/paper-2025-prorl.md)。差分は開始時のpass@128が低い課題で改善が大きい一方、課題ごとに低下・飽和・改善継続があること | 表3 OOD Reasoning Gymのboxnet pass@1 0.00→7.91。大きい $k$ の比較は§4・図3–5 | 蒸留済み起点。長期化、データ混合、参照リセットの寄与は分離されていない | 本文・表・図確認 | [原文v1](https://arxiv.org/html/2505.24864v1#S4) |
| 23 The Invisible Leash（2025公開、2507.14843v5） | RL・評価法 | テキスト・画像 | ProRL等の公開ペア、数学・コード・画像。エントロピー比較は主に数学 | 既存: [RLカード](../../reading_library/papers/paper-2025-invisible-leash.md)。差分は回答entropyとtoken entropyが逆方向に動き、到達問の増減も別に追う必要があること | 表1 ProRL-1.5B-v1集計でRL後のみ36問、起点のみ163問。表13 同系統でtoken 0.44→0.52、回答1.30→0.66 nats | 同一問・規定試行数で観測した出入り。起点スクリーニングの予測研究は別途必要 | v5本文・表確認 | [原文v5](https://arxiv.org/html/2507.14843v5) |
| 24 Quagmires in SFT-RL Post-Training（ICLR 2026、2510.01624v1） | SFT・RL・評価法 | テキスト | Llama3-8B-Instruct、Mistral-NeMo-12B-Instruct、Qwen3-4B、数学SFT設定を変更 | 既存: [RLカード](../../reading_library/papers/paper-2026-sft-rl-quagmires.md)。差分はPass@64が予測した対象が、候補SFTモデルの**RL後Pass@1の順位**であること | 表1 SpearmanはSFT Pass@1→Pass@64の比較でLlama 0.75→0.95、Mistral 0.78→0.92。表2ではMistralのSFT検証lossの方が高い $R^2$ | 数学、同一レシピ内の比較。Pass@64−Pass@1や、動画での伸び幅・上限は未検証 | 本文・表確認 | [原文v1](https://arxiv.org/html/2510.01624v1#S4) |
| 25 Beyond Pass@k（2025、2510.08325v2） | 評価法・RL | テキスト | Qwen2.5-7B-Instruct、OMEGA／Reasoning Gym | 既存: [RLカード](../../reading_library/papers/paper-2025-beyond-pass-k.md)。差分はCover@τを開始点の補助診断に使う場合も、閾値ごとの意味を明示すること | 表1 Reasoning GymのIntermediate IntegrationでGRPO／PPO-GAEはPass@1が59.66／57.94、Cover@0.8が48.67／55.67 | 事後の信頼性評価。事前CoverによるRL後の順位・利得の予測は未検証 | 本文・表確認 | [原文v2](https://arxiv.org/html/2510.08325v2) |
| 26 Pass@K Policy Optimization（NeurIPS 2025、2505.15201v5） | RL | テキスト | Gemma2-9B、Llama3.1-8Bほか、数学 | $k$ 回の集合で最大報酬を得る目的を直接最適化。単発と複数試行の性能に交換がある | 表1 Gemma2-9Bで $k_{\rm opt}=1$→8はpass@1 22.24→20.69、pass@16 42.59→48.37 | 両方ともRL後。実用上複数試行を使うには回答選択器が必要 | 本文・表確認 | [原文v5](https://arxiv.org/html/2505.15201v5) |
| 27 The Best of N Worlds（2025、2510.23393v1） | RL | テキスト | Qwen2.5-Coder-7B-Instruct、コード実行テスト | 通過テスト割合の部分報酬は通常GRPOの単発成績を改善。off-policy BoNは大きい $k$ も改善 | 表1 CodeContests（全テスト通過で採点）の初期／部分報酬GRPOはpass@1 .211／.257、pass@128 .541／.516。表5 off-policy BoNは.248／.553 | 部分報酬とmax@kの効果は手法・採点器に依存。評価のpass@kは全テスト通過 | 本文・表確認 | [原文v1](https://arxiv.org/html/2510.23393v1) |
| 28 Depth-Breadth Synergy／DARS（ICML 2026、2508.13755v8） | RL | テキスト | Qwen2.5-Math-1.5B／7B、OpenR1-45K | 難問へ追加rolloutを割り当て、訓練問題の幅も広げる。単純な一律増量の効果は限定的 | 表3 1.5BのAIME24 pass@128はRLVR基準56.7、DARS-HW 60.0、DARS-HW-Breadth 66.7 | 比較対象もRL後。数学で選んだ最良checkpointの比較 | 本文・表確認 | [原文v8](https://arxiv.org/html/2508.13755v8#S4) · [ICML版](https://proceedings.mlr.press/v306/yang26s.html) |
| 29 When Pass@k Crossovers Are Real（2026、2609.22547v3） | SFT・RL・評価法 | テキスト | 公開RLVRペア、32K上限の新規数学問、同一起点の制御比較 | 交差判定には同一問でのペア差、同時信頼帯、出力上限の比較が必要。初期正答率だけでは問ごとのRL後を決められない | 表1 DeepScaleR-1.5BのRL−起点差は $k=1$ で+.076、128で−.020、初回劣後区間[11,61]。同条件の7B 2組は交差を認定できず | 特定の数学問題集合。実測深度より先への外挿は不確か | 本文・表確認 | [原文v3](https://arxiv.org/html/2609.22547v3) |
| 30 Understanding Diversity Collapse in RLVR via the Lens of Overtraining（2026、2606.15455v1） | RL | テキスト | Qwen2.5-Math-7B、MATH訓練集合、Bayesian Boundary Gating（BBG） | 難問側を重視するゲートと符号付き報酬で、通常GRPOと異なり全不正解群も更新に使える | 表1 MATH500 pass@1/256、起点64.5/96.2、GRPO 77.5/93.0、BBG 75.6/96.6 | 符号付き更新込みの結果。通常GRPOの全不正解群を再投入するだけでは同じ信号は出ない | 本文・表確認 | [原文v1](https://arxiv.org/html/2606.15455v1) |

## 判断の規則

**表2　実験の選び方（推論）**

この表の規則はテニスへの適用案。証拠の強さは元研究が支持する範囲を示す。テニスの採否閾値は未検証。 数字は表1の行番号を指す。

| 規則 | 支持する出典 | 反する・条件を付ける出典 | 証拠の強さ（複数の独立研究 / 単一研究 / 推論） |
|---|---|---|---|
| **領域知識が不足**し、正しい短い根拠を入力すると改善する場合はCPT候補。学習事実を問うQA、独立出典のQA、同じ知識を使う動画QAで転移を測る | 01・02。短窓スポーツで映像＋説明を使った直接例は05 | 05では説明学習単独でQA低下。07はテキスト指示だけの適応で画像性能が下がる例 | 複数の独立研究。テニスでの採否は推論 |
| **映像の手掛かりを読めない**場合は、フレーム密度・切り出しを固定した上で、映像＋説明のCPT→SFTと動画SFT単独を比較する。保持は旧データ混合、学習率、更新範囲を振り、汎用動画・日英指示・schemaで監査する | 03・05・08・11 | 06は動画教師なしの長文脈転移例。03のreplay比はテキスト固有。11の保持は領域アダプター方式 | 複数の独立研究。テニスでの更新量は推論 |
| **映像に正しく反応するが、回答・根拠時刻・形式が不安定**ならSFT。合成QAは注釈に結び、直接回答と短い根拠付き回答を同じ例で比較する | 05・10・15 | 09は未知事実のSFTで幻覚が増える例。16では基礎定位のCoTが直接出力を下回る。20は精度と根拠利用が別に動く例 | 複数の独立研究 |
| **検証器が信頼でき、同一問の応答群に良否の差**がある場合はRL候補。形式不良・打ち切り・根拠不足が支配的なら、短いcold-start SFTを比較に入れる | 12・15・16・17 | 13のZero、17の7Bは直接RLでも成立。15のcold start効果を全サイズに転用できない | 複数の独立研究 |
| **開始点を選ぶ**ときは、同一生成条件でPass@1とPass@64を併記。高Pass@64・低Pass@1で正解が根拠付きなら、正解を出す頻度を上げる余地の候補。SFT検証lossも使える場合は並べる | 21・24。Pass@64からRL後の順位を予測した直接証拠は24 | 22の「低い起点ほど大きく改善」は課題間の大きい $k$ での利得。24の予測対象と異なる。25・29は偶然正解・打ち切り・問ごとの差を指摘 | 単一研究。差分による動画での開始点順位付けは推論 |
| **Cover@τで正解頻度を点検**する。選択肢・クラス頻度だけのベースラインと照らしてτを決め、高Pass@64でも低いτに偏る場合は正答例の映像根拠を監査する | 25・21、コード向け推定式の原典は [Chen et al. §2.1](https://arxiv.org/html/2107.03374v2) | 25は起点の予測を検証していない。頻度の偏りやリークがあれば高Coverでも映像根拠を保証しない | 単一研究。テニスでのτと予測利用は推論 |
| **エントロピーは診断に使う**。token entropyは語彙分布の局所的な不確実性、answer entropyは正規化した最終回答の分布の不確実性。高低だけで開始点を順位付けせず、正答率・有効回答率・打ち切りと読む | 14・22・23・28 | 21では温度でentropyを近づけても大きい $k$ の差が残る比較。23ではtoken entropy上昇と回答entropy低下が同居 | 複数の独立研究。汎用的な事前予測力は未検証 |
| **難易度を選別する**ときは、本番と同じ群サイズ・報酬でゼロ分散を測り、全正解・全不正解・部分報酬同値を集計する。[現行GRPOとX4の比較](next-experiments.md#x4-報酬とサンプリングp3)では、同値群を除外する現行設定に対し、除外分を補充する効果を調べる。全不正解問は入力・教師・検証器を点検した上で別条件に再配置する | 12・14・17・18・28 | 少数rolloutで全不正解でも、その問の真の成功率は不明。30は異なる更新則で全不正解群を活用 | 複数の独立研究。テニスでの補充効果は未検証 |
| **報酬の主項**は検証可能な正誤。形式は解析可能性、部分点は検証できるサブタスクの達成に与える。最終評価では厳格正答・形式・部分点を個別に集計する | 13・15・16・27 | 27の部分報酬GRPOはpass@1改善とpass@128低下が同居。13は学習型報酬の悪用を報告 | 複数の独立研究。テニスの配点は推論 |
| **時刻報酬**は区間ならtIoU、接触のような点なら[現行の秒数回答の部分点](next-experiments.md#x4-報酬とサンプリングp3)を対照に許容幅と減衰スケールを比較する。幅は注釈者間差・フレーム間隔に基づけ、広すぎる区間・先頭時刻への偏り・映像なしでも通る回答を監査する | 16・17・19。映像を遮蔽／置換する監査は20 | 17ではtIoU単独追加に悪化例。20ではIoU-GRPOの精度向上が根拠依存の改善に結び付かなかった | 複数の独立研究。点イベントに適した許容幅と減衰スケールは未検証 |
| **長さ報酬**は打ち切りや必要な根拠の欠落が観測されたときにアブレーションする。正答・根拠・打ち切りを長さ別に測る | 14は長すぎる応答の処理、15付録A.2は中程度の推論長を維持する実験 | 16の定位では直接出力が優位な比較。22では応答の延長なしでも改善する局面がある | 複数の独立研究。長さ目標は推論 |
| **複数試行が運用条件**なら、大きい $k$ を狙う学習と検証器での実際の選択成績を両方測る。交差の判定は同一問でペアにし、長さ上限と採点を固定して差の区間を出す | 26・27・28・29・30 | 26ではpass@1低下例。21が区別するように、oracleのPass@kと実際の多数決・選択器の精度は異なる | 複数の独立研究 |

## Pass@kの数値

**表3　発表図用の数値（出典確認）**

すべて原文表の値。`—` はその表の該当セルがない $k$。CodeContests列だけ原文どおり0–1の比率で、残りは%。**図注**　YueはPass@1とPass@256の2測定点だけを示す。CodeContestsを他のパネルと同じ%表記にする場合は100倍する。Pass@256は57.6%対58.7%になる。

| $k$ | Yue Omni-MATH-Test 起点 % | Yue GRPO % | Overtraining MATH500 起点 % | Overtraining GRPO % | Overtraining BBG % | Best of N CodeContests 起点 | Best of N off-policy BoN | 確認状態 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 10.2 | 25.1 | 64.5 | 77.5 | 75.6 | 0.211 | 0.248 | 原文表 |
| 2 | — | — | 76.2 | 81.7 | 81.6 | 0.274 | 0.303 | 原文表 |
| 4 | — | — | 83.8 | 84.6 | 86.3 | 0.326 | 0.348 | 原文表 |
| 8 | — | — | 88.2 | 86.6 | 89.4 | 0.374 | 0.392 | 原文表 |
| 16 | — | — | 90.8 | 88.3 | 91.6 | 0.420 | 0.436 | 原文表 |
| 32 | — | — | 92.6 | 89.7 | 93.4 | 0.463 | 0.479 | 原文表 |
| 64 | — | — | 94.0 | 91.0 | 94.8 | 0.503 | 0.519 | 原文表 |
| 128 | — | — | 95.3 | 92.0 | 95.8 | 0.541 | 0.553 | 原文表 |
| 256 | 69.1 | 68.3 | 96.2 | 93.0 | 96.6 | 0.576 | 0.587 | 原文表 |

- **Yue**は表3のOmni-MATH-Test、起点Qwen2.5-7BとGRPO。本文の図には中間点もあるが、この表の系列は原文表の2点。 [原文v5、付録C.5](https://arxiv.org/html/2504.13837v5#A3.SS5)
- **Overtraining**は表1のMATH500、起点Qwen2.5-Math-7B、GRPO、BBG。原文の採点条件は `exact any-boxed`。 [原文v1、§5](https://arxiv.org/html/2606.15455v1#S5)
- **Best of N**は表5のCodeContests、起点Qwen2.5-Coder-7B-Instructとoff-policy BoNの厳格Pass@k。部分点最大値を集計するmax@kは別表。 [原文v1、付録](https://arxiv.org/html/2510.23393v1#A6)

## 指標の由来

**#4327 の6指標（他の担当の作業中の版）**。参照番号は表1に対応する。ここでの標本から推定したPass@1と、[次回実験](next-experiments.md)の主評価であるGreedy 1出力の正答率は、生成条件を分けて記録する。

- Pass@1は標本単発正答率で、24ではRL後の順位予測の比較基準。
- Pass@64は「64回で一度以上正解」の推定値で、24では数学でのRL後Pass@1の順位に相関した。
- Cover@τは25の「正答確率がτ以上の問の割合」で、安定して解ける範囲を記述する。標本数が64なら経験的な `Cover@(1/64)` とPass@64が一致する。
- Token Entropyは生成時の局所的な不確実性を測る（23の§5・付録）。
- Answer Entropyは正規化した最終回答のカテゴリの経験分布から求める（23の§5・付録）。
- Zero-Variance Rateは12・14・18の群内利得消失に対応する。二値報酬で独立に $G$ 回生成し、真の単発成功率が $p$ なら、全同値になる確率は $p^G+(1-p)^G$。階層報酬では同値の部分点も含むため、本番と同じ採点で測る必要がある。 [既存の6指標仕様](../../../src/tasks/event_vlm/rl_readiness/README.md#指標と不確実性)

**既存のテニス実測。** #4453の単一pilotでは、DB QAはA1完全一致より開始時のPass@64−Pass@1が大きく、ゼロ分散率が低く、実際のPass@1の伸びも大きかった。Cover@0.25とtoken entropyでは伸び幅の順序が逆になり、answer entropyでは両者の差が小さかった。比較は同一checkpointの2タスクで、複数の開始checkpointを順位付けした実験は未検証。 [既存pilotの予測照合](../../nodes/event_vlm/000072-group-i4453-m2-ep03-rl-post-5120.md#rl-前の指標は-rl-の結果を予測できたか)

## テニス実測

A1 は Web 映像と明治1試合の混合、DB QA は明治1試合。いずれも val・単一seed。A1はWebの硬式テニスを元動画単位、明治のソフトテニスを同一試合内のクリップ単位で分割した。[データカード](../../runs/run-i3144-event-vlm-sft-v1/DATA_CARD.md) · [DB QA固定v2](qa-extension.md#既存の12種)

A1の完全一致は848候補、大分類・詳細分類の正答率は解決済み816件（Web 608＋明治208）を分母とする。明治の208件は `oracle_gt` 111件と `upstream_pred` 129件中の解決済み97件。同じ接触が両方に含まれ得る。下表の明治列は、出典別の分母と記録された正答率から一意に定まる正答数を足して再集計した。

| 比較・指標 | A1 全体（詳細、816件） | A1 明治由来（詳細、208件） | DB QA（明治1試合、419問） |
|---|---|---|---|
| [#3696 A1のみ→混合SFT](../../nodes/event_vlm/000048-group-i3696-m2-mixed-sft-vs-baseline.md#比較表)・非思考 Greedy | 66.79→67.03% | 132/208→129/208（63.46→62.02%） | 32.22→62.53% |
| [#4453 思考GRPO前後](../../nodes/event_vlm/000072-group-i4453-m2-ep03-rl-post-5120.md#a1-の内訳)・Greedy | 49.02→65.56% | 92/208→131/208（44.23→62.98%） | 29.12→52.98% |
| #4453 思考GRPO前後・Pass@8 | 84.19→77.21% | 156/208→153/208（75.00→73.56%） | 69.69→81.38% |

混合SFTでA1詳細の正答数はWebで413→418件、明治で132→129件と増減が逆だった。#4453での詳細Pass@8の低下はWeb（87.34→78.45%）で大きい。全体の変化だけから明治での効果は判断できない。

#4327 の6指標を揃えた固定112問のpilotは、A1 64問（Web 43、明治の `oracle_gt` 10・`upstream_pred` 11）とDB QA 48問を使う。全1,267問のGreedy・N=8の結果と区別する。[pilotの測定条件](../../nodes/event_vlm/000059-group-i4370-readiness-pilot.md#工程別の実測) · [出典別件数の記録](../../runs/group-i4370-readiness-pilot/time-estimates.json)。#4327・#4759は他の担当の作業中の版を引用した。

| 範囲 | 測定済み | 未測定・未検証 | 根拠 |
|---|---|---|---|
| #2750系 CPT/DAPT | N自然文77行・M2本文19,536 token。Mは96行・24,025 token、うち合成4,805 token。N/Mとも原資料17群。別の広域本文pilotは399,999候補token、受入0 token | CPT前後の Event VLM精度、汎用能力保持、CPT＋SFTの寄与 | [`run-i3146-tennis-domain-corpus-curation`](../../nodes/event_vlm/000003-run-i3146-tennis-domain-corpus-curation.md#cpt本文の実測) · [`run-i3275-wide-text-pilot`](../../nodes/event_vlm/000006-run-i3275-wide-text-pilot.md) · [既存調査A–E](../tennis-vlm-cpt/README.md#4軸のレビュー) · [#2750まとめ](https://github.com/Motoki0705/tennis-lab/issues/2750#issuecomment-7434383779) |
| #3585 A0→A1、M2非思考 | A1 train 3,349。val 848候補、ラベル確定816件。大分類精度16.91→82.60%、詳細5.51→66.79%、詳細macro-F1 2.94→36.94%。M5未学習・思考toolの同valは大分類46.94%、詳細23.90%、詳細macro-F1 13.32% | #4759の固定入力でのM5再評価、M5の学習効果 | [`group-i3585-m2-a0-a1-val848`](../../nodes/event_vlm/000043-group-i3585-m2-a0-a1-val848.md#全体の厳格採点val-848-件解決済み分母-816-件) · [PR #3596の実機記録とレビュー](https://github.com/Motoki0705/tennis-lab/pull/3596#issuecomment-7448206726) |
| #3696 A1のみ→混合SFT、M2非思考 | epoch-03同士でA1全体の大分類精度82.60→83.58%、詳細macro-F1 36.94→39.47%。DB QAの打球→着弾MAE 0.896→0.037秒。`upstream_pred` 詳細68.04→63.92%。6 checkpoint の A1 Pass@16 は混合epoch-01が詳細86.15%・大分類95.34%で最高 | 更新数630→948、単一seed。QA混合だけの効果は未分離。テキストのみ・フレーム順入替の比較なし | [`group-i3696-m2-mixed-sft-vs-baseline`](../../nodes/event_vlm/000048-group-i3696-m2-mixed-sft-vs-baseline.md#要約と結論) · [`run-i3696-m2-mixed-vs-baseline-dbqa-val419`](../../nodes/event_vlm/000047-run-i3696-m2-mixed-vs-baseline-dbqa-val419.md#要約) · [PR #4021のレビュー](https://github.com/Motoki0705/tennis-lab/pull/4021#issuecomment-7592205911) |
| #4327 RL前の6指標（他の担当の作業中の版） | 固定 A1 64＋DB QA 48問、各N=64、思考あり。**Pass@1 / Pass@64 / Cover@0.50 / 回答entropy / token entropy / 階層報酬zero-var** の順で、未学習M2は **0.38% / 9.82% / 0% / .125 / .382 / 79.13%**、混合ep01は **12.97% / 66.96% / 9.82% / .531 / .427 / 37.39%**、ep02は **23.33% / 74.11% / 19.64% / .632 / .428 / 28.46%**、ep03は **25.96% / 79.46% / 25.00% / .644 / .419 / 25.00%**。同じep03を5120 tokenで測ると **38.67% / 91.96% / 36.61% / .980 / .369 / 13.73%**。entropyはnats | 全1,267問×N=64の6指標は未検証。4モデルの31.46 GPU時間はpilotからの見積もり。旧#4018保存テキストからは token entropy と階層報酬 zero-var を復元できない | [`group-i4370-readiness-pilot`](../../nodes/event_vlm/000059-group-i4370-readiness-pilot.md#固定-pilot-の指標) · [`group-i4452-m2-ep03-rl-pre-5120`](../../nodes/event_vlm/000065-group-i4452-m2-ep03-rl-pre-5120.md#固定-pilot-の出力上限比較) · [`run-i4334-rl-readiness-4018-reanalysis`](../../nodes/event_vlm/000052-run-i4334-rl-readiness-4018-reanalysis.md#保存済み-a1-val) · [PR #4407レビュー](https://github.com/Motoki0705/tennis-lab/pull/4407#issuecomment-7629335778) |
| #4447 / #4453 思考ありGRPO前後 | 5120 tokenの全val。A1全体のGreedyで大分類60.17→80.39%、詳細macro-F1 33.68→37.53%。固定112問pilotの階層報酬zero-varは13.73→52.01% | 別seed・別試合・最終test、6指標からRL改善を予測できるか | [`group-i4453-m2-ep03-rl-post-5120`](../../nodes/event_vlm/000072-group-i4453-m2-ep03-rl-post-5120.md#全件-val-の-rl-前後) · [knowledge summary](../../summary.md#横断的な未解決課題) |

思考ありGRPOの開始点を比較した[#4018](../../nodes/event_vlm/000051-group-i4018-m2-thinking-grpo-controlled.md)では、混合SFT ep01から始めたRun Aと、SFTなしのRun Bを同一の混合 train 5,047件で各1 epoch学習した。思考 Greedy（上限1024 token）の正答率は、A1全体の詳細で54.53%対25.25%、DB QAで47.73%対30.79%と、いずれもRun Aが上回った。

Event VLMの分類実装は、確定参照に対する大分類・詳細分類の精度、支持クラスのmacro-F1、全候補の状態混同行列を出す。形式違反・ラベル違反・棄却を記録する。DB QAは型付き正答率、数値絶対誤差、問種・採用根拠・回答区分別の集計を出す。混合SFTの87.88%という着弾正答率は、固定v2 valで全問 `in` と答えた場合の27/33＝81.82%と併記できる。 [分類の採点仕様](../../../src/tasks/event_vlm/evaluation/README.md#saved-output-and-scoring) · [DB QA採点](../../../src/tasks/event_vlm/db_qa/scoring.py#L90) · [問種別の測定記録](../../nodes/event_vlm/000047-run-i3696-m2-mixed-vs-baseline-dbqa-val419.md#12-質問タイプ別の結果)

## 根拠箇所

| 表1の行 | 根拠箇所 |
|---|---|
| 01–05 | **01** §2–4・表5–6、領域適応と異領域TAPT。**02** §3–5・表1・図5、学習順序と過学習。**03** §5・§6.2、学習率と計算量を揃えたreplay。**04** 既存Aの該当節が示す§4・表1、比較設計のみ索引で照合。**05** §3.2・§5.3・表3、説明の次token学習と指示学習の順序比較。 |
| 06–11 | **06** §7・付録§14.6・表19、長動画への転移。**07** §4・表2–3、直接テキストSFTと差分合成。**08** §2・表1・3・図3、混合比と処理量。**09** §4・図1・表1、事前既知性と学習の進み方。**10** §3.2–3.3・§4.2・表3、生成・フィルタと配合。**11** §3–4・表1、領域別アダプターによる逐次適応。 |
| 12–17 | **12** §4.1・式の群平均／標準偏差、表5。**13** §2.1–2.2・§4・表3、報酬・各段階の比較。**14** §3.1–3.4・§4.2・表1、clip・選別・長さ。**15** §3.1–3.3・§4.3・表2・付録A.2、cold start・時系列・長さ。**16** §3.2–3.3・§4.1–4.2・表1・3–6、報酬・直接出力・混合。**17** §3.2–3.3・§4.1–4.2・表2・図4、tIoU・難易度・SFT比較。 |
| 18–23 | **18** §3.1・§3.3・表2、同値報酬と難易度調整。**19** §3–4.4・式7・表2、視点整合と数値採点。**20** §2–4・表1–2・付録F.2、同程度の映像を遮蔽した対照条件と精度。**21** §2.2・§3–4・付録A.2・C.5・C.8、Pass@k推定・曲線・温度。**22** §2.3.1・§3.4・§4.1–4.4・表3・図3–5、長期化と課題差。**23** v5 §3–5・表1・6・13・付録のentropy算出、正解問の出入りと2種類のentropy。 |
| 24–30 | **24** §3–4・表1–3、候補の順位と性能予測を評価。**25** §4–6・表1・図3、Coverの定義と偶然正解。**26** §3–4・表1–2、学習時 $k$ と評価時 $k$ の区別。**27** §2.1・§4・表1–2・付録表5、二値／部分点、Pass@k／max@k。**28** §3–4・表1–3、rollout配分と難問の勾配。**29** §2–3・§6・表1・4、ペア差・上限・制御比較。**30** §4.2–5・表1、難易度ゲートと均一な失敗群に対する符号付き更新。 |

- **一次資料の版。** Beyond Captionsのv3本文とMMProLongのv2本文は未取得。前者の数値は転記せず、後者は取得できたv1表19に固定した。Time-R1のv3はCharades-STAのR1@0.7について、本文・主表と付録表で値が異なるため、表1では一致を確認したTVGBenchの表2を採った。

- **テニスへの転移。** 本文CPTの必要量、短窓・複視点での知覚保持、複数の開始checkpointを対象にした6指標の予測力、接触時刻の許容幅はいずれも未検証。発表・記事では、数学の順位相関とテニスの単一pilotをそれぞれの条件付き結果として扱える。
