# スポーツ映像の細粒度認識とテニス VLM（軸 D）

2026-12-02 JST 確認。対象は [#3138](https://github.com/Motoki0705/tennis-lab/issues/3138) と [#2750 §5.3](https://github.com/Motoki0705/tennis-lab/issues/2750)。
[資料候補と競技差](axis-d-source-survey.md)、[設計の採否案](axis-d-proposals.md)をあわせて参照。

接触の時刻、打法、判定に必要な前後関係を個別に評価する。フレーム単位の検出が良好でも、放送と定点カメラでは成績が変わり、複数の属性を同時に判定すると誤りが増える。映像付きの教師では、解説の文体や正解の一致に加え、説明を支える時刻・視点・観測内容も監査できる。 [E2E-Spot](#e2e-spot) · [F3Set](#f3set) · [視点間の転移](#can-event-detectors-leave-the-broadcast-camera) · [TennisVAR](#tennisvar)

## 起点と引用関係

- F³Set は E2E-Spot を精密な時刻検出の先行研究として引用し、F³Set に適応した比較手法にも使う。TennisTV は F³Set の打球注釈から映像 QA を作り、TennisVAR の TRACE も F³Set の打球列を再利用して戦術と根拠打球を加える。少なくともこの三者で同じ元映像が存在しうるため、データセット名の違いで独立性を判定しない。 [F³Set §4・Table 3](https://arxiv.org/html/2504.08222v2) · [TennisTV §3](https://arxiv.org/html/2509.15602v5#S3) · [TennisVAR §3](https://arxiv.org/html/2608.12920v1#S3)
- TennisExpert は F³Set をイベント検出の方式に、MatchTime を映像と解説の先行事例に引用する。TennisVAR は TennisTV と TennisExpert も引用し、前者は VLM のラリー評価、後者は試合の文脈を使う解説生成に位置付ける。TennisVL と外部データの試合単位の重複は未確認。視点間の転移研究は E2E-Spot の公開重みで放送外の条件を調べている。 [TennisExpert §2・§5.1](https://arxiv.org/html/2603.13397v2) · [TennisVAR §2](https://arxiv.org/html/2608.12920v1#S2) · [視点間の転移 §2・§6](https://arxiv.org/html/2610.38042v1)

## 文献・公開実装

### NVIDIA Sports Intelligence Playbooks

- **書誌と査読**　NVIDIA, *Sports Intelligence Playbooks*（2026、企業の技術文書・公開実装）。対応する査読論文・DOI は未確認。 [書誌ノード](../../citation_map/papers/cite-04710b2861b02a2c.md) · [リリース](https://github.com/NVIDIA/sports-intelligence-playbooks/releases) · [テニスの章](https://nvidia.github.io/sports-intelligence-playbooks/latest/multimodal/sports/tennis.html)
- **方法と実験条件**　ポイント映像と構造化した人手注釈から、打法・位置・ルール・解説・音声等の MCQ と自由回答を生成する。モデルカードの公開重みは Nemotron 3 Nano Omni（30B-A3B、言語部の実パラメータ約31B、トークン当たり active 約3B）。映像・音声エンコーダを凍結し、言語部を AdamW、学習率 `5e-5` で更新した BF16 の映像付き SFT。学習は239試合、43,084ポイント、1,312,129例。テストは未知12試合、2,689ポイント、80,872例で、MCQ と LLM 判定の自由回答を評価。 [データ整備](https://nvidia.github.io/sports-intelligence-playbooks/latest/multimodal/data_curation.html) · [モデルカード](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-AI-for-Media-Sports-Tennis)
- **効果と限界**　公開のデータ量比較では21試合・約1,600学習例と238試合・約351,000学習例を比較。未知試合の自由回答は小規模条件で弱く、クリップ境界をずらしたときの変動も大きかった。MCQ は小規模でも90%台前半〜中盤で、大規模では90%台後半。自由回答は LLM 判定で、放送・コート撮影の硬式ポイント映像と英語教師が中心。接触フレーム精度、ソフトテニスへの転移、入力解像度・音声の異なる現行4モデルでの再現は未確認。 [データ量の比較](https://nvidia.github.io/sports-intelligence-playbooks/latest/multimodal/learnings/dataset_size_and_boundary_sensitivity.html) · [評価手順](https://nvidia.github.io/sports-intelligence-playbooks/latest/multimodal/evaluation.html)
- **再現実装と利用条件**　データ生成、NeMo AutoModel／Megatron-Bridge の SFT・LoRA、推論、評価を公開。NVIDIA 作成のコードと公開ドキュメントは Apache-2.0、テニス重みは OpenMDW-1.1。テニス学習映像・注釈は社内データで非公開。同じ学習の再現には元データが必要。 [実装とライセンス](https://github.com/NVIDIA/sports-intelligence-playbooks) · [テニスの章](https://nvidia.github.io/sports-intelligence-playbooks/latest/multimodal/sports/tennis.html)
- **適用案**　同じポイント／接触候補から作った質問・説明は同一 split に置き、観測・規則・音声手掛かりを区別する。分類と自由記述の根拠性は個別に採点し、短窓の境界を少し動かしたときに必要証拠が残るかを点検する。ポイント全体向けの FPS、例数、学習率は接触短窓やテキスト CPT に外挿しない。 [データ整備と分割](https://nvidia.github.io/sports-intelligence-playbooks/latest/multimodal/data_curation.html)

### F3Set

- **書誌と査読**　Liu et al., *F³Set: Towards Analyzing Fast, Frequent, and Fine-grained Events from Videos*（ICLR 2025、査読済み）。 [会議録](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1c8e2cd11daf2d0a8c68663d504a841d-Abstract-Conference.html) · [arXiv:2504.08222v2](https://arxiv.org/abs/2504.08222v2) · [文献ノード](../../Papers/unverified/paper-2025-f3set/paper.md)
- **方法と実験条件**　硬式シングルスの放送114試合から、25–30 FPS の11,584ラリー・42,846打球を注釈。打球時刻に、打者、位置、打法、方向、結果等の属性を付ける。29要素から組み合わせとして1,108のイベント型を定義し、F³ED はフレーム特徴から接触の局在、属性の複数ラベル分類、ラリー内の文脈を学習する。train と val は同じ映像源を含み、test は別映像源。ダブルス等は付録の別データ。 [§3–5・付録 C/D](https://arxiv.org/html/2504.08222v2)
- **効果と限界**　Table 3 のイベント F1 は TSM＋F³ED で高粒度40.3・低粒度68.4、同一 TSM＋E2E-Spot で31.4・60.6。評価は時刻許容と属性一致を含む。GPT-4V の付録は少数の例による予備観察で、VLM の一般的な精度推定は未確認。結果・方向など事後フレームを要する属性もあり、硬式の複合属性と V4 の接触分類の指標は対応しない。 [Table 3・付録 A](https://arxiv.org/html/2504.08222v2)
- **再現実装と利用条件**　注釈ツール、学習・評価コード、データ準備手順が公開。元映像は配布指示にある YouTube 由来で、各映像の学習・再配布許諾は未確認。公開リポジトリのトップレベルとテニスデータ README でコードと注釈の明示ライセンスを確認できなかった。 [著者の実装](https://github.com/F3Set/F3Set) · [テニスのデータ準備](https://github.com/F3Set/F3Set/blob/main/data/f3set-tennis/README.md)
- **適用案**　接触時刻、物理接触の種類、打球技術、後続の判定を体系の別項目に置く。ラベルの対応は V4 で定義し、F³Set の `ground stroke/top spin` や結果属性をそのまま移植しない。評価では上流候補との時刻照合と、正解時刻での詳細分類を別集計する。 [V4 の分類契約](../../runs/run-i2733-meiji-event-labels-v4/README.md)

### E2E-Spot

- **書誌と査読**　Hong et al., *Spotting Temporally Precise, Fine-Grained Events in Video*（ECCV 2022、査読済み）。 [DOI 10.1007/978-3-031-19833-5_3](https://doi.org/10.1007/978-3-031-19833-5_3) · [会議録本文](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136950033.pdf) · [文献ノード](../../Papers/unverified/paper-2022-e2e-spot/paper.md)
- **方法と実験条件**　RegNet-Y と時間方向の特徴シフト（GSM）、GRU でフレーム単位の接触を教師あり検出する。硬式テニスは28試合・3,345ポイント（25/30 FPS）・33,791イベント。サーブ打球、通常打球、バウンドに手前／奥を組み合わせた6クラスで、9試合を test に保持。 [§3–4](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136950033.pdf)
- **効果と限界**　既定構成のテニス mAP@±1フレームは96.1。GSM と GRU を両方除くと60.1、224画素から高さ112画素に下げると88.5（Table 3）。対象は硬式放送映像の時刻検出で、ソフトテニス、ネット接触の内訳、言語生成を評価していない。 [Table 2–3](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136950033.pdf)
- **再現実装と適用案**　BSD-3-Clause の学習・評価コード、設定、データ準備手順を公開。映像の使用権はコードのライセンスと別に確認する。接触点の前後の軌道や準備動作を証拠とする項目を定義し、正解時刻と許容幅を固定して時間解像度の影響を測る。mAP や画素設定を VLM の採用閾値に転用しない。 [著者の実装](https://github.com/jhong93/spot)

### TennisTV

- **書誌と査読**　Bao and Zhang, *TennisTV: Do Multimodal Large Language Models Understand Tennis Rallies?*（2025初出、2026年4月 v5、プレプリント）。査読済み会議録は未確認。 [arXiv:2509.15602v5](https://arxiv.org/abs/2509.15602v5) · [文献ノード](../../Papers/unverified/paper-2025-tennistv/paper.md)
- **方法と実験条件**　F³Set の打球列に追加属性を付け、単一打球とラリーに関する8課題・2,527問を生成し人手確認。17 MLLM を評価し、主に選択式、勝者の課題は真偽式。非公開モデルは1 FPS、公開モデルはモデル別にフレーム数を設定。 [§3–4](https://arxiv.org/html/2509.15602v5)
- **効果と限界**　Table 1 で GPT-4.1 は総合45.1%、Qwen2.5-VL-7B は38.8%、同じ基盤の推論派生 VersaVid-R1 は40.6%。Qwen2.5-VL-7B の抽出比較では総合は32フレームで38.8、64で38.4だが、単一打球側は38.9から39.1に上がり、ラリー側は38.8から37.7に下がる。入力条件が異なるモデル間差、硬式のラリー QA、F³Set 派生という制約があり、32フレームの優位を本Issueの短窓に外挿できない。 [Table 1–2](https://arxiv.org/html/2509.15602v5)
- **再現実装と適用案**　論文の生成・監査手順と設定を参照可能。著者公式の実行コード、QA ファイルの配布・ライセンスは未確認。時間前後関係を問う短窓と、競技規則を問うテキスト評価を分ける。映像入力を隠した比較も設け、教師文のラベル漏洩や言語だけの推測を調べる。 [§3.2・§4](https://arxiv.org/html/2509.15602v5)

### TennisVAR

- **書誌と査読**　Mei et al., *TennisVAR: A Stroke-Evidence-Grounded Multimodal Large Language Model for Tactical Reasoning in Tennis Videos*（2026、プレプリント）。査読済み会議録は未確認。 [arXiv:2608.12920v1](https://arxiv.org/abs/2608.12920v1) · [文献ノード](../../Papers/unverified/paper-2026-tennisvar/paper.md)
- **方法と実験条件**　F³Set 由来の TRACE を構築し、LLM が提案した戦術・QA を人手で確認し、回答を支える打球とフレームを付与。11,189ラリー・41,485打球・11,189 QA、元試合単位で train/val/test を分割。映像・ボール軌道・動きから抽出した打球を関係グラフで処理し、全体フレーム、接触周辺フレーム、イベント表を Qwen3-VL-8B へ渡す。生成器は rank-32 LoRA、5 epoch、学習率 `2e-5`。推論時は予測した打球・根拠を使用。 [§3–5](https://arxiv.org/html/2608.12920v1)
- **効果と限界**　Table 1 の T-F1@8 は73.04、T-IoU@4 は56.19、階層戦術 F1 は70.98。同じ Qwen3-VL-8B の SFT 比較行は49.46、21.06、64.49。Table 2 のイベント抽出部追加で、戦術グラフを使わない video-only 比に T-F1@8 が6.44ポイント改善。硬式ラリーの下流教師あり学習で、打球の配置・軌道など複数の入力が変わる。V4 の時刻許容、単一接触のクラス数、対象モデルとは異なる。 [Table 1–2](https://arxiv.org/html/2608.12920v1)
- **再現実装と適用案**　打球抽出・戦術グラフ・生成のコードを公開。TRACE 注釈、split、学習済み重みは公開準備・検討段階で、放送映像の再配布は第三者権利の制約がある。説明の各主張を根拠の時刻・視点・球または選手に結び、ラベル正誤とは別に照合する設計を参照する。戦術推論モデルの追加は本Issueの要件に含めない。 [公開状況](https://github.com/WhynotGit2025/TennisVAR)

### TennisExpert

- **書誌と査読**　Liu et al., *TennisExpert: Towards Expert-Level Analytical Sports Video Understanding*（2026、プレプリント v2）。査読済み会議録は未確認。 [arXiv:2603.13397v2](https://arxiv.org/abs/2603.13397v2) · [文献ノード](../../Papers/unverified/paper-2026-tennisexpert/paper.md)
- **方法と実験条件**　TennisVL は硬式の放送202試合・471.9時間から40,523ラリー、打球列、タイムスタンプ付き音声文字起こし、専門解説を対応付ける。生成後の2,000ペアを専門家が標本監査。182試合が train、20試合が test。Qwen3-VL-8B-Instruct の視覚エンコーダと projector を凍結し、言語部を `1e-5`、3 epoch、4 H200 で映像付き SFT。現在のラリーに、検出器・OCR の構造化情報と過去ラリーの記憶を加える。 [§3–5](https://arxiv.org/html/2603.13397v2)
- **効果と限界**　Table 4 の同一バックボーンによる SFT で、映像のみからイベント列等を加えると CIDEr 7.86→24.15、LLM 判定の総合42.74→73.74。過去ラリーも加えた構成は43.71・88.05。解説品質の指標であり、接触分類の精度や短窓の最適条件は未確認。追加される構造化イベントは映像の解析結果を含む。 [Table 4](https://arxiv.org/html/2603.13397v2)
- **再現実装と適用案**　実装、SFT・推論・評価の入口、テスト注釈と Drive の映像・重みリンクがある。完全な学習注釈と映像への実アクセス・利用許諾は未確認。論文の CC BY 4.0 の対象は論文。短窓を見直して照合可能な打球列を説明に使い、同じ試合の別ラリーは split を共有する。テスト映像由来の構造化情報を CPT へ入れない。 [著者の実装](https://github.com/LZYAndy/TennisExpert) · [公開データへのアクセス照会](https://github.com/LZYAndy/TennisExpert/issues/3) · [論文のライセンス表示](https://arxiv.org/html/2603.13397v2)

### Can Event Detectors Leave the Broadcast Camera?

- **書誌と査読**　Soeiro-Vuong and Rochet, *Can Event Detectors Leave the Broadcast Camera? Evidence from Tennis*（2026年10月、プレプリント）。査読済み会議録は未確認。 [arXiv:2610.38042v1](https://arxiv.org/abs/2610.38042v1) · [文献ノード](../../Papers/unverified/paper-2026-tennis-camera-transfer/paper.md)
- **方法と実験条件**　放送、固定俯瞰、スマートフォン／コートレベル等の硬式単眼8クリップ・345注釈。開発4／テスト4、3クリップのブラインド二重注釈。公開重みの精密スポッター、ゼロショット VLM、球軌道と姿勢を使う RallyArb を比較し、主要なイベント照合幅は±0.15秒。 [§3–6](https://arxiv.org/html/2610.38042v1)
- **効果と限界**　Figure 3 の開発・テストを合わせた視点別集計で、放送用 E2E-Spot の bounce/hit F1 は放送0.989/1.000、固定俯瞰0.667/0.824、スマートフォン／コートレベル0.130/0.154。カメラ群ごとに2–3クリップと小さく、指定 crop で球が消えた事例もあり、カメラ位置だけの因果効果は未確認。ネット接触・打法の細分類は評価範囲外。 [Figure 3・§8](https://arxiv.org/html/2610.38042v1)
- **再現実装と適用案**　評価器・凍結予測・注釈を公開（コード MIT、注釈等 CC BY 4.0）。元動画は配布対象にも許諾対象にも含まれない。国内ソフトテニスの定点映像と追加の硬式単一視点を別層にし、各層の支持数、見逃し、誤確定、視認不能、crop と PTS 条件を記録する。数値は8クリップの調査条件に限定する。 [公開リポジトリ](https://github.com/David-dsv/tennis-bounce-hit-benchmark)

### MatchTime

- **書誌と査読**　Rao et al., *MatchTime: Towards Automatic Soccer Game Commentary Generation*（EMNLP 2024、査読済み）。 [DOI 10.18653/v1/2024.emnlp-main.99](https://doi.org/10.18653/v1/2024.emnlp-main.99) · [文献ノード](../../Papers/unverified/paper-2024-matchtime/paper.md)
- **方法と実験条件**　SoccerNet-Caption の49試合の解説を人手で映像時刻に再整列してテストを構築。視覚と文の類似度、出来事の時系列を用いて学習データも再整列・選別し、MatchVoice を映像と文のペアで学習。時刻補正の比較は人手で整列した4試合・292例、補正用の映像抽出は1 FPS。 [§3–5](https://aclanthology.org/2024.emnlp-main.99.pdf)
- **効果と限界**　Table 2 で元のタイムスタンプに対し、絶対時刻差の平均が13.89秒→6.89秒、10秒の照合窓内の割合が35.32%→80.73%。Table 3 で複数手法の解説生成が改善。サッカーの解説と出来事の対応は秒単位で、本Issueのラケット／球の接触はフレーム単位。補正量、入力 FPS、言語指標の値は転用しない。 [Table 2–3](https://aclanthology.org/2024.emnlp-main.99.pdf)
- **再現実装と適用案**　コード、重み、注釈へのリンクを公開。放送素材の権利は個別に確認する。実況やキャプションの時刻を接触時刻の教師にする前に、元動画の PTS と映像上の接触を人手で照合する。別時刻の事実や実況の推測は観測根拠の欄から外す。 [著者の実装](https://github.com/jyrao/MatchTime)

## テキスト CPT と映像による認識

- この範囲で確認した改善は、フレーム抽出、動画付き SFT、映像由来の構造化データ、時刻再整列または教師の変更による。いずれも既存の instruct VLM に硬式／ソフトテニスのテキストだけを追加し、同じ映像課題で前後を比較した結果は未確認。テキストから規則や用語を得る可能性、映像分類への転移、既存の映像・指示追従能力の低下は別々の検証仮説とする。 [NVIDIA モデルカード](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-AI-for-Media-Sports-Tennis) · [TennisVAR §5](https://arxiv.org/html/2608.12920v1#S5) · [TennisExpert §5](https://arxiv.org/html/2603.13397v2#S5)
- 4モデル間で視覚エンコーダ、projector、tokenizer が異なる。上記の実験には VLM を用いない検出器、8B の硬式英語 VLM、30B-A3B の映像・音声モデルが混在し、CPT の等 token 比較はない。報告された Q&A 件数・epoch・SFT 学習率から、自然文／合成比率、CPT token 数、CPT 学習率、凍結範囲を決める根拠は未確認。次段階は同一初期重み、同一 SFT 教師と映像条件で #2750 の A/B 条件を比較し、独立規則 QA、映像あり／なしの差、接触・詳細分類、汎用映像理解・指示追従を個別に測る。 [親 Issue §6.3](https://github.com/Motoki0705/tennis-lab/issues/2750)
