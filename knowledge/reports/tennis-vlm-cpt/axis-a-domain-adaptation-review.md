# テニス知識コーパスの先行研究 A　ドメイン適応と能力保持

調査対象は2026年12月2日までに確認した公開資料。テニス・ソフトテニスの文書によるテキストのみの継続事前学習（CPT）について、知識獲得、動画への転移、既存能力の保持を調べた。親Issueの比較対象はLLaVA-OneVision-2.5-4B-Instruct、Qwen3.5-4B、LFM3-VL-2B、Qwen3.8-27B。 [親 #2750 §5.3・§6](https://github.com/Motoki0705/tennis-lab/issues/2750)、[調査 #3138](https://github.com/Motoki0705/tennis-lab/issues/3138)、[軸Aの設計提案](axis-a-proposals.md)

## テキストだけで既存VLMを更新した場合

- **知識獲得と有用な転移。** 文書CPTで見た事実を別の質問から取り出せる場合がある。既存VLMのテキストSFTでも、一部の画像と言語の課題は改善した。テニスの用語や規則を学ぶことで、映像から得た情報の解釈を助ける可能性がある。ボール接触や時系列の認識に対する効果は未確認。 [PIT](#pit)、[VFA](#vfa)
- **映像認識と視覚・言語の整合。** 同じテキストSFTで画像ベンチマークの一部は退行し、平均値で見えにくい落ち込みがあった。視覚エンコーダとprojectorを凍結すると両者の重みは保存される。共有LLMの更新によって既存の視覚特徴に対する応答は変わり得る。親指定のcheckpointで自然文のnext-token CPTを行い、短時間動画認識・時系列への依存・指示追従を前後で揃えた比較は調査範囲で未確認。 [VFA](#vfa)、[CoIN](#coin)、[VLAct](#vlact)
- **指示追従。** 事実を答えられる能力と、指定された出力形式を守る能力はそれぞれ変化し得る。CPT直後と後続の動画SFT後に両方を測る。言語知識の正答率、動画理解・根拠の妥当性、構造化出力・指示の遵守を個別に評価する。 [LLM継続学習survey](#llm-continual-learning-survey)、[CoIN](#coin)、[PIT](#pit)
- **対策の適用条件。** LLM側のLoRAと低い更新量は初期pilotの候補。一般テキスト、マルチモーダル例、指示例のreplayはそれぞれ維持する対象を決めて比較する。学習率・処理token数・更新範囲を記録し、汎用動画や指示追従で許容幅を超えたcheckpointを検出する。動画SFTは親Issueの実験計画に含める。 [学習率とreplay](#lr-replay)、[LoRA](#lora)、[ViLCo](#vilco)、[VLAct](#vlact)

## 起点文献

### Don't Stop Pretraining

**Don’t Stop Pretraining: Adapt Language Models to Domains and Tasks**（Gururangan et al., 2020、ACL本会議・査読済み）。 [論文とDOI](https://aclanthology.org/2020.acl-main.740/)、[文献ノード](../../Papers/unverified/paper-2020-dont-stop-pretraining/paper.md)

- **方法と実験条件**　RoBERTaのmasked LMを生物医学・計算機科学・ニュース・レビューの4領域でDAPTし、各タスクの未ラベル訓練文書で追加適応するTAPTと、類似文書を選ぶTAPTも比較した。DAPTの原資料は領域別に2.11B〜8.10B tokens、約12.5K step。8件の分類タスクで評価した。
- **効果と限界**　SciERCのmacro-F1は標準77.3、DAPT 80.8、TAPT 79.3、DAPT+TAPT 81.3（表5）。別タスクの文書でTAPTしたときは悪化例がある（表6）。英語の小型masked LMでの分類比較で、生成型2B〜27B VLM、少量の日英テニス文書、動画での保持効果は未確認。
- **再現実装と適用**　著者がコードと実行手順を公開。テニス一般から、既存ラベルの定義・混同しやすい打法・接触前後の観測条件に近い文書を選ぶ対照を作る。ラベル付き動画の評価素材は出典単位で隔離する。 [著者実装](https://github.com/allenai/dont-stop-pretraining)

### LLM continual learning survey

**Continual Learning for Large Language Models: A Survey**（Wu et al., 2024、arXiv v2、査読版は未確認）。 [論文](https://arxiv.org/abs/2402.01364v2)、[文献ノード](../../Papers/unverified/paper-2024-llm-continual-learning-survey/paper.md)

- **方法と実験条件**　研究をCPT・継続指示チューニング・継続アラインメントの三段階に整理。図2・§7.2で、指示学習済みモデルからCPTへ戻る場合を含む段階間の忘却と評価を扱う。§4ではGururanganらのTAPTに触れる。共通条件での新規実験は未報告。
- **効果と限界**　新規知識・過去知識・指示追従・アラインメントの低下をそれぞれ測る枠組みを示す。新しい数値効果は未報告。画像・動画の保持、CPTの学習率やtoken数の推奨値は本件で別途検証が必要。
- **再現実装と適用**　調査に対応する単一の実装は未確認。出力の正否と指示・形式の遵守率を別々に採点できる評価セットを用意する。

### MLLM continual learning survey

**When Continue Learning Meets Multimodal Large Language Model: A Survey**（Huo & Tang, 2025、arXiv v1、査読版は未確認）。 [論文](https://arxiv.org/abs/2503.01887v1)、[文献ノード](../../Papers/unverified/paper-2025-mllm-continual-learning-survey/paper.md)

- **方法と実験条件**　クラス・ドメイン・タスク等の継続学習と、replay、正則化、パラメータ効率のよい更新を整理。§9.1はCoINの画像指示学習とViLCo-Benchの動画区間検索を取り上げる。共通条件での新規実験は未報告。 [CoIN](#coin)、[ViLCo](#vilco)
- **効果と限界**　新タスク獲得後の旧タスク精度、出力形式、視覚と言語を組み合わせる課題の変化を比較する枠組みを示す。比較表は各研究の設定に依存し、同じVLMへの自然文CPTでの介入効果や、動画の保持に必要なreplay比は未確認。
- **再現実装と適用**　調査共通の学習実装は未確認。動画・言語・指示の保持項目を用意し、同じ能力評価に対する追加学習前後の差を報告する。

## 画像・動画モデルでの観察

### VFA

**VFA: Empowering Multilingual MLLMs via Vision-Free Adaptation**（Li et al., 2026、ACL本会議・査読済み）。 [論文とDOI](https://aclanthology.org/2026.acl-long.407/)、[文献ノード](../../citation_map/papers/cite-267940a1708b2283.md)

- **方法と実験条件**　4B〜8BのVLM 5種で既存VLMへのDirect Text SFTを比較し、対応する言語バックボーンの多言語指示学習による差分とVLMの視覚・言語学習による差分を合成した。多言語テキスト指示10万例、1 epoch、LR 1e-5、4 A100（§4.1・付録A）。画像＋文章の多言語・汎用課題およびテキスト課題で評価した。
- **効果と限界**　Qwen2.5-VL-7Bの多言語画像課題6件平均は初期46.29→Direct Text SFT 34.37→VFA 48.68。汎用4件平均は初期53.79から直接SFTで54.75となり、その内訳ではMathVista 61.90→65.90、MMBench 87.80→87.20（表2・3）。LLaVA-OV-1.5-4Bの直接SFTではOCRBench 11.44→5.14（表3）。教師付き指示例での比較で、自然文CPTのtoken予算、動画のタイミング認識、低下の原因の層別同定は未確認。
- **再現実装と適用**　著者が学習・合成コードを公開。テキスト適応後は総合平均と知覚寄りの項目を両方追跡する。差分合成は同じ言語バックボーンと互換性を検証できるモデルでの比較候補。 [著者実装](https://github.com/sustech-nlp/VFA)

### MLAN

**MLAN: Language-Based Instruction Tuning Preserves and Transfers Knowledge in Multimodal Language Models**（Tu et al., 2025、ACL併設KnowFM Workshop・査読済み）。 [論文とDOI](https://aclanthology.org/2025.knowllm-1.6/)、[文献ノード](../../citation_map/papers/cite-dcced88e11907f3d.md)

- **方法と実験条件**　LLaVA型の画像整合を施したLlama-3.2-3B／Llama-3.1-8Bを1 epoch指示学習。18.6万例に揃え、テキスト指示の割合を変えた。主比較の75%テキスト条件は視覚prefix込みで約60M処理tokens、25%テキスト条件は約101M、テキストだけは約38M（表3）。
- **効果と限界**　3Bの画像評価平均は75%条件59.13、25%条件58.57。8Bでは62.25と62.58（表1）。3Bの比率掃引では画像評価のピークは混合条件にあり、100%テキスト側では低下（図3）。画像整合直後の指示学習の結果であり、既存動画instruct VLMの自然文CPTや自然文対合成教材の最適比は未確認。
- **再現実装と適用**　論文§2・付録Bに学習手順とデータ配合を記載。著者による一式の実装公開は未確認。モダリティの混合を検討する場合は件数と視覚prefixを含む処理token数を両方揃え方とともに記録する。

### CoIN

**CoIN: A Benchmark of Continual Instruction Tuning for Multimodal Large Language Models**（Chen et al., 2024、NeurIPS Datasets and Benchmarks・査読済み）。 [論文](https://proceedings.neurips.cc/paper_files/paper/2024/file/6a45500d9eda640deed90d8a62742be5-Paper-Datasets_and_Benchmarks_Track.pdf)、[DOI](https://doi.org/10.52202/079017-1844)、[文献ノード](../../citation_map/papers/cite-ae43d0d37fbef487.md)

- **方法と実験条件**　LLaVA、Qwen-VL、MiniGPT-v2に画像・言語の10データセット／8タスクを逐次LoRAで学習。画像エンコーダとLLM本体を凍結し、指定形式での正答と、形式を緩めた採点を比較した。
- **効果と限界**　LLaVAの過去タスクへの平均差（BWT）は指定形式込みで−32.62ポイント、意味中心のLLM採点で−10.88ポイント（表2・3）。採点器・尺度も異なるため、差の全てを指示追従へ帰属できるかは未確認。MoELoRAは表9で逐次LoRAに対し平均精度を上げた一方、BWTはEWCより低い。逐次画像SFTの結果で、自然文CPTや動画の効果量は未確認。
- **再現実装と適用**　著者がデータと学習・評価コードを公開。分類ラベルの正答、説明に必要な観測事実、出力schemaの適合率を同じ例で集計する。 [著者実装](https://github.com/zackschen/CoIN)

### ViLCo

**ViLCo-Bench: VIdeo Language COntinual learning Benchmark**（Tang et al., 2024、NeurIPS Datasets and Benchmarks・査読済み）。 [論文とDOI](https://papers.neurips.cc/paper_files/paper/2024/hash/8219947e7bfbcd0cebd12ea85b9285b8-Abstract-Datasets_and_Benchmarks_Track.html)、[文献ノード](../../citation_map/papers/cite-6a9c227f0fff039a.md)

- **方法と実験条件**　Ego4Dで時間区間検索や視覚クエリをタスク列にし、過去動画例のreplayと動画・言語の学習を組み合わせた。Moment Queryは各22クラスの5タスク。EgoVLPv2等で特徴を抽出する区間検索モデルを評価した。
- **効果と限界**　Moment Queryでは同じmemory capacity 1,010のiCaRLからViLCoでforgetting指標（BwF）4.6→2.9、平均R@1 27.84→29.91（表2）。replay、特徴の整合、モデル構成を含む手法比較。replay単独の効果量やテキストCPT後の生成型VLMの劣化は未確認。
- **再現実装と適用**　著者が学習・評価コードを公開。時系列に依存する動画課題を固定し、保持用のマルチモーダル例を試すときの学習出典と評価動画を分ける。 [著者実装](https://github.com/cruiseresearchgroup/ViLCo)

### Grounding in the Dark

**Grounding in the Dark: Text-Only Training for Zero-Shot Video Temporal Localization**（Mishra et al., 2026、arXiv v2、査読版は未確認）。 [論文](https://arxiv.org/abs/2611.06149v2)、[文献ノード](../../citation_map/papers/cite-1e5bd08afc987802.md)

- **方法と実験条件**　動画の元説明文から合成した時系列記述13.4万例でQwen3-8Bに区間応答を教えた。既存CLIP系の視覚・言語エンコーダを使い、LoRA、projector、時間埋め込みを学習。推論時に動画フレーム特徴を近傍のテキストエンティティ表現へ置換した。近傍数の選択には各ベンチマークの開発動画を利用した。
- **効果と限界**　詳細記述＋LLM2CLIPの同じモデルで、直接の動画特徴→近傍置換はCharades-STAのmtIoU 4.99→14.45、QV-Highlights 11.12→20.72（表4）。時系列記述に対する評価との差が残る。別手順で報告された動画学習モデルの最高値はCharades-STAで36.80（表4）。新しい区間検索モデルにおける転移で、既存instruct VLMの自然文CPTとテニス接触認識の保持は未確認。
- **再現実装と適用**　学習設定、生成指示、推論条件は付録に記載。コードと合成データの公開先は未確認。テキストから動画へ転移したかを測るとき、時系列説明に対する正答と実動画に対する判定を分ける。

### VLAct

**Beyond Data Scaling: Representation-Centric Continued Pre-training for Vision-Language-Action Models**（Yang et al., 2026、NeurIPS採択・査読済み、数値はarXiv v2）。 [論文](https://arxiv.org/abs/2608.27550v2)、[NeurIPS採択一覧](https://neurips.cc/Downloads/2026)、[文献ノード](../../citation_map/papers/cite-52d780d6de6cd470.md)

- **方法と実験条件**　Qwen3-VL-4Bをロボット軌跡と補助データで継続学習し、凍結範囲と補助データ種を変えた。16 GPUで実験。画像キャプション、空間QA、一般テキスト指示等の比較は総事前学習stepを固定した。
- **効果と限界**　表6で全backbone更新→視覚エンコーダ＋LLM下半分の凍結はLIBERO-Plus成功率78.9→82.6%、RoboTwin2.0 77.1→80.5%。図8の補助データ比較では画像キャプションが最も有効で、軌跡＋テキスト指示にも改善があった。ロボット制御の成功率であり、テキストのみのCPTでの動画認識、指示追従の保持、同じ凍結範囲の有効性は未確認。
- **再現実装と適用**　著者が学習コードとcheckpointを公開。視覚系を凍結しても保持不足が出る場合、LLMの更新範囲を狭めるか、視覚根拠を持つ例を混合する比較を検討する。 [著者実装](https://github.com/starVLA/VLAct)

### Beyond Captions

**Beyond Captions: Context-Grounded Reconstruction for Biomedical Multimodal Continued Pretraining**（Zhu et al., 2026、arXiv v3、査読版は未確認）。 [論文](https://arxiv.org/abs/2606.01049v3)、[文献ノード](../../citation_map/papers/cite-f65143619e31375c.md)

- **方法と実験条件**　医療論文における図への参照を使って図・キャプション・本文の文脈を再構成し、関連度やテキスト品質で選別した。Qwen3.5-4B-BaseではViT凍結、CPTは1 epoch・peak LR 5e-6・最大長8,192・64 H800、後続は同じ5万例でSFT。再構成コーパスと9.63B tokensに揃えたraw、13.65B tokensのraw、SFTのみを比較した。
- **効果と限界**　4Bの医療平均と汎用・科学平均は、同token rawの62.47・60.21から63.93・63.32。SFTのみは62.37・63.25（表1）。再構成・選別・配合をまとめた画像＋文章の結果で、少量のテニス自然文、指定instruct版、動画に対する改善量は未確認。
- **再現実装と適用**　本文§4・付録で比較条件を確認できる。コード・データ補足の記載があり、公開配布先は未確認。コーパス加工版の比較には同tokenの未加工対照と同一SFTを使い、SFTのみの対照で追加CPT経路の効果も測る。

## Instruct checkpoint、学習率、token予算

### PIT

**Instruction-tuned Language Models are Better Knowledge Learners**（Jiang et al., 2024、ACL本会議・査読済み）。 [論文とDOI](https://aclanthology.org/2024.acl-long.296/)、[文献ノード](../../citation_map/papers/cite-33cbd70b9993108e.md)

- **方法と実験条件**　Llama-2 7B／70Bで、関連ドメインの文書とQAでpre-instruction-tuning（PIT）した後、新規文書を通常のnext-token lossで追加学習。Wiki2023の映画記事256件の本文を知識獲得の学習に使い、その本文由来の別質問をclosed-bookで評価した。主設定の文書学習は初期LR 3e-5、QAは5e-6（§3）。
- **効果と限界**　7BのEMは文書CPTのみ27.6%、CPT→指示学習30.3%、PIT→新規文書CPT 45.4%（表1）。文書perplexityが下がる過程でも過学習や知識保持の低下が見られた（図5）。初期checkpointには本件の指定instruct VLMと異なる指示学習が施されている。実験はCPTで提示した知識への質問で、独立資料への転移、一般指示追従や動画能力の保持は未確認。
- **再現実装と適用**　著者が再現用のWiki2023を公開。学習コード一式の公開は未確認。指定checkpointでCPT直後の知識QAと指示追従を確かめ、SFT後にも再測定する。学習事実を聞き直す診断と独立出典の評価は目的を分ける。 [著者の再現用データ](https://github.com/Edward-Sun/PIT)

<a name="lr-replay"></a>

### 学習率とreplay

**Simple and Scalable Strategies to Continually Pre-train Large Language Models**（Ibrahim et al., 2024、TMLR・査読済み）。 [論文](https://arxiv.org/abs/2403.08763v2)、[査読版](https://openreview.net/forum?id=DimPeeCxKO)、[文献ノード](../../citation_map/papers/cite-312a6712ca4d01ac.md)

- **方法と実験条件**　405M／10BのテキストdecoderをPileからSlimPajamaまたはドイツ語Common Crawlへ移し、学習率の再上昇・再減衰と旧データを混ぜるcompute-equivalent replayを比較。代表的な2データセット比較では旧300B、新200B〜300B tokens。
- **効果と限界**　405Mの短い再上昇＋cosine減衰の比較では、一定の小さいLRは元データのlossを保つ反面、新データへの適応が小さかった。§6.2の1% replayでも旧Pileのloss悪化を抑え、50%では新データへの適応が悪化した。主に汎用テキスト・言語間の大規模な移行。調整済みのinstruct VLM、LoRA、桁の小さいテニス文書の学習率やreplay比として数値を転用できるかは未確認。
- **再現実装と適用**　GPT-NeoXに学習率scheduleとreplay実装がある。peak LR・warmup・更新stepと処理token数を両方固定または記録し、同じ設定内で旧能力と新知識を測る。 [schedule](https://github.com/EleutherAI/gpt-neox/pull/1194)、[replay](https://github.com/EleutherAI/gpt-neox/pull/1200)

### LoRA

**LoRA Learns Less and Forgets Less**（Biderman et al., 2024、TMLR・査読済み）。 [査読版](https://openreview.net/pdf/ab275bf1fed6b1e3642e0eb167b4b7cbd7810a94.pdf)、[文献ノード](../../citation_map/papers/cite-9d49c0b949a439cf.md)

- **方法と実験条件**　Llama-2-7Bを中心に、コード・数学の自然文CPT（0.25B〜20B処理tokens）および指示チューニング（約10万例規模）でLoRAのrank等と全重み更新を比較。
- **効果と限界**　コードCPT 20B tokensのLoRA rank 256と全更新では、HumanEval pass@1が0.224対0.263、旧能力の平均スコアが0.617対0.545（表S1・S2）。LoRAで適応性能と保持のトレードオフがあり、数学CPTでは同rank・20B時点の旧能力平均は0.616対0.618（表S4）。2B〜27Bの動画VLMや小規模ドメインCPTのrank・LRへの適用は未確認。
- **再現実装と適用**　著者がcheckpoint・adapterと設定を公開。初回はadapterを別保存し、同一初期重みの比較に使う。効果不足ならまずtoken量と対象層・rankを確認し、全更新は後続比較候補とする。 [公開checkpoint・adapter](https://huggingface.co/LoRA-TMLR-2024)

### AdaXEval

**Tracing Multilingual Knowledge Acquisition Dynamics in Domain Adaptation: A Case Study of Biomedical Adaptation**（Zhao et al., 2026、EACL本会議・査読済み）。 [論文とDOI](https://aclanthology.org/2026.eacl-long.269/)、[文献ノード](../../citation_map/papers/cite-dbee912105031b90.md)

- **方法と実験条件**　日英の医学テキストから事実の記憶、同一言語の言い換え、他言語での問いの3種を構成。llm-jp-3-13Bに言語別0.5B tokensを4 epoch学習し、学習途中も評価した。
- **効果と限界**　単言語学習後、同じ言語の言い換えQAは英32.6→54.7%、日34.9→53.8%（図2、§3.2）。言語間転移は相対的に難しく、データ頻度・モデル規模・言語で学習曲線が異なる。医学の学習文書に対応した診断であり、独立出典のテニスQA、動画VLMへの転移・必要token量は未確認。
- **再現実装と適用**　著者が知識単位と評価例の生成コードを公開。日英の同義語や対訳を事実IDに対応付け、言い換えと日英転移を別々に調べる。 [著者実装](https://github.com/xzhao-tkl/mlda-eval)

## 引用をたどって確認した関係

- Wuらは§4でGururanganらのTAPTを挙げる。指示学習からCPTへ移る際の忘却は、同じ初期checkpointから学習前後を測る。 [LLM継続学習survey](#llm-continual-learning-survey)、[DAPT/TAPT](#dont-stop-pretraining)
- HuoとTangは§9.1でCoINとViLCo-Benchを紹介する。一次研究の学習・評価条件は、従来の指示形式へ従う能力と、動画中の時間情報の利用を個別に評価する根拠になる。 [MLLM継続学習survey](#mllm-continual-learning-survey)、[CoIN](#coin)、[ViLCo](#vilco)
- IbrahimらのTMLR論文はGuptaらの先行workshop版を参照し、学習率に加えてreplayとスケールを検証した。学習率・replayの数値はTMLR版の実験を参照した。 [先行版](https://arxiv.org/abs/2308.04014)、[TMLR版のレビュー](#lr-replay)
