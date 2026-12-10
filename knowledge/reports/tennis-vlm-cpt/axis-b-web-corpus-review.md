# テニス知識CPTの先行研究レビュー B　Webコーパスの選別と多様性

[#3138](https://github.com/Motoki0705/tennis-lab/issues/3138) の軸B。ソフトテニスを優先する日英の専門コーパスを対象に、本文抽出、品質選別、重複除去、データ混合の一次資料を確認した。数M〜数百M tokenは検討するコーパスの規模で、学習で消費するtoken数は再サンプリング等で変わる。今回の成果物はデータセットまでという合意に従い、同一学習予算での比較は次段階の実験案とした。設計への引き渡しは [採否案](axis-b-proposals.md) を参照。 [#2750 §5.3・進捗概要](https://github.com/Motoki0705/tennis-lab/issues/2750)

2026-12-02時点で確認した公開資料を記載する。以下の数値は各論文のモデル・評価内の値で、ppは百分率の差を示す。記載した再現実装は公開先を確認した。

## FineWeb / FineWeb-Edu

Penedo ほか、*The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale*。2024年、査読あり（NeurIPS Datasets and Benchmarks）。[文献ノード](../../Papers/unverified/paper-2024-fineweb/paper.md) · [会議版・DOI 10.52202/079017-0970](https://proceedings.neurips.cc/paper_files/paper/2024/hash/370df50ccfdf8bde18f8f9c2d9151bda-Abstract-Datasets_and_Benchmarks_Track.html)

- Common CrawlのWARCに含まれるHTMLからTrafilaturaで主要本文を抽出し、英語判定・URL・文書統計のフィルタを掛けた。英語の単語5-gramでMinHashを行い、最終版ではスナップショット内の重複を除いた。96スナップショットから約15T token。各段階は同一構成の1.71B Llama型をゼロから学習して比較し、フィルタの主なアブレーションは28B token、データセット間の比較は350B token。28Bの抽出比較ではTrafilaturaがWETを上回った。新しいクロールを優先した逐次グローバル重複除去では、古いスナップショットで良質な反復文書が除かれ、広告等の比率が上がる例があった。 [v2 §3.1〜3.4・§3.7](https://arxiv.org/html/2406.17557v2)
- FineWeb-EduはLlama 3 70B Instructで460kページに0〜5の教育価値ラベルを付け、凍結した文書埋め込み上の回帰器で採点を拡張した。3以上を選び約1.3T token。1.71Bモデル・350B token同士では、FineWebからFineWeb-Eduへの変更でMMLUは33→37%、ARCは46→57%。分類器のF1 0.82は生成ラベルとの一致を測った値で、採点指示は小中学校程度の知識を重視する。日本語の審判資料や専門的な指導要領への転移は未確認。 [v2 §4・付録F](https://arxiv.org/html/2406.17557v2#S4)
- 本IssueではHTML本文の抽出を先に評価し、和文表・短い規則条文・図注は型ごとに抽出漏れを監査する。教育価値の採点は説明の組み立てを改善する参考に使える。既成分類器の点数と足切り閾値は、競技固有の事実の正しさや選別に使う前に校正が要る。 [DataTroveの公式パイプライン](https://github.com/huggingface/datatrove/blob/main/examples/fineweb.py) · [公式Edu分類器](https://huggingface.co/HuggingFaceFW/fineweb-edu-classifier) · [データと学習結果](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

## DataComp-LM

Li ほか、*DataComp-LM: In search of the next generation of training sets for language models*。2024年、査読あり（NeurIPS Datasets and Benchmarks）。数値は2025年改訂のarXiv v4による。 [文献ノード](../../Papers/unverified/paper-2024-datacomp-lm/paper.md) · [会議版・DOI 10.52202/079017-0455](https://proceedings.neurips.cc/paper_files/paper/2024/hash/19e4ea30dded58259665db375885e412-Abstract-Datasets_and_Benchmarks_Track.html)

- Common Crawlから240T tokenの候補プールを作り、412M〜6.9Bパラメータの各規模でOpenLMの学習レシピと予算を固定して選別・混合を比較した。1B-1x（1.4B・約29B token）の抽出比較でCoreはWET 20.7、Resiliparse 24.1、Trafilatura 24.5。著者は同条件の抽出でResiliparseがTrafilaturaより8倍速かったと報告した。7B-2xの重複除去比較ではMinHashを含む方式と近似Bloom方式のCore差は0.2 pp以内。後者を大容量向けの基準に採用した。 [v4 §3・§4.2〜4.3・表1/3・付録L](https://arxiv.org/html/2406.11794v4)
- fastTextの正例にOpenHermes 2.5と高評価のExplainLikeImFiveを使うと、7B-1x（6.9B・138B token）の表5で上位10%採用時のCoreが41.0、Wikipediaを正例とする方式は35.7。上位10/15/20%で結果が変わり、分類器は正例が定義する文体や分布の影響を受ける。表6の1B-1x比較で書籍・Wikipedia等を33%混ぜると、C4のCoreは23.7→25.9、DCLM-Baselineでは31.1→29.9。7B・2.6T tokenでのMMLU 64%（5-shot）は、コード・数学データと学習終盤の混合変更等を含む別条件。 [v4 §4.4〜4.6・§5 表5〜8](https://arxiv.org/html/2406.11794v4)
- 本Issueの候補は既に情報源を絞るため、上位10%の歩留まりや33%の混合比の有効性は未確認。日英でレビュー済みの正例と誤抽出・転載・非関連の難しい負例を作れた場合に、同じ候補集合で軽量分類器を比較する余地がある。公式リポジトリは抽出・選別・学習・評価を公開しており、2025年9月のCORE/EXTENDED集計修正前後でスコアの直接比較ができない旨も記録している。 [公式リポジトリと評価の変更履歴](https://github.com/mlfoundations/dclm) · [プロジェクト](https://www.datacomp.ai/dclm)

## D4

Tirumala ほか、*D4: Improving LLM Pretraining via Document De-Duplication and Diversification*。2023年、査読あり（NeurIPS Datasets and Benchmarks）。 [文献ノード](../../Papers/unverified/paper-2023-d4/paper.md) · [会議版](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a8f8cbd7f7a5fb2c837e578c75e5b615-Abstract-Datasets_and_Benchmarks.html) · [arXiv DOI](https://doi.org/10.48550/arXiv.2308.12284)

- MinHash済みのCommon Crawl文書を125M OPTで埋め込み、SemDeDupでクラスタ内の近接文書を除いた後、再クラスタリングして密集した中心付近を間引くSSL Prototypesを適用した。125M/3B、1.3B/40B、6.7B/100B（パラメータ数/学習token）でOPTをゼロから学習。固定学習tokenの実験では選択率を下げるとき候補プールを広げた。6.7B/100Bの比較では同じ検証perplexityに達するまでの更新回数が約20%減り、16のNLPタスクの平均zero-shot精度が約2 pp向上。埋め込み計算も費用に含めると著者試算の節約は約4,300から3,412 GPU時間に縮んだ。 [v1 §3.4・§4.1〜4.3・図1](https://arxiv.org/html/2308.12284v1)
- 候補集合自体を固定した1.3B/40Bの表1では、20B tokenを選んで2周したD4のInstruction + Answers PPLは13.85。40Bを1周する基準は14.19、ランダムに選んだ20Bの2周は14.37（いずれも3 seedの平均）。WebスナップショットのPPLでは選別が悪化を示す場合があり、学習文書との近さで評価の傾向が変わった。専門コーパスの細かな条件差の保持や最適な再利用回数は未確認。 [v1 §4.2・§4.4・付録A.5〜A.6](https://arxiv.org/html/2308.12284v1#S4)
- 本Issueでは高密度クラスタや反復を監査し、独立資料と採用済み文書の学習時の露出回数を記録する。意味的な近さは候補生成に使い、判別条件を照合してから統合する。D4全工程の著者実装・実験入力の公開は未確認。 [SemDeDupの著者実装](https://github.com/facebookresearch/SemDeDup) · [OPT学習に使ったMetaSeq](https://github.com/facebookresearch/metaseq) · [D4の設定・アルゴリズム](https://arxiv.org/html/2308.12284v1#A1)

## CuraWeb

Li ほか、*CuraWeb: Joint Optimization of Quality, Redundancy, and Diversity for Web-Scale Pretraining Data*。2026年のarXiv v1プレプリント。査読・採択は未確認。 [文献ノード](../../Papers/unverified/paper-2026-curaweb/paper.md) · [arXiv DOI](https://doi.org/10.48550/arXiv.2607.22662)

- Common Crawlの英語本文をResiliparseで抽出し、全体でSHA-256の完全一致を除いた。品質・分類を多軸で付与し、一部の数学・STEM・コード資料は一般の統計フィルタを迂回してモデル判定に回す。MinHash-LSHの後に埋め込み近傍を調べ、複数近傍との類似度の重み付き合計で重複候補を扱う。品質とクラスタ多様性を組み合わせて最終2T tokenを選別。GPT-4oでラベル付けした類似度ベンチマークの表2では、cosineが0.99〜1.00の区間で報告FPRが37.5→28.03%。候補の選抜と埋め込みに依存する値で、残った誤判定も多い。 [v1 §3・表2・付録E](https://arxiv.org/html/2607.22662v1#S3)
- 同一設定で3Bモデルをゼロから200B token学習した比較では、10指標の等重み平均が48.07%、DCLMは46.25%（+1.82 pp）。1Tまで延ばしたDCLMとの比較では+1.95 ppを報告。図4のモデル選別アブレーションでは、ルールのみと近い下流成績を保ちながら保持量が約2倍になった。ベンチマークは一般英語の知識・推論中心で、文書の出典照合や日英の競技知識の希少セルを直接評価した結果は未確認。 [v1 §4・表3・図3〜4](https://arxiv.org/html/2607.22662v1#S4)
- 本Issueでは、採用量と品質を同時に集計し、分布が変わった段階で除外文をレビューする。品質点が低くても希少セルに属する候補は、前提や出典を確認して救済できる。公開の公式パイプライン・データ・学習済み重みは未確認。 [手法・報告設定](https://arxiv.org/html/2607.22662v1)

## Lee ほかの重複除去研究

Lee ほか、*Deduplicating Training Data Makes Language Models Better*。2022年、査読あり（ACL）。 [文献ノード](../../Papers/unverified/paper-2022-deduplicating-training-data/paper.md) · [会議版・DOI 10.18653/v1/2022.acl-long.577](https://aclanthology.org/2022.acl-long.577/)

- C4などの英語4コーパスで、suffix arrayによる長い一致部分（ExactSubstr）と、MinHashによる文書近似一致（NearDup）を検査した。NearDupの表2ではC4 validationの4.60%、RealNews validationの14.4%に各train内の近似重複があった。C4原版・重複除去版をそれぞれ約2周した1.5B decoder-onlyの比較では、無条件生成で訓練文書と50 token以上連続して一致した出力tokenの割合が約1.9%から0.14〜0.19%に減った。実際に消費したtoken数は各C4版の長さで変わる。翻訳や意味的重複への検出力はこの比較では未確認。 [会議版 §3〜6・表2/4](https://aclanthology.org/2022.acl-long.577.pdf)
- 本Issueでは文書の正規化hash・MinHashに加え、文書に埋め込まれた条文やFAQの一致部分もsplit間で調べる。一致部分の周辺に例外や競技差がある場合は記録を残して照合する。 [著者の重複除去実装](https://github.com/google-research/deduplicate-text-datasets)

## FineWeb2

Penedo ほか、*FineWeb2: One Pipeline to Scale Them All — Adapting Pre-Training Data Processing to Every Language*。2025年、査読あり（COLM、Spotlight）。 [文献ノード](../../Papers/unverified/paper-2025-fineweb2/paper.md) · [会議の採択一覧](https://colmweb.org/2025/AcceptedPapers.html) · [arXiv DOI](https://doi.org/10.48550/arXiv.2506.20920)

- FineWebの続きを言語ごとに検証した。モデルのサブワードtokenizerとは別に、近似除去・文字統計用の単語分割器を言語・文字体系に応じて選び、言語判定・文書統計の閾値も調整する。言語ごとに全体MinHashを掛け、代表文書にクラスタサイズを保持して、元の重複数とフィルタ除外率に応じた再重み付けを検討した。 [本文 §2・§4](https://arxiv.org/html/2506.20920#S4)
- 同じGemma tokenizerと1.46B Llama型を使い、設計用の9言語では29B token、調整に未使用の日本語を含む5言語では100B tokenで言語ごとにモデルを学習。14言語中11言語で既存の多言語コーパスの成績を上回った。日本語では表43の再尺度化後の平均がFineWeb2 21.8、CulturaX 18.0、HPLT2 13.6。評価は日常言語理解等が中心で、日本語テニスの希少用語や多言語を同時に学習した場合の効果は未確認。 [本文 §3・§5・付録A.10.2 表43](https://arxiv.org/html/2506.20920)
- 本Issueでは日英で同一の語数・句読点閾値を使う前に、言語別の抽出・除外誤りを点検する。日英混在ページ、短文、対訳表を監査に含め、MinHashの候補生成と学習token数でそれぞれ適切な分割器を使う。 [公式パイプライン](https://github.com/huggingface/fineweb-2) · [データと設定](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)

## Web収集のオプトアウトと専門知識

Fan ほか、*Can Performant LLMs Be Ethical? Quantifying the Impact of Web Crawling Opt-Outs*。2025年、査読あり（COLM、Spotlight）。 [文献ノード](../../Papers/unverified/paper-2025-web-crawling-opt-outs/paper.md) · [会議版](https://proceedings.colm.cc/paper_files/paper/2025/hash/efea55b42aef36c146592ce077b8734d-Abstract-Conference.html) · [arXiv DOI](https://doi.org/10.48550/arXiv.2504.06219)

- 収集済みスナップショットへ観測時点のrobots.txtを適用したデータと元のデータを比較した。1.5Bモデルをゼロから100B token学習した汎用評価10件の平均は、フィルタ適用42.8%、未適用42.5%。90B/1.6Tまで学習したcheckpointから10B/100B token追加した比較では、1.7T到達条件の医学評価に特定出典を含める効果が一貫して現れた。一般集計で差が小さくても専門領域は出典に依存する例。日本の個別資料の法的利用可否やテニスの影響はこの実験の範囲外。 [v2 §3・§5.1/5.3・表2〜3・付録A](https://arxiv.org/html/2504.06219v2)
- 本Issueでは取得条件の確認日・判定理由を出典単位で記録し、権利面で除外した出典が覆っていた知識セルを特定する。依存が集中したセルは利用可能な独立資料へ探索を戻す。公開実装・配布物は著者ページから確認できる。 [プロジェクト](https://data-compliance.github.io/) · [公式リポジトリ](https://github.com/swiss-ai/robots-txt-compliance)

## Leverage Score Sampling

Ma ほか、*Towards Scalable Data Diversification for Language Model Pretraining via Leverage Score Sampling*。2026年、査読あり（NeurIPS採択）。実験値はarXiv v1を参照。 [文献ノード](../../Papers/unverified/paper-2026-leverage-score-sampling/paper.md) · [公式採択ページ](https://neurips.cc/virtual/2026/poster/150922) · [arXiv DOI](https://doi.org/10.48550/arXiv.2609.32484)

- FineWeb型の処理をしたCommon CrawlとStarCoderDataで、埋め込みの分散を広げるleverage scoreによる選別を比較した。1.1B Llama 3.1型・60B token、選択率40%または50%。Webのみ、選択率40%の表2aでは、DCLM-fastTextがLevより一般言語7タスクの平均で高かった（50.21対48.91%）。コード評価のbits per byteはLevが低かった（2.5643対2.6677）。この両指標の傾向はWeb 70%＋選別済みコード30%でも残った。埋め込みの幾何学的多様性と、本Issueで必要な例外の実カバレッジの関係は未確認。 [v1 §3・§4.1〜4.2・表1〜2](https://arxiv.org/html/2609.32484v1)
- 本Issueでは全体の品質順で採用したときにどの資料種別・競技・トピックが減るかを測る。コードの削減傾向や成功した混合比をテニスへ数値転用する根拠はないため、既知の知識セルの保持を先に比較する。 [著者の選別実装](https://github.com/mazailin/LevDataDiversity)

## DataComp-VLM

Farina ほか、*DataComp-VLM: Improved Open Datasets for Vision-Language Models*。2026年、査読あり（NeurIPS採択）。実験値はarXiv v3を参照。 [文献ノード](../../Papers/unverified/paper-2026-datacomp-vlm/paper.md) · [公式採択ページ](https://neurips.cc/virtual/2026/poster/138991) · [arXiv DOI](https://doi.org/10.48550/arXiv.2606.28551)

- 160データセットを画像キャプション・テキストのみ・マルチモーダル文書・視覚指示の4種として比較した。InternViTとQwen2.5を新規projectorで接続する初回のマルチモーダル学習を、1B〜8B・6.25B〜200B tokenで比較。著者の既に選別されたプールでは更なる品質選別の利得が小さく、1Bの画像キャプション実験では上流選別済み比率25%→100%で追加フィルタの利得が+2.4→+0.6 ppに縮んだ。全プール共通閾値はデータソース間の割合も変えた。 [v3 §3.1〜3.3・§4.1・図3〜4](https://arxiv.org/html/2606.28551v3)
- 混合の比較ではテキスト15%・マルチモーダル文書5%を固定して画像キャプションと視覚指示の比率を変えた。4Bでは視覚指示の多い構成が6.25B token時点の最下位から25B時点の首位に変わり、2Bで言語バックボーンをQwen2.5-Instructにしても混合の順位傾向は近かった。別の最終比較で8B・200B tokenのCore 33タスク平均はDCVLM-Baseline 63.6%、FineVision 58.2%。視覚指示は画像付きで、既存のinstruct **VLM**をテキストだけでCPTしたときの映像認識・指示追従の変化は未確認。 [v3 §4.2〜4.3・§5 表3](https://arxiv.org/html/2606.28551v3)
- 本Issueの後続比較では選別・混合・学習token数を独立に扱い、既存モデルの映像理解を測る。テキスト内の「観測できる証拠」の記述は動画で実際に認識できるかを判定するための評価設計にも使える。 [公式学習・評価コード](https://github.com/mlfoundations/dcvlm) · [公開データ・モデル集](https://huggingface.co/collections/mlfoundations/dcvlm)

## 引用関係と小規模コーパスに移す条件

- FineWeb2はFineWebを直接継承し、英語のスナップショット内MinHashに対して、非英語の言語内グローバルMinHashと再重み付けを検証した。CuraWebはFineWeb・DCLMの抽出と選別を起点に完全一致・近似一致・意味的重複を組み合わせる。D4はMinHash済みのプールにSemDeDupを重ね、Leverage Score SamplingはFineWeb型の候補プールでDCLM分類器と多様性選別を比べた。どの手法を比べる場合も、先行処理と文書・発行体・言語の選外率を揃えて読む必要がある。 [FineWeb2 §4.3〜4.5](https://arxiv.org/html/2506.20920#S4) · [CuraWeb §2〜3](https://arxiv.org/html/2607.22662v1#S3) · [D4 §3](https://arxiv.org/html/2308.12284v1#S3) · [Leverage Score Sampling §4](https://arxiv.org/html/2609.32484v1#S4)
- DataComp-VLMはDCLMの比較設計を初回の画像・言語学習に広げ、追加フィルタの効果が候補プールの選別済み比率に依存することを示した。本Issueの候補は探索時点からソフトテニスを優先する。選別を厳しくする比較では同じ予算を満たすために、選外の資料追加や学習時の再利用が必要になり得る。候補集合と学習予算の両方を固定できるかを明記し、選別に使った費用を学習費用と併記する。 [DataComp-VLM §2・§4.1](https://arxiv.org/html/2606.28551v3) · [D4 §4.1〜4.3](https://arxiv.org/html/2308.12284v1#S4)
- モデル規模が重なる文献でも、予算は主にB〜T token、対象は汎用英語か画像・言語の混合学習。本Issueは数M〜数百M tokenの候補からソフトテニスを中心に日英の判別知識を組み、既存の2B〜27B級Video VLMへ追加学習する。閾値・混合比・得点差の外挿と、視覚上の転移・能力保持は未確認。今回の設計で移せるのは比較条件の固定、選外監査、出典と知識の分布計測である。 [#2750 §5.3・§6.3](https://github.com/Motoki0705/tennis-lab/issues/2750)
