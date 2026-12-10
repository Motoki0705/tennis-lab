# テニスVLMコーパスの先行研究　軸C

2026-12-02 確認。テニスの専門知識を継続事前学習（CPT）に取り込むため、原資料の教材化、章節の構成、自然文との混合、学習時のtoken選択を調べた。今回の工程はデータ整備と学習前検査まで。文献の数値は各研究の報告値であり、指定4モデルの映像認識、知識獲得、能力保持は未確認。設計判断は[提案一覧](axis-c-proposals.md)に置く。 [親 #2750 §5.3・進捗概要](https://github.com/Motoki0705/tennis-lab/issues/2750) · [担当 #3138](https://github.com/Motoki0705/tennis-lab/issues/3138)

## 起点文献

### Cosmopedia

- **書誌**　Ben Allal・Lozhkov・van Strien（2024）。Hugging Faceの技術記事、査読なし。 [書誌ノード](../../Papers/unverified/paper-2024-cosmopedia/paper.md) · [技術記事](https://huggingface.co/blog/cosmopedia)
- **方法・条件**　講義の目次とWeb記事を生成の種にし、Webを145クラスタに分け、112トピックを残した。読者層と形式を変え、Mixtral-8×7B-Instructで教材・記事・物語等を生成した。合成コーパスは3,000万件超、250億token、生成費用は1万H100 GPU時間超。`cosmo-1b`のカードではモデルは1.8B、学習データ300億token中250億が合成で、6周・延べ1,800億token。学習step数はカード内で二つの記載があり、確定値は未確認。 [生成工程](https://huggingface.co/blog/cosmopedia#technical-stack) · [モデルカード](https://huggingface.co/HuggingFaceTB/cosmo-1b#training-dataset)
- **効果・限界**　ARC・MMLU等でTinyLlama 1.1Bを上回った項目がある。モデル間比較には学習量・データの違いが含まれる。著者は似た導入文の反復と、歴史・数理の誤生成も観察した。v2ではBISAC由来の約34,000トピックを先に定め、関連Webページを検索して種を選んだ。1.8B・延べ80億tokenの形式比較では、検索後のWeb由来教材がキュレーション済み資料由来の教材に近い成績だった。v2の比較は技術記事の報告。 [v1の結果](https://huggingface.co/blog/cosmopedia#training-stack) · [v2のトピック設計と比較](https://huggingface.co/blog/smollm#from-cosmopedia-v1-to-v2)
- **再現実装・適用**　生成コード・データ・重みが公開されている。テニスでは競技・ルール版・既存ラベルに基づく目次を先に置き、クラスタは漏れや偏りの発見に使う。生成量を拡大する前に、少数の資料で読者と用途を変えて試し、導入文反復、出典一致、監査費用を測る。 [生成コード](https://github.com/huggingface/cosmopedia) · [データ](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia)

### FinePhrase

- **書誌**　Niklaus et al.（2026）、*How Can We Synthesize High-Quality Pretraining Data? A Systematic Study of Prompt Design, Generator Model, and Source Data*。COLM 2026査読採択。数値はarXiv v2。 [書誌ノード](../../Papers/unverified/paper-2026-finephrase/paper.md) · [COLM掲載](https://proceedings.colm.cc/paper_files/paper/2026/hash/d88f6f81e1aaf606776ffdd06fdf24ef-Abstract-Conference.html) · [DOI](https://doi.org/10.48550/arXiv.2604.13977)
- **方法・条件**　Webの同じ原資料からFAQ・表（本文の表と関連QA）・手順教材・数理問題を生成し、従来の要約・書き換えなどと比較。主実験はQwen 2アーキテクチャの1.2Bを初期化から210億tokenで学習。形式・生成器の比較はFineWeb-Edu高スコア層を原資料と混合先に使い、自然文と合成を50:50にした。サイズ比較は学習側500M〜6.2B、生成器270M〜27Bの範囲も検証。 [§2–3、Table 5](https://arxiv.org/html/2604.13977v2)
- **効果・限界**　英語12課題のmacroスコアで、DCLM 13.77に対し数理問題15.31、表14.83、FAQ 14.45、手順教材14.30。FAQは合成のみ13.12、混合14.45。既存の一般言語理解では自然文が優位な項目もある。混合率sweepでは60〜80%合成付近で平均が高かった。テンプレート遵守率が高くても同じ書き出しが集中した。1B級生成器で性能・費用のバランスが良い条件が多いが、複雑な書き換えでは4Bの改善例もある。公開版の4,860億tokenと最大約30倍の生成効率は、異なる生成器とデコード条件を含む比較。日本語の競技規則・打法の正確性や動画での転移は未確認。 [§4–7、Appendix E](https://arxiv.org/html/2604.13977v2)
- **再現実装・適用**　著者の生成フレームワーク、prompt、データが公開されている。ルールの例外はFAQ、紛らわしいsubtypeは比較表、動作・接触の順序は手順教材として、同じ検証済み知識から試作する。形式適合率、事実・条件保持率、反復率、合格資料当たりの費用を同時に見る。原資料と混合先の品質はそれぞれ監査する。 [生成コード・prompt](https://github.com/huggingface/finephrase) · [FinePhraseデータ](https://huggingface.co/datasets/HuggingFaceFW/finephrase)

### Beyond Rephrasing

- **書誌**　Tao et al.（2026）、*Beyond Rephrasing: Book-Level Organization Improves Synthetic Textbook Data for Mid-Training*。arXiv v2のプレプリント、査読採択は未確認。 [書誌ノード](../../Papers/unverified/paper-2026-beyond-rephrasing/paper.md) · [DOI](https://doi.org/10.48550/arXiv.2607.28109)
- **方法・条件**　分野taxonomyから検索し、取得した抜粋を埋め込みとKMeansでクラスタ化。階層目次を作って審査し、各節に関連抜粋10個を渡して生成し、章順に組む。約68.6万冊・320億tokenを生成。主比較は30B総／3B活性のMoEで中間学習2,000億token中160億（8%）の書籍部分だけを交換する。Llama 3 8Bでも総1,000億中80億を交換。Full・Splitは同一本文・同一tokenで文書境界を変え、RandomConcatは他の本の節を結合して文書長を合わせる。Rephraseは同一検索プール・読者および形式分布を揃えて個別文書を書き換える。packing時に文書境界でattentionと位置をリセット。 [§3–4、Appendix E–F](https://arxiv.org/html/2607.28109v2)
- **効果・限界**　主比較28課題の平均はFull 55.90、Split 54.88、RandomConcat 54.89、Rephrase 54.73、Natural Books 54.81。Llama 3 8BのFullはRandomConcatより0.86点高い。FullとSplitの差には境界リセットの減少も含まれ、長さを合わせた対照が隣接順の検討に効く。最終生成はFull約20,000、Rephrase約19,700 H20 GPU時間で、Fullはクラスタ要約にも約1,000時間を使った。各条件は学習1回で、報告された区間はベンチマーク間のばらつきに基づく。要素別比較はLLM採点。文書長の中央値は約44K tokenで、短い日英テニス教材・動画VLMへの転移は未確認。 [§4–8、Appendix G–I](https://arxiv.org/html/2607.28109v2)
- **再現実装・適用**　Appendix Bにprompt、Cに作例、Iに補足実装を提出した旨がある。実装の公開取得先と生成データの入手は未確認。社内検索コーパスと自然書籍の混合分は非公開。テニスでは前提・時系列・対比・例外を読める章節を構成し、出典を節と主張に結び付ける。同じ章を節単位でも書き出せるようにし、文書長・境界・隣接順の寄与を次段階の対照で調べる。 [Appendix B–C・I](https://arxiv.org/html/2607.28109v2)

### Rho-1

- **書誌**　Lin et al.（2024）、*Not All Tokens Are What You Need for Pretraining*。NeurIPS 2024査読済み。 [書誌ノード](../../Papers/unverified/paper-2024-rho-1/paper.md) · [出版DOI](https://doi.org/10.52202/079017-0914) · [会議論文](https://proceedings.neurips.cc/paper_files/paper/2024/file/3322a9a72a1707de14badd5e552ff466-Paper-Conference.pdf)
- **方法・条件**　清浄な対象データで参照LMを学習し、各位置の `現在LMの負の対数尤度 − 参照LMの負の対数尤度` が大きい順にlossを適用（Selective Language Modeling）。参照側のスコアを用意し、同じ入力文脈で未選択位置のlossをマスクする。TinyLlama 1.1BとMistral 7Bで数学OpenWebMathを約150億入力token、選択率60%・70%。一般条件はTinyLlama 1.1BでSlimPajama・StarCoderData・OpenWebMathを6:3:1、800億入力token。 [§2–3、Table 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/3322a9a72a1707de14badd5e552ff466-Paper-Conference.pdf)
- **効果・限界**　通常の全位置lossに対し、数学9課題のfew-shot平均は1.1Bで21.6→38.1、7Bで55.8→66.2。著者は一般15課題でも平均6.8%改善と報告。15B入力でloss対象は9B／10.5Bであり、入力tokenと計算量を記録する必要がある。数学条件で非選択tokenの損失が増加。参照分布と作成費用に依存し、テニスの稀な条件・例外が損失差で適切に拾えるかは未確認。 [Table 1、Figure 5、Appendix C](https://proceedings.neurips.cc/paper_files/paper/2024/file/3322a9a72a1707de14badd5e552ff466-Paper-Conference.pdf)
- **再現実装・適用**　著者リポジトリには重みと数学評価スクリプト・出力がある。参照学習・CPT全工程の公開実装は未確認。文書整備では章節の知識密度と根拠を評価し、lossの選択は計算予算・参照データ・能力保持を揃えられる段階の比較候補にする。 [著者リポジトリ](https://github.com/microsoft/rho)

### DoReMi

- **書誌**　Xie et al.（2023）、*DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining*。NeurIPS 2023査読済み。 [書誌ノード](../../Papers/unverified/paper-2023-doremi/paper.md) · [出版DOI](https://doi.org/10.52202/075280-3059)
- **方法・条件**　参照LMに対するドメイン別超過損失をGroup DROで抑えるようにproxyとドメイン重みを更新。平均した重みで学習データを再サンプルし、通常の次token予測で本学習する。参照・proxyはいずれも280M、本学習8Bで初期化から。The Pile 22ドメイン・200k stepとGLaM 8ドメイン・300k step。グローバルバッチ512、最大長1,024で各コーパス内の比較予算を統一した。 [§2–3、Appendix C](https://arxiv.org/html/2305.10429v4)
- **効果・限界**　The Pileの既定混合に対し、5課題のone-shot exact match平均が6.5点上がり、既定混合の精度に約1/2.6のstep数で到達。参照・proxy学習は8B学習の約8%のFLOPsを別途要した。ドメイン定義と参照モデルで重みが変わり、細分化し過ぎると少数サンプルの損失に重みが集中し得る。小規模コーパスや動画VLMに同じ重みを適用した効果は未確認。 [§3・6](https://arxiv.org/html/2305.10429v4)
- **再現実装・適用**　著者のPyTorch実装がある。競技・言語・知識カテゴリ・自然文/合成の内訳を文書数とtoken数で可視化し、少数カテゴリはcoverageも見る。学習なしの今段階では手で定めた層別割当と比較用manifestを用意する。 [DoReMi実装](https://github.com/sangmichaelxie/doremi)

### Demystifying Synthetic Data in LLM Pre-training

- **書誌**　Kang et al.（2025）、*Demystifying Synthetic Data in LLM Pre-training: A Systematic Study of Scaling Laws, Benefits, and Pitfalls*。EMNLP 2025 Main査読済み。 [書誌ノード](../../Papers/unverified/paper-2025-demystifying-synthetic-data/paper.md) · [出版DOI](https://doi.org/10.18653/v1/2025.emnlp-main.544)
- **方法・条件**　英語CommonCrawlを基準に、同じWeb文書を整文・QAへ書き換えた合成と、キーワードから目次を作り目次だけを渡して章を書く合成教科書（TXBK）を区別。主実験はMistral 7B Instructで生成し、合成を0/33/67/100%混合。Llama 3系100M〜3Bを初期化から学習、固定1Bのデータ量比較は10億〜2,000億token。評価はThe Pile等の英語14領域とWikitext-103の検証損失。 [§3–5、Appendix A–B](https://arxiv.org/html/2510.01631v1)
- **効果・限界**　書き換えは自然文との混合で有利、良好な比率は方式・モデル・予算依存。著者が報告する約30%は主に書き換えの損失比較。小規模側ではTXBKの良好な比率が5%未満の条件もあり、TXBKのみは自然文のみより悪化した。概要の5〜10倍は大きいtoken予算域で同じ検証損失に達する学習量の比較で、§4.1.3に外挿を含む。損失の比較範囲は英語テキスト。1世代の観察からの再帰学習や、出典に立脚した章節・動画精度への一般化は未確認。 [Figure 1・4、§7](https://arxiv.org/html/2510.01631v1)
- **再現実装・適用**　学習基盤Meta Linguaと論文のprompt・設定を確認。論文の完全なデータ・実行一式の公開は未確認。テニスでは合成物を出典付きで種類別に記録し、自然文を含む対照を残す。生成token・許諾・監査に要する費用も学習token数と併記する。 [Meta Lingua](https://github.com/facebookresearch/lingua) · [設定・prompt](https://aclanthology.org/2025.emnlp-main.544.pdf)

## 引用先と追加文献

<a name="wrap"></a>

### Rephrasing the Web（WRAP）

- **書誌・方法**　Maini et al.（2024）、*Rephrasing the Web: A Recipe for Compute and Data-Efficient Language Modeling*。ACL 2024 Long Papers査読済み。C4をWikipedia風の文やQA等へ書き換え、原文と概ね1:1でサンプル。128M・350M・1.3Bを初期化から学習。1.3Bの主設定は300k step、約1M token/batch。 [書誌ノード](../../citation_map/papers/cite-6b3762acd26abc53.md) · [出版DOI](https://doi.org/10.18653/v1/2024.acl-long.757) · [§3とTable 1](https://aclanthology.org/2024.acl-long.757.pdf)
- **効果・限界・再現実装**　1.3Bで一般理解8課題は全量C4 50.3に対し混合52.3、専門5課題は42.4→44.0。Table 1の実データ量はC4側170B、混合側85Bで、表中の数値は原文token量。英語C4からの学習で、生成自体の費用によって総費用の利得は変わる。論文にMegatron-LMの使用とpromptを記載。公開された専用学習コード・生成全文は未確認。 [§4–5、Appendix E・I](https://aclanthology.org/2024.acl-long.757.pdf)
- **適用**　原文と書き換えの両方を使う候補では、元資料が同じことを来歴に残し、同一予算比較の際に再出現の回数も測る。Demystifyingは同論文の手法を引き継ぎ、比率と評価目的を変えて検証した。 [Demystifying §3・5](https://arxiv.org/html/2510.01631v1)

<a name="entigraph"></a>

### Synthetic Continued Pretraining（EntiGraph）

- **書誌・方法**　Yang et al.（2025、初出2024）、*Synthetic Continued Pretraining*。ICLR 2025査読済み。QuALITYの265資料・約130万tokenからGPT-4 Turboで実体を抽出して関係を組み直し、4.55億合成tokenを生成。Llama 3 8B BaseをRedPajamaのreplayを併用して2周CPTし、原文CPTや反復リフレーズを対照にした。 [書誌ノード](../../citation_map/papers/cite-2beb2a991f7e5135.md) · [会議版](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html) · [本文 §2–4](https://arxiv.org/html/2409.07431)
- **効果・限界・再現実装**　出典本文を与えない4,609問・5-shotのQAで、元のBase 39.49%→56.22%。QAは学習材料となった文書の内容を問う。リフレーズ対照は3,800万合成tokenまでであり、4.55億tokenの対照比較は未確認。著者による事実確認は一部で、難しい資料の関係生成での誤りは残る。生成・学習・評価コードと合成コーパスが公開。 [§4・7](https://arxiv.org/html/2409.07431) · [著者実装](https://github.com/ZitongYang/Synthetic_Continued_Pretraining) · [生成データ](https://huggingface.co/datasets/zitongyang/entigraph-quality-corpus)
- **適用**　同じ知識でも「定義を問う」「紛らわしい事例の違いを説明する」など、使い方の異なる教材を作る候補。事例の関係は構成に使った各根拠を確認し、独立知識は重複をまとめて数える。 #2750の知識QAには独立出典も必要。 [#2750 §5.3.4、§6.3](https://github.com/Motoki0705/tennis-lab/issues/2750)

<a name="acer"></a>

### From Amateur to Master（ACER）

- **書誌・方法**　Neema et al.（2025）、*From Amateur to Master: Infusing Knowledge into LLMs via Automated Curriculum Learning*。参照版はarXiv v1、同版の査読採択は未確認。5分野でGemini 2.0 Flashに階層目次と難度別QAを生成させ、約3,200万合成tokenを作成。Llama 3.2 1B/3Bを教材と汎用replayの1:1でCPTし、教材・易しいQA・難しいQAの順などを比較した。 [書誌ノード](../../citation_map/papers/cite-201fed7ee99095a4.md) · [arXiv DOI](https://doi.org/10.48550/arXiv.2510.26336) · [§3–4、Appendix A.1](https://arxiv.org/html/2510.26336v1)
- **効果・限界・再現実装**　Llama 3.2 3Bの対象MMLU 5分野では最良の難度・読者順で平均約3点、順序を付けない条件でも2.5点改善。分野を頻繁に切り替えた条件は数学・統計等で他の順序より低かった。2e-5からのcosine decay、最大sequence長8,192で、初期値は事前学習済みテキストモデル。汎用replayもCosmopedia等を含み、1:1は教材とreplayの比率。生成器のアブレーションは未実施。論文に実験条件とpromptがあり、専用実装と全生成データの公開は未確認。 [§4–6、Appendix A.3・A.6](https://arxiv.org/html/2510.26336v1)
- **適用**　設計のcoverageを「定義を説明できる」「例外・対比を適用できる」に広げる参考。VLMで難度順の学習や同じ学習率を採用する根拠は未確認。Beyond Rephrasingの関連研究はACERとCosmopedia v2を引用し、検索資料から章を組む場合の境界条件を追加で検証した。 [Beyond Rephrasing §2・4](https://arxiv.org/html/2607.28109v2)

<a name="wrap-plus-plus"></a>

### WRAP++

- **書誌・方法**　Zhou et al.（2026）、*WRAP++: Web Discovery Amplified Pretraining*。EMNLP 2026 Main査読済み。WRAPの一文書の書き換えを、双方向リンク等で見つけたWikipediaの2文書に依存するQAへ拡張。英語FineWikiの84億tokenから約827億合成tokenを生成し、OLMo-3 7B／32Bのstage-1末尾からCPT。 [書誌ノード](../../citation_map/papers/cite-cb2c9173e14e1361.md) · [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1025/) · [§2–3](https://aclanthology.org/2026.emnlp-main.1025.pdf)
- **効果・限界・再現実装**　7Bの80億入力token時点で同予算のExtended WRAPにSimpleQAのpass@128で+1.95点。1,000億tokenの混合で6%を置換した別比較はSimpleQA 34.74→37.58、汎用12課題平均68.24→68.16。pass@128は複数回答からの正答回収であり、テニスの一回の分類精度への換算は未確認。リンクの豊富なWikipediaでの結果で、独立分割のリーク検出は本プロジェクトで必要。論文のAppendixにprompt・設定。生成データと専用コードの公開取得先は未確認。 [§3.3・4.6、Limitations、Appendix B・F](https://aclanthology.org/2026.emnlp-main.1025.pdf)
- **適用**　複数出典の比較は、同じ観測に対して競技や規則版で結論が変わる場合に絞って使う。根拠が異なるときの関係を残し、リンク関係だけで事実確認を終えない。WRAP++はWRAP、FinePhrase、EntiGraphを関連研究で参照している。 [WRAP++ §5](https://aclanthology.org/2026.emnlp-main.1025.pdf)

<a name="vfa"></a>

### Vision-Free Adaptation（VFA）

- **書誌・方法**　Li et al.（2026）、*VFA: Empowering Multilingual MLLMs via Vision-Free Adaptation*。ACL 2026 Long Papers査読済み。4B〜8Bの5 VLMで多言語100K例のテキストSFTを比較。ベースLLMで得た言語側更新をVLMへ合成し、元の視覚encoderとprojectorを維持する方法と、VLMへの直接テキストSFTを比較。報告設定は1 epoch、batch 128、学習率1e-5。 [共有の書誌ノード](../../citation_map/papers/cite-267940a1708b2283.md) · [出版DOI](https://doi.org/10.18653/v1/2026.acl-long.407) · [§3–4・Appendix A](https://aclanthology.org/2026.acl-long.407.pdf)
- **効果・限界・再現実装**　Qwen2.5-VL-7Bの多言語画像・テキスト6課題平均は元46.29、直接SFT 34.37、VFA 48.68。Idefics3の直接SFTは平均で改善を示すなどモデル・課題で方向が異なった。対象は言語・画像課題とSFTであり、次tokenのコーパスCPT、テニス動画、指定instruct checkpointで同じ効果は未確認。公開コードと使用データの所在は論文に記載。 [Table 2・3](https://aclanthology.org/2026.acl-long.407.pdf) · [著者実装](https://github.com/sustech-nlp/VFA)
- **適用**　言語更新だけでも視覚入力の使い方が変わり得る。後続の固定評価で知識QA、動画あり/なし、根拠の妥当性、汎用視覚・指示追従を測る。視覚モジュールの凍結、replay、更新量の制限は比較候補。モデル差分の合成は共有ベースと互換性の確認後に判断する。 [#2750 §5.3.1、§6.3](https://github.com/Motoki0705/tennis-lab/issues/2750)

## 条件をそろえて解釈する

- **教材の内容・隣接順・loss**　FinePhraseは生成本文の形式を変え、Beyond RephrasingのFull／Splitは同じ本文の境界と隣接順を変える。DoReMiはドメインを引く頻度、Rho-1は同じ入力内のloss対象を変える。比較したい要因ごとに対照が必要。テニスの検証済み知識密度とこれらのスコアが対応するかは未確認。 [FinePhrase §2–4](https://arxiv.org/html/2604.13977v2) · [Beyond Rephrasing §4–5](https://arxiv.org/html/2607.28109v2) · [DoReMi §2](https://arxiv.org/html/2305.10429v4) · [Rho-1 §2](https://proceedings.neurips.cc/paper_files/paper/2024/file/3322a9a72a1707de14badd5e552ff466-Paper-Conference.pdf)
- **混合比の移植**　FinePhraseは良質なWeb文書の形式変換を英語課題で、Demystifyingは未選別CCと合成を主に英語検証損失で、Beyond Rephrasingは大規模の中間学習で書籍の固定枠を評価する。EntiGraphとACERはより小さな知識資料を扱うが、初期値はテキストLMで知識QAが主。今回の2B・4B・27B級動画VLM、日英ソフトテニス中心の資料、未確定のCPT予算での最適比率・学習率・教材長は未確認。 [FinePhrase §7](https://arxiv.org/html/2604.13977v2) · [Demystifying §4–5](https://arxiv.org/html/2510.01631v1) · [Beyond Rephrasing §4](https://arxiv.org/html/2607.28109v2) · [EntiGraph §3–4](https://arxiv.org/html/2409.07431) · [ACER §4](https://arxiv.org/html/2510.26336v1)
