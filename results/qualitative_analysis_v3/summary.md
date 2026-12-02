# Qualitative analysis of the test predictions (v3)

Selected weight λ_dur = 0.125; mean ± sd over model seeds. Switch types and locations are assigned per position (see `examples/qualitative_analysis.py`). *Suspect* = one-word switch in a same-script pair that switches straight back (likely a language-label error).

## Successful predictions: recall by switch type

| Backbone | Switch type | Switches | Recall | Recall without suspect | Duration acc. |
|---|---|---:|---:|---:|---:|
| XLM-R | inter-sentential | 1290 | 0.975 ± 0.002 | 0.977 ± 0.003 | 0.771 ± 0.002 |
| XLM-R | intra-sentential | 6864 | 0.535 ± 0.006 | 0.602 ± 0.007 | 0.599 ± 0.004 |
| XLM-R | tag | 976 | 0.929 ± 0.007 | 0.938 ± 0.007 | 0.894 ± 0.038 |
| mBERT | inter-sentential | 1290 | 0.973 ± 0.013 | 0.977 ± 0.013 | 0.761 ± 0.011 |
| mBERT | intra-sentential | 6870 | 0.514 ± 0.010 | 0.589 ± 0.013 | 0.598 ± 0.003 |
| mBERT | tag | 970 | 0.929 ± 0.022 | 0.941 ± 0.023 | 0.868 ± 0.041 |

## Macro-average accuracy across switch types

Unweighted mean over switch types, so each type counts equally whatever its size. Switch accuracy at a true switch is its recall.

| Backbone | Types averaged | Switch recall | Switch recall without suspect | Duration acc. |
|---|---|---:|---:|---:|
| XLM-R | inter + intra | 0.755 ± 0.003 | 0.790 ± 0.003 | 0.685 ± 0.003 |
| XLM-R | inter + intra + tag | 0.813 ± 0.001 | 0.839 ± 0.002 | 0.755 ± 0.011 |
| mBERT | inter + intra | 0.743 ± 0.006 | 0.783 ± 0.008 | 0.679 ± 0.004 |
| mBERT | inter + intra + tag | 0.805 ± 0.011 | 0.836 ± 0.012 | 0.742 ± 0.012 |

## False alarms: precision and false-alarm rate by location

| Backbone | Location | Switches | Precision | Recall | False-alarm rate |
|---|---|---:|---:|---:|---:|
| XLM-R | sentence boundary | 1322 | 0.872 ± 0.005 | 0.971 ± 0.002 | 0.6147 ± 0.0293 |
| XLM-R | comma / other punctuation | 2041 | 0.685 ± 0.004 | 0.865 ± 0.005 | 0.2261 ± 0.0052 |
| XLM-R | inside a sentence | 5767 | 0.586 ± 0.007 | 0.483 ± 0.009 | 0.0387 ± 0.0018 |
| XLM-R | inside a word | 0 | 0.000 ± 0.000 | – | 0.0166 ± 0.0006 |
| mBERT | sentence boundary | 1322 | 0.873 ± 0.012 | 0.970 ± 0.014 | 0.6073 ± 0.0716 |
| mBERT | comma / other punctuation | 2016 | 0.686 ± 0.019 | 0.853 ± 0.036 | 0.2661 ± 0.0339 |
| mBERT | inside a sentence | 5792 | 0.603 ± 0.010 | 0.463 ± 0.004 | 0.0337 ± 0.0016 |
| mBERT | inside a word | 0 | 0.000 ± 0.000 | – | 0.0091 ± 0.0009 |

## Same-script vs cross-script pairs (F1)

| Backbone | Group | F1 | F1 without suspect |
|---|---|---:|---:|
| XLM-R | cross-script | 0.690 ± 0.001 | 0.690 ± 0.001 |
| XLM-R | same-script | 0.614 ± 0.002 | 0.630 ± 0.003 |
| mBERT | cross-script | 0.687 ± 0.006 | 0.687 ± 0.006 |
| mBERT | same-script | 0.611 ± 0.001 | 0.641 ± 0.004 |

## Row tag (SwitchLingua `cs_type`) vs per-switch type

Share of each row tag's switches by per-switch type (test targets).

| Row tag | Switches | inter-sentential | intra-sentential | tag | Suspect |
|---|---:|---:|---:|---:|---:|
| Extra-sentential / Tag switching | 2405 | 4% | 59% | 38% | 18% |
| Intrasentential | 3605 | 6% | 93% | 1% | 23% |
| Intersentential | 3120 | 32% | 67% | 1% | 26% |

## F1 by row tag

| Backbone | Row tag | F1 |
|---|---|---:|
| XLM-R | Extra-sentential / Tag switching | 0.706 ± 0.004 |
| XLM-R | Intersentential | 0.655 ± 0.006 |
| XLM-R | Intrasentential | 0.581 ± 0.003 |
| mBERT | Extra-sentential / Tag switching | 0.700 ± 0.008 |
| mBERT | Intersentential | 0.661 ± 0.003 |
| mBERT | Intrasentential | 0.575 ± 0.003 |

## Other tested weights (recall by switch type, all switches)

| Backbone | λ_dur | inter-sentential | intra-sentential | tag | macro (inter + intra) |
|---|---:|---:|---:|---:|---:|
| XLM-R | 1 | 0.993 ± 0.001 | 0.486 ± 0.021 | 0.937 ± 0.005 | 0.740 ± 0.011 |
| XLM-R | 0 | 0.981 ± 0.007 | 0.529 ± 0.014 | 0.933 ± 0.023 | 0.755 ± 0.008 |
| mBERT | 1 | 0.992 ± 0.002 | 0.466 ± 0.012 | 0.936 ± 0.014 | 0.729 ± 0.007 |
| mBERT | 0 | 0.975 ± 0.008 | 0.532 ± 0.009 | 0.927 ± 0.018 | 0.753 ± 0.008 |

## Examples: successful predictions (seed 42, highest-confidence, one per pair and group)

| Backbone | Group | Pair | p(switch) | True / predicted burst | Context (‖ = decision point) |
|---|---|---|---:|---|---|
| XLM-R | inter-sentential | Korean-English | 1.00 | long / long | … 매일 만 보 걷기를 시작했었다 , right ? ‖ 친구들과 함께 공원에서 산책하는 게 정말 … |
| XLM-R | inter-sentential | Hindi-English | 1.00 | medium / long | … ट्रेडिंग लिमिटेड के बारे में सुना है ? ‖ Al Maha Investment Fund PCC ने … |
| XLM-R | inter-sentential | French-English | 1.00 | long / long | … les médecins poseront des questions à l'avenir . ‖ You know , in English , … |
| XLM-R | inter-sentential | Vietnamese-English | 1.00 | long / long | … năm tuổi vừa được phát hiện ở Nam Cực không ? ‖ This discovery is changing our understanding … |
| XLM-R | inter-sentential | Spanish-English | 1.00 | long / long | … vida de todos en las últimas décadas . ‖ People rely on their devices for … |
| XLM-R | inter-sentential | Japanese-English | 1.00 | long / long | … 問題 どう し て い ます か ？ ‖ I mean , how do you … |
| XLM-R | intra-sentential | Italian-English | 1.00 | medium / medium | Durante la diretta del Grande Fratello ho ‖ visto come Beatrice Luzzi ha reagito … |
| XLM-R | intra-sentential | Philippines-English | 1.00 | medium / medium | Nabalitaan mo ‖ ba na naospital si Pope Francis … |
| XLM-R | intra-sentential | Spanish-English | 1.00 | long / medium | La tecnología ha ‖ cambiado la vida de todos en … |
| XLM-R | intra-sentential | French-English | 1.00 | medium / medium | … à de nouveaux défis . The world is ‖ watching how we respond , and … |
| XLM-R | intra-sentential | German-English | 1.00 | long / medium | Sie hat ‖ früher immer gesagt , dass Geschäfte … |
| XLM-R | intra-sentential | Korean-English | 1.00 | long / short | … 아이들이 안전하게 귀가할 수 있을지 걱정할 거야 , ‖ but the authorities will make sure … |
| XLM-R | tag | Korean-English | 1.00 | short / short | 내일 내가 새로운 연구를 발표할 거야 , ‖ you know ? |
| XLM-R | tag | Japanese-English | 0.99 | short / short | … いつ も 輝い て い た ね 、 ‖ right ? |
| XLM-R | tag | Chinese-English | 0.99 | short / short | … 又创新高 ， 这 真是太 令人 开心 了 , ‖ amazing ! |
| XLM-R | tag | Arabic-English | 0.99 | short / long | … ربما لا يقدرون هذا النوع من المخاطرة ، ‖ you know ? |
| XLM-R | tag | Vietnamese-English | 0.99 | short / short | … trung tâm dữ liệu trở nên khó khăn hơn trước đây , ‖ you know ? |
| XLM-R | tag | Hindi-English | 0.99 | short / short | … अपने देश के लिए जिम्मेदार होना चाहिए , ‖ right ? |
| mBERT | inter-sentential | Russian-English | 1.00 | long / long | … знаки могут столкнуться с переменами в работе . ‖ But for others , personal relationships … |
| mBERT | inter-sentential | Arabic-English | 1.00 | long / long | سيستشير مدربه الرياضي قبل اتخاذ القرار النهائي . ‖ He wants to make sure he … |
| mBERT | inter-sentential | Hindi-English | 1.00 | long / long | … शुल्क का असर भारतीय निर्यात पर पड़ेगा । ‖ But she also considered the potential … |
| mBERT | inter-sentential | French-English | 1.00 | long / long | … les médecins poseront des questions à l'avenir . ‖ You know , in English , … |
| mBERT | inter-sentential | Spanish-English | 1.00 | long / long | … vida de todos en las últimas décadas . ‖ People rely on their devices for … |
| mBERT | inter-sentential | Vietnamese-English | 1.00 | long / long | … tiến bộ trong công nghệ khiến ông cảm thấy ngạc nhiên . ‖ He especially enjoys learning about space … |
| mBERT | intra-sentential | Korean-English | 1.00 | medium / short | 요즘 기술의 발전이 정말 빠르다고 생각해요 , ‖ especially in the field of AI … |
| mBERT | intra-sentential | Chinese-English | 1.00 | long / short | … 美国 的 数据安全 能 不能 得到 保障 , ‖ so everyone is waiting to see … |
| mBERT | intra-sentential | Italian-English | 1.00 | medium / long | Questa mattina ho ‖ letto il post di Alessi Spidalieri … |
| mBERT | intra-sentential | Spanish-English | 1.00 | medium / long | Siempre he ‖ pensado que en el futuro , … |
| mBERT | intra-sentential | Japanese-English | 1.00 | medium / short | … いう の は 違い ます よ ね 、 ‖ everyone has responsibilities on the road … |
| mBERT | intra-sentential | French-English | 1.00 | long / long | Le procureur a ‖ requis une peine de prison avec … |
| mBERT | tag | Chinese-English | 1.00 | short / short | … 又创新高 ， 这 真是太 令人 开心 了 , ‖ amazing ! |
| mBERT | tag | Korean-English | 1.00 | short / short | … 재건될 수 있을지 상상하는 게 정말 흥미로웠어 , ‖ you know ? |
| mBERT | tag | Japanese-English | 1.00 | short / short | … の は うれしい こと だ よ ね , ‖ you know ? |
| mBERT | tag | Arabic-English | 1.00 | short / short | كل شيء ممكن يتغير في السوق بسرعة , ‖ right ? |
| mBERT | tag | Vietnamese-English | 0.99 | short / short | … mạng xã hội , nhìn thật ấm cúng luôn , ‖ you know ? |
| mBERT | tag | Hindi-English | 0.99 | short / short | … कैपिटल्स का प्रदर्शन ठीक - ठाक रहा , ‖ you know ? |

## Examples: false alarms (seed 42, highest-confidence, one per pair and group)

| Backbone | Group | Pair | p(switch) | True / predicted burst | Context (‖ = decision point) |
|---|---|---|---:|---|---|
| XLM-R | sentence boundary | Spanish-English | 0.99 | – / – | … misión ExoMars está avanzando con algunos cambios . ‖ Airbus Defence and Space will now … |
| XLM-R | sentence boundary | Korean-English | 0.99 | – / – | 어제 친구들이랑 스마트 글라스에 대해서 얘기했어 . ‖ 솔직히 , the new AirGo Vision … |
| XLM-R | sentence boundary | Chinese-English | 0.99 | – / – | … 也 會 試著 找到 合作 的 機會 。 ‖ 其實 ， 當他 說 『 他們 … |
| XLM-R | sentence boundary | German-English | 0.99 | – / – | … wieder ab , can you believe it ? ‖ It's like something out of a … |
| XLM-R | sentence boundary | Hindi-English | 0.99 | – / – | … तीन - तीन गोल से हराया था । ‖ यह देखकर Ruben Amorim ने कहा … |
| XLM-R | sentence boundary | Malay-English | 0.99 | – / – | … banyak yang perlu dibincangkan tentang negara ini . ‖ I noticed there are new policies … |
| XLM-R | comma / other punctuation | Korean-English | 0.99 | – / – | … Fortnite에서 Remix The Finale 이벤트가 있을 거야 , ‖ 그리고 Juice WRLD가 특별 출연할 거래 … |
| XLM-R | comma / other punctuation | Hindi-English | 0.99 | – / – | … के लिए एक यान लॉन्च किया है , ‖ जो विज्ञान की दुनिया में एक … |
| XLM-R | comma / other punctuation | Japanese-English | 0.99 | – / – | … 株価 が 今日 すごく 上がっ た ね 、 ‖ まるで " to the moon " … |
| XLM-R | comma / other punctuation | Vietnamese-English | 0.99 | – / – | … việc ứng phó với những tình huống bất ngờ như vậy , ‖ vì safety precautions là điều rất … |
| XLM-R | comma / other punctuation | Arabic-English | 0.98 | – / – | … East في نيويورك وكان الجو حماسي جدًا ، ‖ والناس there were super inspiring ! … |
| XLM-R | comma / other punctuation | Chinese-English | 0.98 | – / – | … 直播 ， 这种 节目 真的 很 有意思 ， ‖ 尤其 是 他们 邀请 了 很多 … |
| XLM-R | inside a sentence | Italian-English | 0.99 | – / – | … ancora incerto . Energy - efficient solutions are ‖ on the rise . |
| XLM-R | inside a sentence | Philippines-English | 0.99 | – / – | … I remember , my first computer was a ‖ big , bulky desktop na sobrang … |
| XLM-R | inside a sentence | German-English | 0.99 | – / – | … mich schon auf das nächste Derby . I ‖ am curious how Berlin will defend … |
| XLM-R | inside a sentence | Chinese-English | 0.99 | – / – | … Flash 的 新 资讯 ， 因为 这个 AI ‖ model 的 功能 真的 很 强大 … |
| XLM-R | inside a sentence | Malay-English | 0.99 | – / – | … baharu ni . Maybe we can organize a ‖ talk about it . |
| XLM-R | inside a sentence | Spanish-English | 0.98 | – / – | … . Have you ever seen him miss a ‖ sale ? |
| mBERT | sentence boundary | French-English | 1.00 | – / – | … révolutionner notre façon de produire de l'énergie . ‖ Imagine the power we could harness … |
| mBERT | sentence boundary | Korean-English | 1.00 | – / – | 크리스티안 풀턴이 캔자스시티 치프스와 계약을 맺을 예정이다 . ‖ 두 해 동안 2 , 000만 … |
| mBERT | sentence boundary | Hindi-English | 1.00 | – / – | … तीन - तीन गोल से हराया था । ‖ यह देखकर Ruben Amorim ने कहा … |
| mBERT | sentence boundary | Chinese-English | 1.00 | – / – | … 强调 要 增强 区域 发展 的 活力 。 ‖ 我会 继续 努力 ， 为 实现 … |
| mBERT | sentence boundary | Spanish-English | 1.00 | – / – | … misión ExoMars está avanzando con algunos cambios . ‖ Airbus Defence and Space will now … |
| mBERT | sentence boundary | Russian-English | 1.00 | – / – | … это позволяет повысить уровень безопасности и контроля . ‖ Все экзаменационные процессы теперь будут more … |
| mBERT | comma / other punctuation | Russian-English | 1.00 | – / – | … Париже многие спортсмены столкнулись с неожиданной проблемой — ‖ более 100 медалей оказались бракованными . … |
| mBERT | comma / other punctuation | Arabic-English | 1.00 | – / – | دايمًا أقول لنفسي إن الرياضة مهمة , ‖ بس honestly , I need more … |
| mBERT | comma / other punctuation | Vietnamese-English | 0.99 | – / – | … việc ứng phó với những tình huống bất ngờ như vậy , ‖ vì safety precautions là điều rất … |
| mBERT | comma / other punctuation | Korean-English | 0.99 | – / – | … 미래에 James Webb Telescope의 데이터를 분석할 거예요 , ‖ 그리고 maybe she'll discover new details … |
| mBERT | comma / other punctuation | Cantonese-English | 0.99 | – / – | 呢 個 節目 新一回 賽制 好 刺激 , ‖ 35 位 選手分成 7 組 , … |
| mBERT | comma / other punctuation | Hindi-English | 0.99 | – / – | … हिन्दुओं पर लगातार हमले कर रहे हैं , ‖ और honestly , it breaks my … |
| mBERT | inside a sentence | French-English | 0.99 | – / – | Lorsque la police ‖ a arrêté le suspect en Suisse … |
| mBERT | inside a sentence | Philippines-English | 0.99 | – / – | Alam ‖ ko na hindi madali ang magpatakbo … |
| mBERT | inside a sentence | Malay-English | 0.99 | – / – | … baharu ni . Maybe we can organize a ‖ talk about it . |
| mBERT | inside a sentence | Italian-English | 0.99 | – / – | … parlato con la squadra dopo la vittoria e ‖ ha sottolineato l'importanza della disciplina , … |
| mBERT | inside a sentence | Cantonese-English | 0.99 | – / – | 你 有冇 睇 YouTube 頻道 mandies ‖ kwok 肥蛙 嘅 新 影片 ？ |
| mBERT | inside a sentence | Arabic-English | 0.99 | – / – | … Creations . هذا القرار ممكن يدمر علاقاته بس ‖ هو مصر على السلطة . |

## Examples: missed switchs (seed 42, highest-confidence, one per pair and group)

| Backbone | Group | Pair | p(switch) | True / predicted burst | Context (‖ = decision point) |
|---|---|---|---:|---|---|
| XLM-R | inter-sentential | Cantonese-English | 0.03 | long / short | 有 呀 ！ ‖ It's such a classic , especially … |
| XLM-R | inter-sentential | Italian-English | 0.04 | medium / short | Ho appena letto l'articolo sull'iPhone 16 . ‖ The new features seem really impressive … |
| XLM-R | inter-sentential | Japanese-English | 0.05 | long / long | … いう 研究 が ある ん だ って 。 ‖ It's interesting how a regular painkiller … |
| XLM-R | inter-sentential | Korean-English | 0.08 | medium / long | iOS 18 . ‖ 4가 곧 출시될 거야 . I … |
| XLM-R | inter-sentential | Vietnamese-English | 0.14 | long / long | … nghĩ liên lạc trong không gian chỉ sử dụng sóng radio . ‖ But after reading , he realized … |
| XLM-R | inter-sentential | Malay-English | 0.14 | short / short | … di universiti , kami belajar tentang immunology . ‖ Tapi , I never thought T … |
| XLM-R | intra-sentential | Japanese-English | 0.00 | short / long | … really excited about the new collaboration between DIC ‖ 株式 会社 and 国際 文化 会館 … |
| XLM-R | intra-sentential | Cantonese-English | 0.00 | short / short | … 盃 真係 好 精彩 。 The young star ‖ 張子宇 is really making waves with … |
| XLM-R | intra-sentential | French-English | 0.00 | long / short | … pour le nouveau projet , mais je vais ‖ definitely need some coffee to stay … |
| XLM-R | intra-sentential | Russian-English | 0.00 | medium / long | … know , I was really excited to see ‖ Катя в красном платье . |
| XLM-R | intra-sentential | Chinese-English | 0.00 | short / short | 中国 ‖ U20 男足 这次 主场 作战 ， … |
| XLM-R | intra-sentential | Vietnamese-English | 0.00 | short / short | … could help improve quality of life for lung ‖ disease patients . |
| XLM-R | tag | Chinese-English | 0.00 | short / long | … that it's actually a sister series to 《 ‖ 装腔 启示录 》 , which explains … |
| XLM-R | tag | Russian-English | 0.01 | short / short | Эксперты удивлены , ‖ right ? |
| XLM-R | tag | Cantonese-English | 0.04 | short / short | … 時候 ， 我 就 聽 到 一 個 ‖ business podcast ， 內容 真係 好 … |
| XLM-R | tag | Malay-English | 0.05 | short / short | … tentang manfaat tidur yang cukup . Interesting , ‖ kan ? |
| XLM-R | tag | French-English | 0.06 | short / short | … market so strongly with over 25 , 000 ‖ registrations ! |
| XLM-R | tag | German-English | 0.10 | short / short | Ich werde später noch mehr darüber erfahren , ‖ you know ? |
| mBERT | inter-sentential | German-English | 0.01 | medium / long | Der Sieg gegen den FC St . ‖ Pauli war ein großer Erfolg . … |
| mBERT | inter-sentential | Korean-English | 0.03 | medium / long | 요즘 ASUS Vivobook Go 15 . ‖ 6인치 노트북이 진짜 핫하네 , right … |
| mBERT | inter-sentential | Cantonese-English | 0.03 | long / short | 有 呀 ！ ‖ It's such a classic , especially … |
| mBERT | inter-sentential | Arabic-English | 0.09 | long / short | … just to take control of Forrester Creations . ‖ هذا القرار ممكن يدمر علاقاته بس … |
| mBERT | inter-sentential | Italian-English | 0.09 | medium / medium | … per creare una riserva nazionale di bitcoin . ‖ È interessante vedere come ormai il … |
| mBERT | inter-sentential | Vietnamese-English | 0.10 | long / long | … nghĩ liên lạc trong không gian chỉ sử dụng sóng radio . ‖ But after reading , he realized … |
| mBERT | intra-sentential | Cantonese-English | 0.00 | short / short | 全球 ‖ PS 玩家 真係 唔 高興 ， … |
| mBERT | intra-sentential | Hindi-English | 0.00 | long / long | मैं भविष्य में इस चुनाव में भाग लूंगा ‖ because I want to make a … |
| mBERT | intra-sentential | Russian-English | 0.00 | short / long | Эксперты считают , что новый пикап ‖ Tasman может стать популярным среди любителей … |
| mBERT | intra-sentential | Arabic-English | 0.00 | short / long | بعد ما قريت عن قرار القاضي ‖ Boasberg في المحكمة الفيدرالية ، حسيت … |
| mBERT | intra-sentential | Japanese-English | 0.00 | short / short | … 、 人工 衛星 を 利用 し た 干渉 ‖ SAR 解析 が 地盤 沈下 や … |
| mBERT | intra-sentential | French-English | 0.00 | medium / long | … les pompiers qui sont parvenus à faire recracher ‖ le morceau de banane . Their … |
| mBERT | tag | Russian-English | 0.01 | short / long | … версию A3 , я был приятно удивлен , ‖ honestly ! |
| mBERT | tag | Malay-English | 0.01 | short / short | … tentang manfaat tidur yang cukup . Interesting , ‖ kan ? |
| mBERT | tag | German-English | 0.03 | short / short | Die Folge war total spannend , ‖ you know ? |
| mBERT | tag | Italian-English | 0.05 | short / short | Finalmente qualcuno ci pensa , ‖ you know ? |
| mBERT | tag | Arabic-English | 0.08 | short / medium | … Studios أعلنت عن جميع مسلسلاتها على Disney + ‖ لعام 2025 . |
| mBERT | tag | Japanese-English | 0.08 | short / short | 新しい アルバム 『 ‖ GOLD 』 も 発売 さ れ … |
