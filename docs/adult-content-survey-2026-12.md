# AI 成人內容模型調查（2026-12-16）

> 範圍：只看「虛構成年角色、合法」的成人內容在產業與法規上的現況，作為 Theama 的風險與政策參考。
> 本文件是研究報告，**不含任何成人內容，也不構成法律意見**；涉及上線、金流或特定司法管轄區時，請找當地律師確認。
> 資料以 2026-12-16 前可取得的公開報導與官方頁面為準，來源列於各節與文末。

## TL;DR

1. **開源影片模型（含 Wan 2.1/2.2）在釋出後幾乎立刻被社群拿去做成人 LoRA**，而且同一批工具也被用來做未經同意的真人深偽，甚至未成年性虐待內容。這是 2025–2026 年監管收緊的主因。
2. **授權層面**：Wan 2.2 是 Apache-2.0，本身沒有「禁止成人內容」條款，只在 model card 要求使用者自負責任、不得違法或傷害他人。限制主要來自**法律、金流、託管平台**，不是授權。相對地，Stability AI 的 AUP 明確禁止性行為內容；FLUX 禁止寫實真人性化與未成年相關內容，且條款延伸到衍生模型；HunyuanVideo 授權在歐盟、英國、南韓不適用。
3. **大型商業平台**：OpenAI 的「成人模式」從 2025-12 一路延期到 2026（年齡預測準確度不足）；xAI Grok 的 Spicy Mode 在 2026-01 引發全球監管風暴，被迫限縮與地理封鎖。主流平台的共同底線是：**未成年、真人未經同意、違法內容永遠禁止**，成年虛構內容只在年齡驗證後開放。
4. **法規在 2026 年明顯變硬**：美國 TAKE IT DOWN Act（2026-05-19 起 FTC 執法，48 小時下架）、英國 Crime and Policing Act 2026（製作或提供「親密影像生成工具」最高 3 年）、歐盟 AI Act 第 50 條（2026-08-02 起標示 AI 生成內容，舊系統過渡期到 2026-12-02）、台灣刑法 §319-4（不實性影像，最高 5 年，營利 7 年）。
5. **金流是實際上最硬的閘門**：Civitai 在 2025-05 被信用卡收單機構切斷，被迫改用加密貨幣與禮物卡；Steam、itch.io 在 2025 年因支付業者壓力下架成人遊戲。Mastercard 2021 年起要求成人商家有年齡/身分/同意文件、上架前審核、7 個工作天處理申訴。
6. **對 Theama 的建議**：維持「通用、SFW 預設」定位，**不訓練、不發布、不宣傳成人用途的權重或 LoRA**；但即使不做成人內容，也要把「未成年防護、真人深偽防護、AI 生成標示、資料過濾」做進資料管線與發布流程，因為開源影片模型會被當成濫用工具來追責（見第 5 節）。

---

## 1. 現況：模型、商業平台、開源社群

### 1.1 開源基礎模型被二次微調是常態

- **Wan 2.1（2025-02）**：Alibaba 釋出後約 24 小時內就被成人社群採用，並出現專用 LoRA；同篇報導指出，一個專門製作真人未經同意性影像的 Telegram 群組也在推崇它。（404 Media, 2025-02-27）
- **Wan 2.2（2025-07 起）**：Hugging Face 與 Civitai 封存站上可以找到大量標示 NSFW 的 Wan 2.2 LoRA 與「通用 NSFW 微調」，包含 TI2V-5B 版本。這代表 Theama 主幹本身已有成熟的成人微調生態，**Theama 不需要也不應該參與**。
- **學術觀點**：2025-12 的論文〈Video Deepfake Abuse: How Company Choices Predictably Shape Misuse Patterns〉（arXiv 2512.11815）主張少數能力強、資料未過濾、缺乏後訓練防護的開源影片模型，已成為 AI 未經同意性影像（含 AI CSAM）的主要工具；並認為**開發者若釋出時不做資料策展與防護，屬於可預見的傷害貢獻**。這個論述正被監管者採用。
- **影像模型社群**：SDXL 系衍生模型與各種動漫風格微調仍是成人圖像的主流底座（社群常識，本次未逐一重新核對）。

### 1.2 模型分享平台：Civitai 的轉折

- 2025-05：因為支付業者壓力，Civitai 禁止真人肖像內容（呼應 TAKE IT DOWN Act 與歐盟 AI Act），並禁止多種極端題材。
- 2025-05-23：仍被信用卡收單機構切斷，改用加密貨幣（USDC、USDT、ETH 等）與禮物卡。（Decrypt）
- 2026-01：史丹佛與印第安納大學研究 Civitai 的「懸賞」功能，發現深偽請求約 90% 針對女性、86% 是 LoRA、約 92% 的深偽懸賞有人得標，每件約 0.5–5 美元；禁令前的請求與作品仍可取得。（MIT Technology Review, 2026-01-30）

### 1.3 大型商業平台

| 平台 | 成人內容立場（2026-12） | 重點 |
|---|---|---|
| OpenAI ChatGPT | 宣布「經驗證成人可使用情色內容」（2025-10），但成人模式在 2025-12 與 2026-03 兩度延期 | 延期原因之一是年齡預測準確度不足；即使開放，未成年、違法、未經同意內容仍禁止 |
| xAI Grok Imagine | 2025-08 推出付費 Spicy Mode | 2026-01 爆出大量真人「脫衣」與疑似未成年內容；印尼、馬來西亞封鎖，英國 Ofcom 介入，加州檢察長調查；X 改為付費限定並在違法地區地理封鎖 |
| Stability AI | 2026-09-30 生效的 AUP 禁止性行為、性暴力、NCII、CSAM | 這是對開源權重使用者的契約限制 |
| Black Forest Labs（FLUX） | 禁止寫實真人性化、NCII、CSAM、任何未成年性化描繪 | 明確延伸到 FLUX 衍生模型 |
| Google、Midjourney、Runway、Kling 等主流服務 | 依公開政策一律禁止露骨性內容（本次未逐一重新核對） | — |

另有一批專做成人 AI 圖像或伴侶聊天的 SaaS。網路上大量「排行」頁面屬於 SEO 垃圾內容，可信度低，本報告不列名推薦。

---

## 2. 基礎模型授權對成人用途的限制

| 模型 | 授權 | 成人用途的限制 | 對 Theama |
|---|---|---|---|
| **Wan 2.2（TI2V-5B / A14B）** | Apache-2.0 | 授權本身沒有內容條款；model card 要求使用者自負責任，不得散布違法內容、傷害個人或群體、散布惡意個資、針對弱勢族群 | 授權允許，但不代表合法或可行；法律、金流與平台規則才是限制 |
| DAC 44.1kHz | MIT | 無內容條款 | 同上 |
| HunyuanVideo | Tencent Community License | **歐盟、英國、南韓不適用**；月活超過 1 億需另外授權；AUP 禁止剝削未成年、未經同意冒用他人、未揭露 AI 生成 | 與 Theama「全棧 Apache/MIT」紅線不合 |
| Stable Diffusion 系列 | Stability 授權 + AUP | 明確禁止性行為內容與 NCII、CSAM | 不相容 |
| FLUX（BFL） | FLUX 授權 + Usage Policy | 禁止寫實真人性化、未成年；衍生模型也適用 | 不相容 |
| MiniMax H3、LTX-2.x 等 | Community License | 已在 `docs/license-risks.md` 排除 | 維持排除 |

**重點**：Apache-2.0 不會替 Theama 擋任何事，責任全部落在專案與下游使用者身上。這也是監管者（見第 4 節英國條文）和研究者（見 1.1）要求**開發者自己做防護**的原因。

---

## 3. 業界安全機制

### 3.1 防止看起來像未成年人的內容（最重要的紅線）

- **規模**：IWF 2025 年偵測到 3,440 支 AI 生成的兒少性虐待影片，前一年只有 13 支；超過一半屬於最嚴重的 A 級。（CBS News, 2026-01-16）
- **法律**：多數司法管轄區把「看起來像未成年」的合成性內容同樣視為違法，不論角色是否虛構、是否宣稱已成年。動漫風格、身形、制服、場景都可能構成問題。
- **常見做法**：
  1. **訓練資料**：去除所有未成年相關影像與成人內容的交集；用年齡估計器與 NSFW 分類器雙重過濾；對已知 CSAM 做 hash 比對（例如 PhotoDNA 或 Thorn Safer 這類服務）。
  2. **生成端**：prompt 過濾（年齡、校園等詞彙）、輸出端用年齡估計與 NSFW 分類器聯合判斷，任何「可能未成年 + 性暗示」直接阻擋。
  3. **通報**：美國依法向 NCMEC 通報，英國向 IWF，台灣依兒少性剝削防制條例處理。
- **開源模型的難處**：權重一旦釋出，生成端過濾可以被移除，所以**資料端策展與「概念移除」是唯一能隨權重一起散布的防護**（呼應 arXiv 2512.11815 的建議）。

### 3.2 防止未經同意的真人深偽

- **美國 TAKE IT DOWN Act**：2025-05-19 簽署，FTC 自 2026-05-19 起執法。社群、訊息、影像或影片分享平台必須提供清楚的通報下架流程，收到有效請求後 48 小時內移除內容與已知的相同副本；每次違規民事罰款最高 53,088 美元。涵蓋真實影像與 AI「數位偽造」。（FTC）
- **英國**：Data (Use and Access) Act 2025 把「製作或要求製作深偽親密影像」入罪；**Crime and Policing Act 2026 第 99 條把「製作、提供或要約提供親密影像生成工具」入罪，最高 3 年**，只有能證明已採取一切合理防範的同意型用途可以抗辯。（GOV.UK 2026-09 factsheet）
- **台灣刑法 §319-4**（2023-02 修正）：意圖散布而以電腦合成等技術製作他人不實性影像，足以生損害者，處 5 年以下有期徒刑、拘役或 50 萬元以下罰金；散布者同罰；意圖營利或販賣者處 7 年以下、併科 70 萬元以下罰金。
- **業界做法**：禁止上傳真人參考圖生成性內容、人臉比對名人/公眾人物黑名單、真人肖像 LoRA 禁令（Civitai 2025-05）、被描繪者下架通道。

### 3.3 年齡驗證

- **美國**：最高法院 2025-06-27 在 *Free Speech Coalition v. Paxton* 維持德州成人網站年齡驗證法，為各州立法開了綠燈，已有多州採行類似規定（確切州數本次未重新核對）。
- **英國**：Online Safety Act 要求色情服務在 2025-07-25 前導入「高度有效的年齡保證」；Ofcom 已調查數十個網站，並在 2025-12 對 AVS Group 罰款 100 萬英鎊。
- **OpenAI 的例子**顯示，「年齡預測」本身準確度不足，平台最後仍需要身分或第三方驗證。

### 3.4 金流與平台政策

- **Mastercard（2021 起）**：收單銀行必須確認成人內容商家具備下列機制：所有被描繪者與上傳者的年齡與身分文件、明確且有紀錄的同意、上架前審核、7 個工作天內處理違法或未經同意內容的申訴、被描繪者可申請下架。
- **2025 年的連鎖反應**：Steam 新增「違反支付業者規則即禁止」條款，itch.io 大規模下架成人內容；Civitai 失去信用卡收單。AI 生成內容沒有「真人演員同意書」，在這套框架下特別難通過審核。
- **歐盟 AI Act 第 50 條**：2026-08-02 起，生成式 AI 提供者須對輸出做機器可讀標示，部署者須標示深偽；2026-08-02 前已上市的系統過渡期到 2026-12-02。行為準則（Code of Practice）在 2026-06-10 發布，屬自願簽署。

---

## 4. 法規重點時間表

| 日期 | 事件 |
|---|---|
| 2023-02 | 台灣刑法 §319-1 至 §319-4 性影像專章修正 |
| 2025-05-19 | 美國 TAKE IT DOWN Act 簽署 |
| 2025-05-23 | Civitai 失去信用卡收單 |
| 2025-06-27 | 美國最高法院 FSC v. Paxton 維持年齡驗證法 |
| 2025-07-25 | 英國 OSA 色情服務年齡保證上路 |
| 2025-12 / 2026-03 | ChatGPT 成人模式兩度延期 |
| 2026-01 | Grok 深偽風暴、多國封鎖與調查 |
| 2026-05-19 | FTC 開始執法 TAKE IT DOWN Act |
| 2026-08-02 | 歐盟 AI Act 第 50 條適用 |
| 2026-09 | 英國 Crime and Policing Act 2026（親密影像生成工具入罪） |
| 2026-12-02 | 歐盟第 50 條舊系統過渡期結束 |

---

## 5. 對 Theama 的意義與風險

### 5.1 風險評估

| 風險 | 程度 | 說明 |
|---|---|---|
| 被當成「親密影像生成工具」 | **高（英國）** | 如果 Theama 發布或宣傳成人能力、或釋出 NSFW LoRA，可能落入英國第 99 條範圍；開源不是豁免理由 |
| 下游 NSFW 微調後被追責 | 中 | Wan 2.2 生態已有大量成人微調，Theama 若資料未策展、無任何防護，會被研究者與媒體點名（參考 arXiv 2512.11815 的「可預見傷害」論述） |
| 訓練資料混入成人或未成年內容 | **高** | 一旦資料集含疑似 CSAM，問題已經不是授權而是刑事；網路爬取資料特別危險 |
| 託管或示範站的平台義務 | 中 | 若 Theama 提供線上 demo 或分享功能，可能屬 TAKE IT DOWN Act 的 covered platform，須有 48 小時下架流程 |
| 金流、主機、託管平台下架 | 中 | Hugging Face、GitHub、RunPod 等都有自己的 AUP；成人定位會讓贊助、雲端資源更難取得 |
| 歐盟 AI 生成標示 | 中 | 若在歐盟提供生成服務，需要機器可讀標示（如 C2PA metadata 或浮水印） |
| 授權 | 低 | Wan 2.2 與 DAC 都是 Apache/MIT，授權本身不構成障礙 |

### 5.2 建議（依優先順序）

1. **維持「通用、SFW 預設」定位**：Theama 不訓練、不發布、不宣傳成人用途的權重、LoRA 或 demo。這是成本最低、風險最小的選項，也與既有的「乾淨授權」紅線一致。
2. **資料管線加入安全過濾**（與既有授權驗證器並列，在真實資料訓練前完成）：
   - NSFW 分類器 + 年齡估計器雙重過濾，任何「可能未成年」影像一律排除；
   - 已知 CSAM hash 比對；
   - 真人肖像與名人的處理規則；
   - data card 記錄過濾版本與排除數量。
3. **發布流程**：model card 加入 AUP（禁止未成年、真人未經同意、違法內容），並說明資料過濾做法；考慮在推論程式碼預設啟用輸出端安全檢查。
4. **AI 生成標示**：在推論輸出加入 C2PA metadata 或隱形浮水印（呼應歐盟第 50 條）。
5. **若未來要提供線上服務**：先建立 TAKE IT DOWN 下架流程、濫用通報管道，並依服務地區評估年齡驗證。
6. **若 Tony 未來真的想做成人用途**：建議做成獨立實體、獨立品牌，具備完整年齡驗證、Mastercard 等級的內容控管、地區封鎖，並先找律師。**不建議放進 Theama 主線。**

### 5.3 建議後續工作（給 Kimi 或後續執行緒）

- [x] P0：資料管線兩道過濾已實作（`src/theama/data/safety.py`、`scripts/annotate_safety.py`、`check_av_manifest.py --require-safety-flags`）。`nsfw` 或 `minor_present` 為 true 的資料列在載入時就被拒絕；真實資料訓練前必須兩個旗標都篩成 false。還缺一個乾淨授權（Apache/MIT）的影像分類器 plug-in，目前只有字幕關鍵字篩選與人工標註。
- [ ] P1：model card AUP 範本（`docs/` 或 `MODEL_CARD.md`）。
- [ ] P1：推論輸出 C2PA metadata 的可行性評估。
- [ ] P2：若做 demo，加上濫用通報與 48 小時下架流程。

---

## 6. 個案：SulphurAI/Sulphur-2-base（2026-12-16 查核）

> 只看公開頁面、Hugging Face API 中繼資料、`README.md` 與 `LICENSE.txt` 文字；**未下載權重，也沒有生成任何內容**。

| 項目 | 查到的內容 |
|---|---|
| 是什麼 | 自稱「uncensored（無審查）」的影片生成模型，支援 T2V 與 I2V，以 ComfyUI workflow 與 Diffusers 格式發布 |
| 基礎模型 | **Lightricks/LTX-2.3**（HF 中繼資料 `base_model`；README：“based on LTX 2.3”）。附帶的 distill LoRA 檔名寫著 `ltx-2.3-22b`，可見影片主幹是 LTX-2.3 22B 系列 |
| 「9B / qwen35」 | HF 頁面顯示的 9B 與 `qwen35` 架構，來自附帶的 **prompt enhancer**：一個 Qwen3.5 架構（`Qwen3_5ForConditionalGeneration`）的多模態模型 GGUF。另有一個 `prompt_enhancer_uncensored` 版本。這不是影片模型本身的參數量 |
| 檔案 | `sulphur_dev_bf16` / `sulphur_dev_fp8mixed` / `sulphur_distil_bf16` 全模型、rank-768 LoRA、實驗 LoRA、distill LoRA、prompt enhancer、4 個 workflow |
| 時間與熱度 | 2026-05-03 建立，2026-08-05 最後更新；未設 gated；近一個月約 7.5 萬次下載、約 2.2k likes；HF 上已有大量第三方重新上傳的鏡像 |
| 授權 | repo 內附 **LTX-2 Community License Agreement（2026-01-05）**；模型卡本身沒有寫授權名稱。LTX-2 授權明定：微調權重屬於「Derivatives of LTX-2」，受同一授權約束 |
| 訓練資料 | **完全未揭露**：沒有資料集、來源、授權、篩選方式或年齡/同意查核的說明。README 只說之後會補設定說明與「如何在其上訓練」 |
| 安全機制 | 模型卡沒有 AUP、過濾器、年齡或同意聲明；主打「uncensored」。社群連結指向 Civitai 的成人站與一個 I2V 合併模型 |

### 6.1 授權面的問題

LTX-2 Community License 對 Sulphur 這類衍生模型有以下約束：

1. **營收門檻**：年營收 ≥ 1,000 萬美元的實體必須另購商用授權，違約要付雙倍費用作為違約金。
2. **Attachment A 使用限制必須跟著散布**：散布衍生模型時，必須把使用限制寫成可執行條款並告知下游。Sulphur 模型卡沒有做到這一點，只在 repo 裡放了授權文字。
3. **禁止的用途**（節錄）：剝削或傷害未成年人（第 2 條）、未經同意冒充他人，條文明文舉例 deepfake（第 7 條）、未揭露機器生成（第 5 條）、**規避授權方設下的安全功能或內容過濾**（第 19 條）。以「去審查」為賣點的衍生模型和第 19 條有明顯衝突，可能構成違約，最終要看 Lightricks 如何解釋與執行。
4. **授權可終止**：違反 Attachment A 時，授權方可以立即終止授權；終止後使用者必須刪除所有副本，並通知下游。

### 6.2 風險評估

| 風險 | 評估 |
|---|---|
| 版權 | 訓練資料完全未揭露，無法判斷是否用了受版權保護或付費成人內容；下游使用者承擔未知的侵權風險 |
| 真人同意 | 支援 I2V，任何人都能用真人照片當起始畫面；模型卡沒有任何肖像或同意防護。這正是 TAKE IT DOWN Act、英國第 99 條與台灣 §319-4 針對的用途 |
| 疑似未成年 | 沒有資料過濾說明，也沒有生成端防護。「uncensored」加上「uncensored prompt enhancer」，等於把 prompt 端的拒絕機制也拿掉了。無法排除會生成看起來像未成年人的內容 |
| 散布 | 大量鏡像讓下架幾乎不可能，問題一旦被發現也無法收回 |

### 6.3 對 Theama 的結論

- **不能用，也沒有評估價值。** LTX-2.x 的權重、程式碼與生成輸出本來就在專案紅線內（見 `CLAUDE.md` 與 `docs/license-risks.md`），Sulphur 是 LTX-2.3 的衍生模型，同樣適用。
- 不得下載它的權重、LoRA 或 prompt enhancer，不得把它的輸出當訓練資料、評測參考或 distillation 來源，也不要在 repo 中放它的 workflow。
- 它可以當作**反面教材**：未揭露資料、主打去審查、支援真人圖片 I2V、無 AUP，正是第 3、5 節列出的高風險組合。Theama 的兩道過濾與 model card AUP，就是為了避免走到這個位置。

來源：
- [Hugging Face — SulphurAI/Sulphur-2-base](https://huggingface.co/SulphurAI/Sulphur-2-base)（模型卡、`LICENSE.txt`、HF API 中繼資料，2026-12-16 讀取）
- [Sulphur-2-base README.md](https://huggingface.co/SulphurAI/Sulphur-2-base/blob/main/README.md)
- [HackerNoon — The Sulphur-2-base model by SulphurAI (2026-05-06)](https://hackernoon.com/the-sulphur-2-base-model-by-sulphurai-heres-what-you-need-to-know?source=rss)

---

## 來源

**模型與社群**
- [404 Media — Alibaba Releases Advanced Open Video Model, Immediately Becomes AI Porn Machine (2025-02-27)](https://www.404media.co/alibaba-releases-advanced-open-video-model-immediately-becomes-ai-porn-machine/)
- [arXiv 2512.11815 — Video Deepfake Abuse: How Company Choices Predictably Shape Misuse Patterns](https://arxiv.org/abs/2512.11815v2)
- [Hugging Face — Wan2.2-TI2V-5B-Diffusers model card](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers)
- [CivArchive — Wan 2.2 NSFW 模型封存頁範例](https://civarchive.com/models/1307155/wan-22-experimental-wan-general-nsfw-model)
- [MIT Technology Review — Inside the marketplace powering bespoke AI deepfakes of real women (2026-01-30)](https://www.technologyreview.com/2026/01/30/1131945/inside-the-marketplace-powering-bespoke-ai-deepfakes-of-real-women/)
- [Decrypt — Civitai Turns to Crypto After Credit Card Processor Ban](https://decrypt.co/322197/civitai-turns-to-crypto-after-credit-card-processor-ban-over-ai-explicit-content)
- [404 Media — Civitai ban of real people content](https://404media.co/civitai-ban-of-real-people-content-deals-major-blow-to-the-nonconsensual-ai-porn-ecosystem)

**商業平台與授權**
- [eWeek — OpenAI Delays ChatGPT ‘Adult Mode’ Yet Again (2026-03-10)](https://www.eweek.com/news/chatgpt-adult-mode-delay/)
- [Malwarebytes — Regulators around the world are scrutinizing Grok (2026-01-12)](https://www.malwarebytes.com/blog/news/2026/01/regulators-around-the-world-are-scrutinizing-grok-over-sexual-deepfakes)
- [SCMP — Musk’s Grok barred from undressing AI images (2026-01)](https://www.scmp.com/news/world/article/3339942/musks-grok-barred-undressing-ai-images-after-global-backlash)
- [Stability AI — Acceptable Use Policy](https://stability.ai/use-policy)
- [Black Forest Labs — Usage Policy](https://bfl.ai/legal/usage-policy)
- [DeepWiki — HunyuanVideo License and Legal](https://deepwiki.com/Tencent/HunyuanVideo/5-license-and-legal)

**法規與安全**
- [FTC — TAKE IT DOWN Act enforcement starts now (2026-05)](https://ftc.gov/business-guidance/blog/2026/05/take-it-down-act-enforcement-starts-now-what-know-about-ftc-tida)
- [GOV.UK — Crime and Policing Act 2026: intimate image abuse factsheet](https://www.gov.uk/government/publications/crime-and-policing-act-2026-factsheets/crime-and-policing-act-2026-intimate-image-abuse-factsheet)
- [臺北市法規查詢 — 刑法 §319-1～§319-4 修正（2023-02-08）](https://laws.gov.taipei/Law/LawSearch/LawArticleAmend/FL001424?date=20230208)
- [European Commission — Code of Practice on transparency of AI-generated content](https://digital-strategy.ec.europa.eu/en/faqs/code-practice-transparency-ai-generated-content)
- [TechCrunch — SCOTUS porn ruling opens door to age verification (2025-06-27)](https://techcrunch.com/2025/06/27/scotus-porn-ruling-opens-door-to-sweeping-internet-age-verification)
- [Ofcom — Ofcom fines porn company £1million (2025-12)](https://www.ofcom.org.uk/online-safety/protecting-children/ofcom-fines-porn-company-1million-for-not-having-robust-age-checks)
- [Mastercard — Preventing illegal adult content on our network (2021)](https://mastercard.com/news/perspectives/2021/protecting-our-network-protecting-you-preventing-illegal-adult-content-on-our-network)
- [PC Gamer — Steam’s new rule on payment-processor standards (2025)](https://www.pcgamer.com/software/platforms/steam-introduces-new-rule-prohibiting-certain-kinds-of-adult-content-that-might-make-visa-or-mastercard-unhappy-financial-deplatforming-in-action)
- [CBS News — AI videos of child sexual abuse surged to record highs in 2025 (2026-01-16)](https://www.cbsnews.com/news/ai-generated-child-sexual-abuse-material-report)
- [IWF — AI CSAM report 2026](https://www.iwf.org.uk/aireport)
