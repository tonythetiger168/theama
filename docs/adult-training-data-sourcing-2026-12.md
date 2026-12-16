# 合法取得成人影片訓練資料：管道、成本與合規（2026-12 研究）

> 狀態：研究報告，**非**決策。Theama 目前定位仍是「預設不含成人內容」
> （見 draft PR #21 `docs/adult-content-survey-2026-12.md`）。本研究沒有下載、
> 取得或生成任何成人內容。所有價格除特別標註「來源」者外，均為**粗估**，
> 簽約前必須由律師與實際報價確認。本文不是法律意見。

## TL;DR

1. **沒有找到任何公開的「成人片商 → AI 訓練」授權方案或價目表。** 主流影片
   資料市場（Troveo、Protege、Defined.ai、Shutterstock、Wirestock）公開資料
   都沒有提到接受成人內容；已知的一般影片行情是每分鐘約 $0.75–4、每小時約
   $100–300。成人素材若要談，只能一對一跟片商或演員談，價格無公開基準。
2. **反面案例很明確：** Strike 3 Holdings（Vixen 系片商）控告 Meta 以 BitTorrent
   下載其成人影片做 AI 訓練，法院 2026 年中駁回 Meta 的撤銷動議，認定「下載本身
   即可能侵權，不論是否真的拿去訓練」，陪審團審理排在 2028-02。爬取或 torrent
   成人片是不可行的路。
3. **即使拿到片商授權也不夠。** 演員的肖像權／數位複製（California AB 2602 等）、
   日本 AV 新法的作品別契約與事後解除權、GDPR 對「性生活」特種個資的明示同意
   與可撤回性，都要求**每位演員對「AI 訓練」這個用途個別、具體、書面同意**。
   舊片的「all media now known」條款通常不涵蓋。
4. **自己拍是唯一能完整控制證明鏈的方式，但很貴。** 粗估每一小時「可用於訓練、
   證明鏈完整」的素材成本落在數千美元等級；影片模型動輒需要數千小時，整體是
   數百萬美元等級的投入，還要承擔 2257 紀錄保存、撤回處理與跨國法規。
5. **建議：** 維持 SFW 預設不變。若 Tony 日後仍要做，先完成（a）授權驗證器 +
   成人／疑似未成年過濾閘道合併進 main，（b）下文第 6 節的 consent registry 與
   manifest 欄位，（c）律師審閱合約範本，才開始任何談判或拍攝。

---

## 1. 市場現況：誰在賣影片訓練資料、價格多少

| 平台 | 公開價格 | 授權型態 | 是否提到成人內容 |
|---|---|---|---|
| Troveo | 無公開價目；報導中一般為每分鐘 $0.75–3；已付給權利人 $20M+ | 多數為**獨家** AI 訓練授權（約 95% 權利人簽獨家），按次分潤 | 未提及 |
| Protege | 未公開；部分以一次性費用買斷 | **非永久**授權；合約禁止重製演員臉孔與聲音 | 未提及 |
| Defined.ai | 2024 報導：短片每支 $2–4、長片每小時 $100–300 | 須有同意、文件與商業化權利 | 未提及 |
| Shutterstock | 大型交易每筆 $25M–50M；創作者平均 20% 分潤 | 可分別退出圖片／影片授權 | 未提及 |
| Wirestock | 創作者分得收入的 50%（按比例） | 加入即無法退出；可辨識人物須有 model release | 未提及 |

另：Bloomberg 2025 年報導 OpenAI、Moonvalley、Google 以每分鐘 $1–4 收購未發表
影片。專業片廠片庫授權的公開案例區間約 $95K–870K（視時數與權利而定，屬上限
而非常態）。

**對 Theama 的意義：** 一般影片市場的價格只能當下限參考。成人素材因為演員同意、
年齡紀錄與聲譽風險，買賣雙方都少，加上這些平台公開資料都沒有說接受，實務上
要直接找片商或演員談。也沒有查到任何美、日、歐成人片商**公開宣布**提供 AI
訓練授權（2026-12 搜尋結果）；市場上能看到的多半是「創作者授權自己的數位分身
給 AI 平台」這類肖像授權，與訓練一個通用影片模型不同。

來源：
[Origin Data Partners：影片資料買家比較](https://origindatapartners.com/guides/video-data-buyers-compared)、
[Fortune 2026-12-15：Troveo 與創作者分潤](https://fortune.com/2026/12/15/youtubers-sell-unused-footage-ai-training-troveo-side-hustle/)、
[Origin Data Partners：片廠片庫授權指南](https://origindatapartners.com/guides/license-video-production-archive-ai)、
[talika.ai：九家資料平台的分潤揭露](https://talika.ai/signal/ai-data-marketplace-payout-disclosure-2026)

## 2. 案例與風險

### Strike 3 Holdings v. Meta（N.D. Cal.，Judge Eumi K. Lee）

- 原告 Strike 3 Holdings、Counterlife Media 指控 Meta 透過 47 個企業 IP 以
  BitTorrent 下載其成人影片（報導約 2,300–2,400 部）以訓練 AI。
- 2026 年 6 月法院駁回 Meta 撤銷動議，直接、代位、輔助侵權三項主張全部續審；
  法官認為 torrent 下載本身即構成侵權，與是否實際用於訓練無關，並認為「員工
  個人使用」的說法不可信。
- 2026-12-14 法院就證據開示爭議作出 41 頁裁定；陪審團審理排在 2028-02。

**教訓：** 成人片商積極追訴，且有能力追蹤下載來源。任何未授權取得（爬取、
torrent、從 tube 站下載）都會直接成為訴訟證據。

來源：
[TorrentFreak](https://torrentfreak.com/meta-must-face-adult-film-piracy-lawsuit-as-court-denies-dismissal/)、
[chatgptiseatingtheworld 2026-12-14](https://chatgptiseatingtheworld.com/2026/12/14/judge-lee-accepts-most-of-metas-compromises-in-discovery-dispute-in-strike-3-holdings-suit/)、
[Wikipedia：Strike 3](https://en.wikipedia.org/wiki/Strike_3)

### 支付網路的同意標準

Mastercard 自 2021 年起要求成人內容商戶驗證**所有被拍攝者**的年齡與身分、
保存同意文件、發布前審核內容，並提供被拍攝者申訴下架管道。雖然這針對的是
銷售內容的商戶，但它已成為業界「同意文件」的事實標準；任何願意授權的片商
都應該能提供符合這個標準的文件，提不出來就是紅旗。

來源：
[Mastercard 2021 公告](https://mastercard.com/news/perspectives/2021/protecting-our-network-protecting-you-preventing-illegal-adult-content-on-our-network)、
[FSC 對新規的指引](https://www.freespeechcoalition.com/blog/fsc-guidance-on-the-new-mastercard-regs)、
[Patreon：支付業者成人內容要求概覽](https://support.patreon.com/hc/en-us/articles/8335146084877)

## 3. 演員同意：要取得什麼、怎麼撤回

### 3.1 美國：18 U.S.C. §2257 與 28 CFR Part 75

- **適用對象：** 「primary producer」（實際拍攝者）與「secondary producer」
  （為商業散布而複製、重製、彙編或上架者）。
- **要保存的紀錄（§75.2）：** 拍攝**前**查驗有照片的身分證件，記錄法定姓名、
  出生日期、所有曾用名／藝名，保存證件影本與作品副本；依姓名字母排序並與
  作品標題交叉索引；記錄原始拍攝日期。secondary producer 可接受 primary
  producer 的紀錄副本，但須記錄其名稱地址，證件號碼不可遮蔽。
- **保存期限（§75.4）：** 自建立或最後修改起 **7 年**；停業後再保存 5 年。
- **Custodian of Records 聲明（§75.6）：** 散布的每份複本都要標示，地址不能
  是郵政信箱。
- **AI 訓練是否觸發 2257？** 法條沒有明說。訓練用的內部複製通常不是「商業散布」，
  但為了保守，Theama 若持有成人素材，應**比照 secondary producer** 取得並
  保存 primary producer 的完整紀錄副本。第三巡迴法院 2020 年判決（FSC v. AG）
  僅認定對 30 歲以上原告「個案適用」違憲，條文本身未被宣告無效，不可依賴。

來源：
[eCFR 28 CFR Part 75](https://www.ecfr.gov/current/title-28/chapter-I/part-75)、
[18 U.S.C. §2257（govinfo）](https://www.govinfo.gov/content/pkg/USCODE-2020-title18/html/USCODE-2020-title18-partI-chap110-sec2257.htm)、
[FSC v. AG, No. 18-3188 (3d Cir. 2020)](https://law.justia.com/cases/federal/appellate-courts/ca3/18-3188/18-3188-2020-09-01.html)

### 3.2 美國：數位複製與肖像

- California **AB 2602**（2025-01-01 生效）：若合約允許以數位複製取代演員本人
  親自演出的工作，且未「合理具體描述」預期用途、演員又沒有律師或工會代表，
  該條款不可執行。**AB 1836** 規範已故演員的數位複製。
- 意涵：AI 訓練同意書必須**具體寫出**用途（訓練通用影片生成模型、是否允許
  生成可辨識的本人肖像、是否允許商用），並建議要求演員有獨立律師代表。
- Theama 的立場應是：**訓練用途同意 ≠ 肖像生成同意**。預設禁止模型輸出可辨識
  的特定演員，需另外的數位分身授權。

來源：
[加州州長公告 2024-09-17](https://www.gov.ca.gov/2024/09/17/governor-newsom-signs-bills-to-protect-digital-likeness-of-performers/)、
[Fenwick：加州數位肖像新法](https://www.fenwick.com/insights/publications/californias-new-ai-laws-limit-uses-of-digital-likeness)

### 3.3 日本：AV 出演被害防止・救済法（AV 新法，2022-06-23 施行）

- **作品別契約**：每部作品都要書面契約並交付說明文件。
- 契約交付後 **1 個月**內不得拍攝；全部拍攝結束後 **4 個月**內不得公開。
- 拍攝時演員可拒絕任何行為，公開前有權確認影像。
- **無條件解除權**（不論性別年齡）：2025-06-23 以後簽約者，自公開起 **1 年**內
  可無條件解除；2024-06-23～2025-06-22 簽約者為公開起 1 年或 **2026-12-22**
  （較晚者）。解除或無契約公開時，演員可請求停止販售、配信。
- **對 AI 訓練的問題：** 法律以「作品」為單位，一份涵蓋 AI 訓練的概括授權
  是否有效、訓練用途是否算「公開」、解除後已訓練模型如何處理，目前沒有找到
  官方解釋。向日本片商購買授權前**必須**請日本律師確認，並至少等到解除期間
  結束後的素材才考慮。

來源：
[內閣府男女共同參畫局：法律內容](https://www.gender.go.jp/policy/no_violence/avjk/houritsu.html)、
[法律條文英譯（日本法令外國語訳）](https://www.japaneselawtranslation.go.jp/en/laws/download/4287/04/r04Aa000780104ja15.0.pdf)

### 3.4 歐盟／英國：GDPR

- 影像中可辨識的性行為屬 GDPR 第 9 條「性生活」**特種個資**，訓練通常只能依
  **明示同意**（Art. 9(2)(a)）。
- 同意可**隨時撤回**（Art. 7(3)），撤回不影響之前處理的合法性，但撤回後不能
  再用該資料訓練；資料主體亦有刪除權（Art. 17）。模型本身是否含有個資、要不要
  「遺忘」，是監管機關持續討論的議題（EDPB 2024 年 AI 模型意見書；EDPS 的
  machine unlearning 說明）。
- 歐盟 AI Act：通用模型提供者須公布**訓練資料摘要**（Commission 範本）並遵守
  著作權 opt-out；若 Theama 以 GPAI 形式在歐盟提供，成人資料來源也要能揭露。

來源：
[愛爾蘭 DPC：什麼是特種個資](https://dataprotection.ie/en/faqs/general/what-special-category-data)、
[歐盟執委會：資料主體權利](https://commission.europa.eu/law/law-topic/data-protection/what-are-my-rights_en)、
[EDPS：Machine unlearning](https://www.edps.europa.eu/data-protection/technology-monitoring/techsonar/machine-unlearning_de)、
[arXiv 2612.05616：GDPR 刪除權在模型記憶上的執行](https://arxiv.org/pdf/2612.05616)、
[歐盟 GPAI 訓練資料摘要範本 FAQ](https://digital-strategy.ec.europa.eu/en/faqs/template-general-purpose-ai-model-providers-summarise-their-training-content)

### 3.5 台灣：個人資料保護法

- 第 6 條把「性生活」列為特種個資，原則禁止蒐集處理；例外之一是當事人
  **書面同意**（且不得逾越特定目的、不得是法律禁止或違反其意願）。
- 刑法 319-4（性影像）已在 PR #21 調查中列出；未經同意的性影像散布屬刑事責任。

來源：[臺北市法規查詢：個資法第 6 條相關解釋](https://laws.gov.taipei/law/Interpretation/RelatedLaw/FE379103)

### 3.6 AI 訓練專用同意書應包含的條款（綜合以上）

1. **具體用途**：訓練、評估通用影片／音訊生成模型；列出模型名稱或範圍。
2. **明確排除**：不得生成可辨識本人的影像或聲音（除非另簽數位分身授權）；
   不得用於深偽、不得用於本人以外人物的臉部替換。
3. **地域與期限**：非永久授權，例如 3–5 年，到期後不得再用於**新**訓練。
4. **撤回機制**：隨時可撤回；撤回後 X 天內從所有資料集與快取刪除、不進入
   下一次訓練；已發布模型的處理方式（例如下一個版本重訓時排除）要寫清楚，
   不要承諾技術上做不到的「立即遺忘」。
5. **年齡與身分**：拍攝前驗證，保存 2257 等級紀錄；同意書與 ID 交叉索引。
6. **報酬**：一次性費用 + 是否分潤；撤回不需退款（避免變相阻止撤回）。
7. **獨立代表**：建議演員有律師或經紀以外的獨立代表（AB 2602）。
8. **日本素材**：遵守 AV 新法時程與解除權，並由日本律師另行審查。

## 4. 自己拍攝合規資料：流程與成本粗估

### 4.1 流程

1. 法律前置：委任美國（或拍攝地）律師擬定 AI 訓練同意書、2257 紀錄流程、
   custodian 安排；投保製作險。
2. 招募演員：只透過有正式年齡驗證的經紀或直接招募，**拍攝前**完成身分驗證、
   同意書簽署、冷靜期（可比照日本 1 個月）。
3. 拍攝：現場安全（例如 PASS 性病檢測）、可隨時中止、演員事後審片權。
4. 後製：去除背景音樂（避免音樂著作權）、去除可辨識的第三方、產生 manifest
   與 consent record。
5. 入庫：走授權驗證器 + 成人／疑似未成年過濾，寫入 consent registry。
6. 持續義務：7 年紀錄保存、撤回處理、定期稽核。

### 4.2 成本粗估（**全部為推估**，需實際報價）

| 項目 | 粗估 | 依據 |
|---|---|---|
| 法律前置（合約範本、2257 流程、跨國審閱） | 一次性 $10K–50K | 推估，依律所與國家數量 |
| 演員酬勞（每位每場） | 業界常見約 $1,000 起；AI 訓練授權需另加價 | Daily Beast 2019 報導一般場次 $1,200 為標準區間上緣；AI 加價無公開基準 |
| 小型劇組（攝影、燈光、收音、製片） | 每天 $2K–6K | 推估，參考洛杉磯一般商業拍攝行情 |
| 場地 | 每天 $500–3K | 推估，參考洛杉磯攝影棚租金報導 |
| 合規人力（custodian、審片、資料標註） | 每小時素材 $200–1K | 推估 |
| **每小時可用素材總成本** | **約 $3K–15K** | 假設每天產出 1–2 小時可用素材 |

**規模換算：** 一般影片模型的 fine-tune 需要數百到數千小時。以 500 小時計
約 $1.5M–7.5M；1,000 小時約 $3M–15M。這還沒算多樣性（不同演員、場景、膚色、
體型）帶來的額外成本。相比之下，一般 SFW 影片授權約每小時 $100–300。

來源：
[Daily Beast（2019）](https://www.thedailybeast.com/how-much-money-do-porn-stars-actually-make)、
[Giggster：2026 美國主要城市拍攝成本](https://giggster.com/guide/reports/film-shoot-costs-major-us-cities-2026)、
[c-istudios：洛杉磯攝影棚租金](https://c-istudios.com/how-much-does-it-cost-to-rent-a-film-studio-in-los-angeles/)

## 5. 授權證明鏈（chain of title）

每一筆成人素材都要能追溯：

```
影片檔 (sha256)
 └─ 作品 / 場次 ID
     ├─ 著作權歸屬：片商 → Theama 的 AI 訓練授權合約（ID、期限、地域、用途）
     ├─ 每位演員
     │    ├─ 年齡／身分紀錄 ID（2257 等級，Theama 保存副本或 custodian 位置）
     │    ├─ AI 訓練同意書 ID（版本、簽署日、到期日、範圍）
     │    └─ 撤回狀態（registry 查詢，非 manifest 快照）
     ├─ 音樂／第三方素材清除證明
     └─ 稽核：審核人、過濾器版本、審核日期
```

任何一環缺失 → 該筆資料不得進入訓練。

## 6. 和 Theama 授權驗證器的整合建議

現況：`src/theama/data/dataset.py` 只有 `check_source()` 黑名單（擋 MiniMax/LTX
等），manifest 必填欄位是 `video`、`audio`、`caption`、`source`。完整授權驗證器
尚未合併進 main（專案規定：合併前不得做真實資料訓練）。

建議分三步（本 PR **不改程式碼**，留給 Kimi 或後續 PR）：

1. **manifest 新增欄位（可選，預設缺省 = 非成人）：**
   - `content_rating`: `"general" | "adult"`（缺省視為 general，但由 NSFW 分類器
     複核，分類器判為成人而欄位不是 adult → 拒收）。
   - `license_id`：指向授權合約紀錄。
   - `performers`: `[{"consent_id": ..., "age_record_id": ...}]`。
   - `consent_expires`：最早到期的同意日期。
2. **驗證規則（`content_rating == "adult"` 時強制）：**
   - `license_id`、每位 performer 的 `consent_id` 與 `age_record_id` 缺一即
     `forbidden_source` 級別拒收（tolerant 模式也拒收，比照現有紅線）。
   - 同意已過期或在 **consent registry** 中被撤回 → 拒收。registry 是單一可信來源，
     在每次載入 manifest 與每次訓練啟動時查詢，不信任 manifest 內的快照。
   - 疑似未成年分類器分數超過門檻 → **硬拒收並告警**，不得只降權（不能用
     PR #16 的 down-weighting 處理）。
   - 全域開關 `THEAMA_ALLOW_ADULT=0` 為預設；開關關閉時任何 adult 列都拒收，
     確保 SFW 預設不會被單一 manifest 改變。
3. **撤回處理：**
   - registry 撤回事件 → 自動產生需刪除的 sha256 清單，清除原始檔、latent cache、
     text cache。
   - 記錄每個 checkpoint 用過哪些 consent_id（訓練資料清單 hash），讓下一次
     重訓可證明已排除。
   - 合約寫明「撤回影響下一次訓練版本」，不承諾對已發布權重做即時遺忘。

## 7. 建議的決策順序

1. 維持 SFW 預設（PR #21 建議），本研究不改變這點。
2. 若仍要推進：先合併授權驗證器 + NSFW／疑似未成年過濾閘道（P0）。
3. 實作第 6 節欄位與 consent registry，加 CPU 測試。
4. 請美國律師（必要時加日本、歐盟律師）審閱同意書範本，估價。
5. 先向 1–2 家有 Mastercard 等級同意文件的美國片商詢價，比較自拍成本；
   **不考慮**任何無法提供逐位演員 AI 訓練同意的素材。
6. 所有取得、拍攝、付款都需 Tony 在 thread 中書面核准。

## 未查到／待確認

- 任何成人片商公開的 AI 訓練授權價格或案例（搜尋無結果）。
- AI 訓練是否構成 2257 的「secondary producer」行為（無判例）。
- 日本 AV 新法下 AI 訓練授權的有效性與解除後效果（無官方解釋）。
- 2026 年最新演員酬勞行情（只找到 2019 年報導）。
