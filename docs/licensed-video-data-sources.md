# 百萬級授權影片片段：來源比較與取得路線（2026-12）

> 研究日期：2026-12-17。範圍：通用（SFW，不含成人內容）影片，用於 Theama base 模型與 1080P 超解析器訓練。
> 本文件只做研究，**沒有購買、簽約或下載任何素材**。價格與條款會變動，簽約前一律以對方書面報價與合約為準。
> 標示「估計」者是本文推算，不是對方公布的數字。

## TL;DR

1. **免費圖庫（Pexels、Pixabay）不能直接拿來訓練。** 兩者的服務條款第 8 條都明文禁止「為機器學習目的」爬取、資料探勘與大量下載；只有平台自己保留把投稿拿去訓練的權利。HF 上的 `Pexels-400k` 這類爬取資料集也一樣不能用。要用只能向 Canva（兩站母公司）談書面授權。
2. **Wikimedia Commons、Internet Archive 的 CC0／公有領域影片可以合法用**，但量只有數萬到數十萬段、多數是 SD 舊片，**1080P 比例很低**，適合補長尾題材，撐不起百萬級，也不適合當超解析器的高畫質目標。
3. **百萬級又乾淨，實際上只能用買的。** 業界主流是兩條：
   - **影庫的資料授權部門**：Shutterstock（含 Pond5，OpenAI、Meta、Runway、BFL、Lightricks 等都買過）、Getty、Storyblocks、Adobe。全部採「找業務報價」，無公開價目。
   - **資料仲介**：Troveo（宣稱 800 萬小時影片）、Protege（含 Calliope，100+ 媒體夥伴）、Defined.ai、Wirestock。
4. **粗估成本**：100 萬段 × 平均 8 秒 ≈ 2,200 小時成片。以公開報導的 $1–4／分鐘 計，約 **US$13 萬–53 萬**；以 Defined.ai 報導的 $100–300／小時 計，約 **US$22 萬–67 萬**（皆為估計，未含談判折扣與 4K 加價）。
5. **建議路線**：先向 2–3 家（Shutterstock／Pond5、Troveo、Protege 或 Storyblocks）索取 research license 樣本與報價；同時用 Commons／IA 的 CC0 素材把資料管線與授權驗證器跑通。簽約前需要 Tony 書面核准。

## 1. 需求換算

| 項目 | 數值 | 說明 |
|---|---|---|
| 目標片段數 | 1,000,000 | base 預訓練＋超解析器 |
| 平均片段長度 | 5–10 秒（取 8 秒） | Wan 2.2 TI2V-5B 訓練片段長度量級 |
| 需要的成片時數 | ≈ 2,200 小時 | 100 萬 × 8 秒 ÷ 3600（估計） |
| 超解析器 | 需 ≥1080P 原生素材 | 低解析素材只能當 base 資料，不能當 SR 的高畫質目標 |

所以「百萬段」其實是「數千小時、1080P 以上、權利鏈完整」的採購問題。多數賣方以小時或分鐘計價，而不是以段計價。

## 2. 免費寬鬆授權來源

| 來源 | 可取得量 | 1080P 比例 | AI 訓練條款 | 商用 | 結論 |
|---|---|---|---|---|---|
| **Pexels**（Canva） | 影片數十萬段（官方未公布精確數；第三方稱「數十萬段 4K」） | 高（多數 HD／4K） | **ToS §8：禁止為 ML 目的爬取、資料探勘；禁止大量、系統性複製；禁止拿來建競品**。§7A：Pexels 自己與合作夥伴可用投稿訓練，投稿者可退出 | 個別使用可商用 | ❌ 不能直接用，需 Canva 書面授權 |
| **Pixabay**（Canva） | 影片數十萬段（官方未公布） | 中高 | **ToS §8 與 Pexels 同文：禁止為 ML 目的爬取與大量下載**；Content License 本身沒提訓練 | 可商用（不可單獨轉售） | ❌ 同上 |
| **Wikimedia Commons** | 影片檔估計數十萬（本次無法連線 Commons API 查證） | 低（大量是 SD、歷史影像、教育片） | 依每檔授權：CC0／PD 可自由使用；CC-BY 要署名；CC-BY-SA 有相同方式分享疑慮；NC／ND 不可用 | CC0／PD／CC-BY 可 | ✅ 只收 CC0／PD（CC-BY 待法務意見），逐檔記錄授權 |
| **Internet Archive** | 「Moving Image」館藏龐大，但授權混雜；Prelinger 有 8,500+ 部公有領域影片 | 很低（多為底片數位化，SD） | IA 本身不授權；依每個 item 的 `licenseurl`，很多上傳者標示不實 | 依個別授權 | ⚠️ 只收可查證的 PD（如 Prelinger、美國政府作品），逐件審 |

**常見陷阱**：HF 上的 `jovianzm/Pexels-400k`、`Corran/pexelvideos`、`HumanVid-Pexels` 等資料集是爬 Pexels 而來，資料集頁標 MIT 也不代表影片本身授權，違反 Pexels ToS，**不能進訓練集**。Panda-70M、HD-VILA-100M、WebVid、YT-Temporal 這類從 YouTube 或影庫爬下來的資料集同樣不能用（Nieman Lab 報導這些資料集包含大量新聞機構影片）。

## 3. 影庫的 AI 訓練授權

| 來源 | 規模 | 1080P 比例 | AI 訓練／商用條款 | 價格 | 已知買家 |
|---|---|---|---|---|---|
| **Shutterstock**（data.shutterstock.com） | 一般圖庫 4,500 萬+ 影片（HD／4K）；2026-03 擴充「長片段影片」與高級 metadata | 高 | 先簽 **research license**，再升級 **commercial license**；授權資訊在資料集頁，有 sample terms | 不公開，「Talk to a Data Expert」 | OpenAI（2023 六年約，含影片）、Meta（2023，含影片）、Lightricks（2024，HD／4K 影片 research license）、Reka、LG、BFL、Runway、ElevenLabs（2026-03） |
| **Pond5**（Shutterstock 2022 年以 $2.1 億收購） | 3,000 萬段影片 | 中（含大量 SD 歷史檔案片） | 一般授權不含訓練；資料授權併入 Shutterstock 洽談 | 不公開 | 同 Shutterstock |
| **Getty Images**（含 iStock） | 「數百萬段」影片（HD／4K） | 高 | 主打「commercially safe」；HF 上只有圖片樣本集；自家生成模型只訓練圖片（4.79 億張） | 不公開，Contact Sales | Runway（2023 合作 RGM 企業模型）、Bria、OpenAI（展示合作） |
| **Storyblocks** | 未公布 | 未公布（一般庫多為 HD／4K） | **一般個人授權 §2.9 明文禁止拿去訓練 AI**；資料授權部門另簽「cleared for machine learning」，提供免費樣本資料集 | 不公開，Talk to Sales | 未公開 |
| **Adobe Stock** | 未公布 | 高 | 一般授權條款沒有對外訓練授權；Adobe 主要是**買方**（2024 年向創作者收影片，約 $2.62／分鐘、最高 $7.25） | — | Adobe 自家 Firefly Video 2：用了 1 萬–100 萬小時影片，來源為授權影庫、私有第三方資料、CC0／PD、委託拍攝、合成資料 |

**合併案現況**：Getty 與 Shutterstock 的合併已在 2026-07-07 由 Getty 終止（英國 CMA 要求出售 Shutterstock editorial 業務），兩家仍是獨立賣方，可分別詢價比價。

**市場訊號**：Shutterstock 的 Data, Distribution & Services 營收 2026 Q3 只有 $1,580 萬，2025 Q3 是 $6,570 萬；同年 9 月底尚有 $3,320 萬已簽約未認列的資料合約。代表大買家的一次性資料大單減少，**對新買家可能是議價有利的時機**（推論，未經證實）。

## 4. 資料仲介

| 仲介 | 規模 | 解析度 | 條款 | 價格 | 備註 |
|---|---|---|---|---|---|
| **Troveo** | 宣稱 800 萬+ 小時影片、400 萬小時音訊、7,000+ 權利人（2026-08）；已付權利人 $2,500 萬+ | 偏好 1080P／4K 母帶 | 權利人多為獨家授權給 Troveo；排除未取得 AI 授權的第三方音樂；NDA 私下授權；40+ 活躍買家 | 無公開價目；Fortune 報導素材約 $0.75–3／分鐘 | 量最大，最可能一次湊滿 2,200 小時 |
| **Protege**（已收購 Calliope Networks） | 100+ 媒體夥伴（電視台、片商、體育聯盟）；Dailymotion 約 4,000 萬支影片加入 | 未公布 | **非永久授權**（訓練窗口內使用，權重可保留）；禁止訓練電影配樂、禁止重現演員臉與聲音；有一次性費用與按使用分潤兩種 | 不公開 | 適合高品質劇情與 B-roll |
| **Defined.ai** | 未公布 | 未公布 | 要求同意書、文件與商業化權利 | 2024 報導：長片 $100–300／小時；短影音 $2–4／支 | 少數有報導過價格的 |
| **Wirestock** | 70 萬+ 創作者 | 未公布 | 資料集計畫不能退出；可辨識人物需 model release | 創作者分 50% | 偏圖片 |

## 5. 業界其他公司跟誰買（公開報導）

| 公司 | 資料來源（公開資訊） | 出處 |
|---|---|---|
| **OpenAI（Sora）** | Shutterstock 2023 六年約（影像、影片、音樂＋metadata），2026-03 再次列為客戶；Bloomberg 2025-01 報導 OpenAI 直接向 YouTuber 買未公開素材 $1–4／分鐘 | Shutterstock 新聞稿、Bloomberg |
| **Google（Veo）** | Bloomberg 報導同上；CNBC 報導 Google 用 YouTube 影片訓練 Veo | Bloomberg、CNBC |
| **Meta（Movie Gen）** | Shutterstock 2023 合作（影像、影片、音樂） | Shutterstock 新聞稿 |
| **Runway** | Getty（2023 RGM）、Lionsgate 片庫（2024-09，訂製模型）、AMC Networks（2025）、Shutterstock（2026-03）；但 Nieman Lab 報導 Gen-3 資料集含約 8,000 支 NYT YouTube 影片 | Runway、Shutterstock、Nieman Lab |
| **Lightricks（LTX）** | Shutterstock HD／4K 影片 research license（2024-12） | Shutterstock |
| **Black Forest Labs** | Shutterstock（2026-03） | Shutterstock |
| **Moonvalley（Marey）** | 宣稱 100% 授權；透過資料夥伴包成資料集再購買（未具名）；Bloomberg 報導也直接向創作者買 | TechCrunch、Bloomberg |
| **Adobe（Firefly Video）** | 授權影庫＋私有第三方資料＋CC0／PD＋委託拍攝＋合成；1 萬–100 萬小時；2024 年向創作者收影片 | Adobe 訓練內容公開摘要 |
| **Luma、Pika** | 未公開資料來源，查無公開授權交易 | — |
| **Sand.ai（MAGI）** | 論文與公告未揭露資料來源 | — |
| **快手（可靈）、字節（Seedance）** | 未公開；平台本身握有大量用戶上傳短影片 | — |
| **騰訊、阿里、華為、MiniMax、微軟** | 視覺中國（VCG，7 億+ 內容含影片）賣訓練資料，「按次或按量」計價，提供確權與授權；21 世紀經濟報導點名這些客戶 | 21 世紀經濟報導 2026-06、2026-12 |
| **不具名科技公司** | CuriosityStream 2025 內容授權收入 $3,320 萬（2024 年 $780 萬），擁有「數十萬小時影音」 | CuriosityStream 10-K |

**觀察**：美國大廠的公開模式是「Shutterstock 大單＋直接向創作者／仲介買未公開素材」；中國大廠靠自有平台資料，對外採購主要找視覺中國。Theama 沒有自有平台，最接近的參考是 **Moonvalley／Adobe 的「全授權」路線**。

## 6. 怎麼接上 repo 的授權驗證器

### 現況

- **main**：`src/theama/data/dataset.py` 的 `check_source()` 只做黑名單（MiniMax／LTX 等紅線），manifest 每列的 `source` 欄是自由字串（例如 `pexels:12345`）。這**只擋紅線，不證明有授權**。
- **PR #20（未合併）**：`src/theama/data/training_rights.py` 的 `verify_training_grant()` 才是完整授權驗證器：
  - registry 由主機另外釘選 SHA-256，資料集自己不能指定；
  - 每筆 grant 綁定 `source_sha256`（原始檔）＋`cache_sha256`（latent cache）＋`scope`（`joint_av`／`dpo`）；
  - `license` 只接受 `Apache-2.0`、`MIT`、`owned-explicit-training-grant`；
  - `origin` 必須是 `reviewed-original`，`evidence_id` 不可為空，`evaluation_only` 必須是 `false`；
  - 沒有對應 grant 就拒絕。

### 各來源對應方式

| 來源 | `license` 值 | `evidence_id` 建議格式 | 需要的證據 |
|---|---|---|---|
| Shutterstock／Pond5／Getty／Storyblocks／Troveo／Protege／Defined.ai 合約 | `owned-explicit-training-grant` | `<vendor>:<合約編號>:<asset_id>`，例如 `shutterstock:DL-2027-001:1234567` | 合約 PDF（不入 repo）、賣方交付的 asset 清單與 hash、授權範圍（訓練＋商用、是否永久、地區） |
| 委託拍攝／自拍 | `owned-explicit-training-grant` | `commission:<合約編號>:<檔名>` | 拍攝合約、肖像與場地授權書 |
| Wikimedia Commons CC0／PD | **目前不被接受** | 建議 `commons:<File 名>@<revision id>` | 檔案頁授權模板快照 |
| Internet Archive PD | **目前不被接受** | 建議 `ia:<identifier>` | item metadata 的 `licenseurl`＋人工查證紀錄 |
| Pexels／Pixabay（未取得書面授權） | ❌ 不得登錄 | — | — |

### 建議的驗證器擴充（留給後續 PR，本 PR 不改程式碼）

1. 在 `_LICENSES` 加入 `CC0-1.0`、`PDM-1.0`（公有領域標章）。CC-BY-4.0 要等法務意見與署名機制（例如自動產生 `ATTRIBUTION.md`）再加；**CC-BY-SA、NC、ND 一律不加**。
2. 加 `vendor` 與 `contract_id` 欄位，讓合約到期或撤回時可以整批停用（Protege 是非永久授權，需要到期日欄位 `expires`）。
3. manifest 的 `source` 欄位統一成 `<vendor>:<asset_id>`，跟 registry 的 `evidence_id` 對得上，`manifest_stats.py` 可依 vendor 統計。
4. 加 1080P 標記欄（`height`／`native_res`），讓超解析器只取原生 ≥1080P 的素材。
5. 依專案記憶：真資料訓練要等完整授權驗證器（PR #20 方向）合併進 main 才解鎖。

## 7. 建議下一步（全部不涉及付款）

1. **詢價（需 Tony 同意才寄信）**：向 Shutterstock Data、Troveo、Protege、Storyblocks 索取 research license 樣本與報價。詢價重點：
   - 可交付的時數，以及 1080P／4K 各佔多少；
   - 是否含 caption／metadata，是否含原始音軌（Theama 是 A/V 聯合模型，音軌授權很關鍵）；
   - 授權範圍：訓練＋商用、模型權重是否可開源釋出（Theama 是 Apache-2.0 開源，**這一點最可能卡關**）、是否永久、有無地區限制；
   - 有可辨識人物時有無 model release；排除第三方音樂；
   - 能否逐檔提供 hash，方便直接寫進 registry。
2. **免費管線先跑通**：寫 Commons CC0／PD 的 manifest 產生器（只抓 metadata 與授權模板，逐檔記錄 revision），用來驗證 registry 流程。
3. **驗證器擴充 PR**：依第 6 節加 `CC0-1.0`／`PDM-1.0`、`vendor`、`expires`。
4. **預算決策**：拿到報價後，由 Tony 決定採購規模（先買 200–500 小時做 XS 實驗，或一次買 2,000+ 小時）。

## 出處

- Pexels Terms of Service（§7A、§8）：https://pexels.com/terms-of-service
- Pexels 說明中心（AI 訓練與退出）：https://help.pexels.com/hc/de-de/articles/27292485713945
- Pixabay Terms of Service（§7A、§8）：https://pixabay.com/fr/service/terms/
- Pixabay FAQ：https://pixabay.com/service/faq/
- Pixabay Content License：https://pixabay.com/cs/service/license/
- Storyblocks 個人授權 §2.9：https://www.storyblocks.com/license/individual-license
- Storyblocks 資料授權：https://www.storyblocks.com/business-solutions/data-licensing
- Shutterstock 資料授權（影片生成）：https://data.shutterstock.com/use-cases/video-generation
- Shutterstock 2026-03-19 擴充資料集新聞稿：https://investor.shutterstock.com/node/14596
- Shutterstock 收購 Pond5：https://investor.shutterstock.com/node/12336
- Shutterstock 交易整理：https://datapacts.com/deals/shutterstock/
- 影片訓練資料交易整理：https://datapacts.com/data/video/
- Getty 資料授權：https://www.gettyimages.com/ai/data-licensing
- Getty 生成模型訓練內容摘要：https://developer.gettyimages.com/ai-generation/summary-of-training-content
- Getty 終止與 Shutterstock 合併（CMA）：https://www.gov.uk/government/news/getty-abandons-shutterstock-merger-plans
- Adobe Firefly Video Model 2 訓練內容摘要：https://www.adobe.com/cc-shared/assets/pdf/trust-center/ungated/whitepapers/creative-cloud/adobe-firefly-video-model-2-public-summary-of-training-content.pdf
- Adobe 向創作者收影片（PetaPixel）：https://petapixel.com/2024/04/11/adobe-will-buy-your-videos-for-up-to-7-25-per-minute-to-train-ai-report
- Troveo（Fortune 2026-12-15）：https://fortune.com/2026/12/15/youtubers-sell-unused-footage-ai-training-troveo-side-hustle/
- 仲介比較（Troveo、Protege、Defined.ai、Wirestock）：https://origindatapartners.com/guides/video-data-buyers-compared
- Protege Media（Luminate）：https://luminatedata.com/blog/protege-media-is-licensing-video-to-train-ai-what-it-means-for-film-tv/
- Bloomberg：YouTuber 賣未公開素材給 AI 公司：https://www.bloomberg.com/news/articles/2025-01-10/youtubers-are-selling-their-unused-video-footage-to-ai-companies
- The Decoder 摘要（$1–4／分鐘）：https://the-decoder.com/openai-and-google-are-buying-youtubers-unpublished-videos-for-up-to-4-per-minute/
- Moonvalley Marey（TechCrunch）：https://techcrunch.com/2025/03/12/moonvalley-releases-a-video-generator-it-claims-was-trained-on-licensed-content
- Runway × Getty：https://runway.com/news/runway-partners-with-getty-images
- Runway × AMC：https://runway.com/news/runway-amc-partnership
- Runway × Lionsgate（Fortune）：https://dc.fortune.com/2024/09/18/ai-video-startup-runway-deal-john-wick-studio-lionsgate
- 新聞機構影片被用於訓練（Nieman Lab）：https://www.niemanlab.org/2025/10/hundreds-of-thousands-of-videos-from-news-publishers-like-the-new-york-times-and-vox-were-used-to-train-ai-models/
- Google 用 YouTube 訓練 Veo（CNBC／NBC）：https://www.nbclosangeles.com/news/business/money-report/google-is-using-youtube-videos-to-train-its-ai-video-generator/3728113/
- 視覺中國 AI 資料業務（21 世紀經濟報導）：https://www.21jingji.com/article/20260615/herald/768ce7cc0e5a6d63a533a238e5defe0b.html 、https://m.21jingji.com/article/20261206/herald/242d4566e3755a5e43dbf377d335fbcb.html
- Prelinger Archives：https://en.wikipedia.org/wiki/Prelinger_Archives
- 爬取 Pexels 的 HF 資料集（反例）：https://huggingface.co/datasets/jovianzm/Pexels-400k
