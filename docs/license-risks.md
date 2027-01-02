# 授權風險與對策

Theama 的紅線：**全棧 Apache-2.0 / MIT，任何環節不混入 community-license 權重、程式碼或生成輸出。**

## 為什麼不用 MiniMax H3 當骨幹

H3 Community License（2026-08-02 生效）的關鍵條款：

1. **地區排除**：美國、歐盟、英國、韓國不在授權適用範圍——這些地區的
   使用者/部署/甚至「使用輸出」都不被授權。開源專案無法接受使用者群被切掉四大市場。
2. **禁止模型改進**：不得用 H3 的權重、衍生品或**輸出**去改進其他模型
   （H3 自身及其合格衍生除外）→ 直接封死「拿 H3 生成資料蒸餾 theama」這條路。
3. **商用條件**：年營收 > $20M 需事先書面授權；商用產品須顯著標示 "MiniMax H3"。
4. **核心模組未開放**：Context-IR（prompt 結構化）與 Regenerate-2K（2K 升解析）
   仍為 API-only——本地只能重現 768p base，完整 2K 管線本來就無法自架。

結論：H3 只作為**架構概念參考**（單流 omni DiT、omni-reference、三模組管線），
權重、程式碼、輸出三者全不碰。

## 為什麼不用 HyperFlow（Video-Rebirth）權重

HyperFlow（`videorebirth/hyperflow`，AA I2V/editing with-audio 榜前十常客）是
MiniMax-H3 的 8-step LoRA（rank 256 / alpha 256，2.8GB），以 data-free flow
self-distillation 把 49→8 NFE（≈3× 加速）。評估結論（2026-11-27）：

1. **權重屬 H3 Model Derivative**——授權隨 H3 Community License 走：地區排除
   （美/歐/英/韓）、禁止以其 Works/Outputs 改進其他模型、AUP。HyperFlow 的
   **權重與其生成輸出同屬 H3 衍生，一律不得進入專案**（與 H3 本體同條紅線）。
2. **程式碼是 Apache-2.0**——可讀、可借鑑、可移植；引用或改寫其程式碼時
   保留其 LICENSE/NOTICE（THIRD_PARTY_NOTICES 登記）。
3. **方法論可合法重現**：two-time conditioning (t, r) 來自 AnyFlow 論文
   （Gu et al., 2026），data-free self-distillation 不依賴 H3 輸出——把同一套
   8-step self-distillation LoRA 訓在 **Wan 2.2（Apache-2.0）** 上，全鏈乾淨。
   列為 P1a 之後的 few-step 加速候選（見 model-roadmap.md Watchlist）。
4. **工程保留**：HyperFlow 僅於 H200（141GB）驗證，80GB 未測——即使不考慮
   授權，消費卡可複現性也未建立。

## 為什麼不用 LTX-2.5 當骨幹

LTX-2.x Community License：年營收 ≥ $10M 的組織需付費協議；fine-tune 轉移
可能另需授權。對「無限制開源」定位不合。同樣僅借架構概念（雙流 DiT、
雙向 cross-attention、two-stage 上 4K），clean-room 自實作。

## 為什麼不能用商用影片平台的成片訓練（2026-12-31 核對）

「成片歸使用者所有」不等於「可以拿去訓練其他模型」。同一支片混用多個模型時，
各模型的條款**疊加**，混用不會讓限制消失。以下成片一律不進 Theama（含 Wan 2.2
LoRA 線與 Theama-MAGI 線）的訓練集：

| 來源 | 條款 | 結論 |
|---|---|---|
| Wan 4.0 / HappyWan | 未釋出權重（截至 2026-12）；[萬相網頁版協議](https://terms.alicdn.com/legal-agreement/terms/common_product_agreement/20230829115805343/20230829115805343.html) 3.1.4(4) 禁止用生成內容開發競品，含訓練 AI 模型 | 不可用；與 Apache-2.0 的 Wan 2.2 是兩回事 |
| Seedance / Seedream | [豆包模型服務協議](https://docs.volcengine.com/docs/ark/doubao-model-service-agreement?lang=zh) 2.4 限制以生成內容開發、訓練其他模型 | 不可用，含當作分鏡或 i2v 首幀 |
| MAGI-2 正式版 | [MAGI Model Community License](https://huggingface.co/sand-ai/MAGI-2/raw/main/LICENSE) V.2：未經書面授權不得以 Output 訓練其他模型 | 不可用 |
| MAGI-2 Preview | Apache-2.0，無輸出限制 | 授權上可用，須有逐片來源紀錄 |

聚合平台（例如 [LibTV](https://www.libtv.com/statement/29a01291e3b54f5b999322cfe4fa8dee)）
的協議把生成內容歸給使用者（6.2.1），但另要求遵守第三方條款（2.7）。

**未確認：** 各家自有條款經由聚合平台使用時是否原樣適用，需向平台書面確認。
以上是工程端的條款核對，不是法律意見。

**可行替代：** 用自有劇本／提示詞以 Wan 2.2（Apache-2.0）重新生成，不沿用上述模型的
分鏡圖；或取得平台與各模型方的書面同意後，附證明再重新評估。

## Theama 技術棧授權表

| 元件 | 來源 | 授權 | 備註 |
|---|---|---|---|
| Video backbone | Wan 2.2 A14B / TI2V-5B（Alibaba） | Apache-2.0 | 權重使用者自抓，不入庫 |
| Audio codec | Descript Audio Codec 44.1 kHz（DAC） | MIT | 取代 MAGI-2 Preview 的 `sa_audio_vae.py`（Stable Audio Open 商用受限，嚴禁使用） |
| 語音／對白與驅動 | Theama Speech（`AudioDiT` + `SpeakerConditioner` + 自研 `AudioDrive`）+ Whisper（MIT） | Apache-2.0 / MIT | 全自研唇形驅動取代外部依賴；`license_guard.py` 自動稽核封堵 CC-BY-NC / CPML 語音模型（Fish-Speech、F5-TTS、XTTS、ChatTTS 禁用）；分階 `16k→24k→44k→48k` |
| Audio DiT 參考實作 | Kandinsky 6.0（Kandinsky Lab） | MIT | 可讀碼對齊 |
| AV MoE 參考 | MAGI-2-preview（Sand AI） | Apache-2.0 | 僅讀推論碼對齊設計；禁用其 `sa_audio_vae.py` 與 Qwen3.5 權重 |
| 1080p / 2K / 4K 超分 | Theama `TwoStageUpscaler`（in-context regenerate） | Apache-2.0 | 全自研 clean-room，無第三方社區授權超分權重 |
| 長影片參考 | LongCat-Video（Meituan） | MIT | 策略參考 |
| 本專案程式碼 | Theama | Apache-2.0 | SPDX header + NOTICE |

## 義務與合規機制

- 再散布 Wan 2.2 / Kandinsky / MAGI 相關元件時附各自 LICENSE 與 NOTICE。
- 資料集 data card 強制記錄每筆來源與授權；CI 檢查腳本掃描資料清單。
- 任何貢獻者提交涉及第三方模型輸出的內容 → 拒收。

## Fallback 觸發條件

| 觸發 | 動作 |
|---|---|
| Wan 2.2 授權政策變動 | 切 LongCat-Video（MIT）或 MAGI-2（Apache-2.0）為骨幹 |
| 音訊整合卡住 | 退回 Kandinsky 6.0（MIT）直接當 AV 骨幹重構 |
| 法務對任何依賴有疑慮 | 該依賴即刻下架，退回上一個全乾淨里程碑 |
