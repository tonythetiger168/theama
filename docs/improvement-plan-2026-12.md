# theama 改進計劃（2026-12 重基線）

日期：2026-12-09。基於 [`landscape-2026-12.md`](landscape-2026-12.md)（delta 盤點）與
[`landscape-2026-11.md`](landscape-2026-11.md)（基線）重基線。
現況錨點：[`status.md`](status.md)、`tests/` 707 passed、main `0e544b65`。
既有路線圖不推翻——本計劃逐項掛到既有 M/P 里程碑 ID 上。

## 一、差距分析（🔴 大 🟡 中 🟢 小/無）

| 前沿 | theama 現況 | 差距 | 對策（對應里程碑） |
|---|---|---|---|
| Joint AV 評測有公制棧（JavisBench：Desync/SynchFormer 等） | M2 驗收寫 AV-sync <40ms 但 harness 無同步公制 | 🔴 | A1：Desync 公制入閘（M2） |
| Latent reward 免外部模型（PAVRM/PRFL，Wan 自身去噪） | P1a 僅 VideoReward 單路 reward；GPU run 未跑 | 🟡 | A2：第二路 latent reward 探針設計 + 合約測試；GPU A/B（P1a） |
| 品質對標進 VBench-2.0 維度（Human Anatomy 等） | M1 已 50-clip PASSED 但 VBench 未跑；閘門 ±0.02 待核 | 🔴 | B1：VBench（優先 -2.0 維度）跑 50 clip 登分（M1） |
| Post-training 是 12 月榜單動能（GDPO/OmniNFT/VA-Judger） | P1a 走 LoRA-DPO 方向正確但無 reward 升級路徑 | 🟡 | B3：A/B 後決定 reward 升級（P1a）；VA-Judger 列裁示 |
| Wan 3.0 30s / omni-reference 為閉源最長參考 | M3 30s 走 SVI 外推（自研、Apache-2.0） | 🟢（路線正確） | 維持 SVI；30s 片段生成驗證排 M3（M3） |
| LTX-2.5 原生 4K 唯一開放權重（授權紅線） | M4 兩階段 4K 再生成（自研、乾淨） | 🟢 | 維持兩階段（M4/M4b） |
| AA T2V #1 = 1,175 Elo（Wan 3.0） | M5 北極星原寫「超越 Wan 3.0」無數字 | 🟡 | C2：M5 目標量化 >1,175 Elo；盲測協定對齊 arena 方法論（M5） |
| CJK T2I 評測方法論（HCQ 94k 中文題） | M7a 100-prompt CJK seed（v1.3 paired）偏小 | 🟡 | C1：擴充方法論借鑑，prompt 池擴到 ≥500 分語言計榜（M7a） |
| T2I dev 循環（Lightning LoRA 4–8 步） | M7a 未起 | 🟡 | C1：dev 用 Lightning LoRA，品質基準仍 2512（M7a） |
| Avatar 開放權重底座 | Wan-Animate-2 已定（2026-08-07 Apache-2.0 核） | 🟢 | 不變；逐輪 watchlist 再確認（M6a） |

## 二、改進計劃（Phase A 本輪可落地 → B GPU → C 中期）

### Phase A（CPU-side，本週，零新權重依賴）

| # | 項目 | 掛接 | 做什麼 | 驗收（可測） |
|---|---|---|---|---|
| A1 | AV-sync 公制入閘 | M2 | eval harness 新增 Desync/SynchFormer 同步公制封裝（對外只依公開實作；實作授權先查證再引用），接入 run_vbench 管線成新閘 | 合約測試 + fake 注入全綠；能對 M1 既有 50 clip 出同步分 |
| A2 | latent reward 探針（設計層） | P1a | 依 PAVRM/PRFL 方法論寫設計 doc：用 theama 自身 Wan 2.2 去噪 intermediate latent 抽獎勵特徵，與 VideoReward 互補；**不下外部權重** | doc 落 `docs/p1a/`；合約測試（模擬 latent→score 介面）綠 |
| A3 | VBench-2.0 維度映射 | M1 | 對照 VBench-2.0 新維度（Human Anatomy 等）更新閘門配置草案，標記 ±0.02 容忍度適用維度 | doc 表格 + 配置 diff；docs-structure 測試綠 |

### Phase B（GPU run，排使用者檔期，RunPod 帳單操作需明確同意）

| # | 項目 | 掛接 | 做什麼 | 驗收 |
|---|---|---|---|---|
| B1 | M1 VBench 登分 | M1 | 50 clip 跑 VBench（-2.0 維度優先），對照閘門 ±0.02；自毀 pod、費用 cap | 分數入 status.md；過/不過皆有結論 |
| B2 | M2 bridge-warmup | M2 | time_rope 已在 `7425c3d4` 落地解紅旗；備好真實授權 AV 資料後跑 warmup | AV-sync <40ms（新 A1 公制量） |
| B3 | P1a reward A/B | P1a | 5B DPO smoke → A14B；A2 latent 探針上 GPU 對拍 VideoReward | 成對偏好準確率有數據；維持 VideoReward-first 或升級有憑 |

### Phase C（中期）

| # | 項目 | 掛接 | 做什麼 | 驗收 |
|---|---|---|---|---|
| C1 | M7a eval 擴充 | M7a | prompt 池 ≥500 分語言計榜（借 HCQ 方法論）；dev 循環接 Lightning LoRA | paired-script 報告產出；CJK 邊界（≤10 字可靠）量化 |
| C2 | M5 目標量化 | M5 | AA with-audio 盲測協定對齊 arena 方法論；目標 T2V Elo >1,175、I2V >1,510 | 協定 doc；基線分入檔 |
| C3 | Reward watchlist | P1a/M2 | GenVidCritic-4B（license None 持零觀察，GitHub 準通道）、VA-Judger（Qwen3-Omni 主線→使用者裁示）、VBench-2.0 正式版 | 逐輪計數；出現 license 齊備項即評估 |

## 三、誠實範圍（不做的）

- **不重寫基座**：對標模型（Wan 3.0 閉源、LTX 紅線、H3 紅線）不追參數量；theama 的價值在整合（Wan 2.2 + Audio DiT + SVI + 兩階段 4K），偷方法論不偷權重。
- **不碰紅線物件**：H3/LTX/Qwen2.1/FLUX3-Klein/Krea2 的權重、程式碼、生成輸出一律不進專案；FreeVideo 只看工程手法。
- **VA-Judger 不直接採用**：涉及 Qwen3-Omni 主線授權鏈，列使用者裁示；P1a 維持 VideoReward（Apache-2.0）首選。
- **不優化單一公制**：OmniNFT 前車——只刷 DeSync 會 reward hacking；A1 公制必須多維並看。
- **GPU 花費**：RunPod 帶帳單操作一律先取得 tony 明確同意（M1 前例 $15.73 超 $8 cap 已鑑）。

## 四、風險與對策

| 風險 | 等級 | 對策 |
|---|---|---|
| A1 同步公制實作授權不乾淨 | 中 | 先查證 SynchFormer/Desync 實作授權再引用；不乾淨則自研轻量封裝（方法論公開） |
| B2 真實授權 AV 資料不到位 | 中 | M2 維持 unblock 態；資料引擎（P1b）先行，bridge-warmup 排後 |
| Wan 3.x 突釋權重打亂 M1/M3 假設 | 低 | watchlist 逐輪核；若開權重則重評骨幹（大改，需使用者裁示） |
| reward 升級路徑依賴閉源論文復現 | 中 | A2 只做設計層 + 合約測試；GPU A/B 有憑據再投入 |
| docs 擴充觸發 docs-structure 測試 | 低 | 本計劃兩檔已過 pytest 707 全綠驗證 |

## 五、建議執行順序

A1 → A3 → A2 →（使用者排期）B1 → B2/B3 並行 → C1/C2 文件層先行。
理由：評測公制是所有後續 GPU 決策的度量基礎，先度量再花錢。
