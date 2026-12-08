# 全球影音生成技術盤點（2026-12）

資料日期：2026-12-09。承 [`landscape-2026-11.md`](landscape-2026-11.md)（2026-11-24 基線）做 delta 更新；
完整基線（模型規格、授權全文、文生圖與 avatar 加掛）請看 11 月版，本檔不重複。

## 本月重點（delta vs 2026-11-24）

1. **開放權重品質差距實質關閉（T2V 僅 11 Elo）**：Artificial Analysis T2V（2026-12-02 快照）榜首 Utopai X / Wan 3.0 1,175，最佳開放權重 MiniMax H3 768p 1,164、#3——開源與閉源在前十名內交錯。LMArena（2026-11-30 快照）：I2V 榜首 Gemini Omni 1.2 Flash 1,510 vs H3 1,495（差 15 分）；T2V 1,541 vs 1,456。M5 北極星（AA with-audio 登頂、T2V/editing 超越 Wan 3.0）的量化目標更新為 **T2V Elo > 1,175**。
2. **開源「基座」三個月無新旗艦，前沿動能轉向 post-training**：GitHub 2026-09 後 `video generation` 新倉 568 筆全部為工具／agent-skill／剪輯類，無新開放權重基座影片模型（與本倉 watchlist 一致：Wan-Video org 自 7–8 月 Wan-Dancer／Wan-Animate-2 後無再進）。12 月榜單變化由 post-training 推動：GDPO、OmnINFT、VA-Judger post-training LTX-2。
3. **Wan 3.0 確認 API-only**：2026-08-06 public beta、08-24 全面開放；480p/720p/1080p 每秒 $0.05/$0.10/$0.20；支援 2–30s、首末幀、omni-reference（最多 12 個參考）。Wan 2.5/2.6/2.7 皆未釋權重，Wan 2.2 仍是最後一個開放 Wan——**Wan 3.x 開權重維持 watchlist 錨點不變**。
4. **Joint AV reward 成主戰場**：
   - **VA-Judger**（arXiv 2608.18607）：VAPref-10K 人類偏好對 + VA-Judger-Bench（含 AVGenBench 閉源 out-of-domain 切分）；Qwen3-Omni-30B-A3B 全參 + Dimension-Wise GRPO；post-training LTX-2 在 13 項 JavisBench 中 11 項第一、JavisScore 0.074→0.230、AVHScore 0.091→0.261。對手 OmniNFT 被點名 reward hacking（單項 DeSync 優化不增整體人類偏好）。
   - **PAVRM / PRFL**（CVPR 2026）：「影片生成模型自身就是好的 latent reward」——用 Wan 2.1 自身去噪過程的中間 latent 訓練獎勵頭，免外部 reward 模型；PRFL post-training 在 VBench/VBench2 的 dynamic degree 與 human anatomy 顯著提升（full-range sampling：DD 68.00、HA 94.73、Avg 89.58）。31K 人像影片資料集標注法可參考。
   - **JavisBench** 度量棧成形：VideoAlign（畫質）+ Audiobox Aesthetics（音質）+ CLAP（音文）+ **Desync / SynchFormer（AV 同步）**——M2 的 AV-sync <40ms 驗收有現成公制可用。
5. **文生圖線**：Qwen-Image-2512 維持開放權重品質錨（2026-01 版已選定）；實測邊界——畫面 CJK 文字 ≤10 字可靠、複雜書法需修補；**Lightning LoRA（LighteX 2V）4–8 步** 可加速 dev 循環。HCQ 雙語 T2I 評測（arXiv 2608.24112）：13 個開源 T2I × 94,547 英文 + 94,555 中文題、語言分開計榜——CJK 評測方法論可借（本倉 v1.3 paired-script seed 思路一致）。
6. **新開放權重／檔位（11 月版未收）**：LingBot-Video（Robbyant，2026-07-09，Apache-2.0，30B-A3B MoE + 1.3B dense，embodied intelligence 向）；MAGI-2 硬體檔位（24B 需 48GB、8B 兄弟檔 24GB）；LTX-2.3 低 VRAM 檔位（12–24GB，原生 4K/50fps 宣稱）；FreeVideo（FlashML-org，2026-09，H3 8GB 級消費端推理工程參考）。

## 盤點表（本月 delta 行）

| 專案／論文 | 定位 | 關鍵規格（hard numbers） | 授權 | 對 theama 的核心啟發（要偷什麼） |
|---|---|---|---|---|
| VA-Judger（arXiv 2608.18607，2026-08） | Joint AV reward 標竿 | VAPref-10K；VA-Judger-Bench；Qwen3-Omni-30B-A3B；post-training LTX-2 JavisScore 0.074→0.230 | 論文公開（模型/資料授權待查） | Joint AV 偏好資料結構 + Dimension-Wise GRPO 方法論；**採用前須裁示**（記憶紅線：VA-Judger 僅 Qwen3-Omni 主線） |
| PAVRM / PRFL（CVPR 2026） | 免外部模型的 latent reward | Wan 2.1 自身去噪 latent 做獎勵；PRFL full-range：DD 68.00 / HA 94.73 / Avg 89.58 | 論文公開 | **零新增依賴**——用 theama 自己的 Wan 2.2 backbone 做第二路 reward 探針，與 VideoReward 互補 |
| JavisBench 度量棧 | Joint AV 評測 | VideoAlign / Audiobox / CLAP / Desync（SynchFormer）/ JavisScore | 公開 | Desync 直接對應 M2 AV-sync <40ms 驗收；組進 eval harness |
| HCQ 雙語 T2I 評測（arXiv 2608.24112） | CJK T2I 評測方法論 | 13 開源 T2I；94,547 EN + 94,555 中文題；語言分榜 | 公開 | M7a CJK eval 的擴充方法論（本倉 v1.3 paired-script 同思路） |
| LingBot-Video（2026-07-09） | Embodied 影片模型 | 30B-A3B MoE + 1.3B dense | **Apache-2.0** | 機器人/embodied 資料路線參考；watchlist 新增 |
| FreeVideo（FlashML-org，2026-09） | H3 消費端推理 | 8GB VRAM 級 H3 推理 | 開源 | 工程參考 only（H3 權重仍紅線） |
| Qwen-Image-2512 Lightning | T2I 加速 | 4–8 步生成 LoRA | Apache-2.0 生態 | M7a dev 循環加速 |
| Wan-Animate-2（2026-08-07 核） | Avatar 底座（已選定） | id 1299061372；397★；pushed 2026-08-08T06:27:43Z 錨定 | **Apache-2.0** | M6a 底座維持不變；repo id 逐輪再確認 |
| AA T2V 2026-12-02 快照 | 品質對標錨 | #1 Utopai X / Wan 3.0 1,175；最佳開放權重 H3 768p 1,164 | — | M5 目標量化：T2V Elo > 1,175 |
| LMArena 2026-11-30 快照 | 品質對標錨 | I2V：Omni 1.2 1,510 vs H3 1,495（15 分） | — | M5 I2V 目標：> 1,510 |

## 紅線狀態（2026-12-09 覆核，不變）

MiniMax H3（地區排除 + $20M cap + 禁輸出訓練）、LTX-2.x（$10M cap）、Qwen-Image 2.1（研究非商用）、
FLUX 3 Klein（$5M cap）、Krea 2（$1M cap）：權重／程式碼／生成輸出一律不進本專案，僅方法論 clean-room 參考。
GenVidCritic-4B：HF mirror 404 第二見（2026-12-08/09 連錄），以 GitHub 倉 `notyourkev/GenVidCritic` 為準通道，
license 仍 None——觀察項計數持零、採用前以作者補 license tag 為宜。
VA-Judger：論文層盤點 only，採用涉及 Qwen3-Omni 主線，列使用者裁示項。

## 結論

紅線不變；骨幹 Wan 2.2 不變；M7a 選型（Qwen-Image-2512 + Z-Image Turbo）不變；P1a VideoReward 首選不變。
本月可落地的增量在**評測與 reward 方法論**（Desync 入閘、PAVRM 式 latent reward 探針、VBench-2.0 維度映射），
以及 M5 目標的量化更新（>1,175 Elo）。細部排程見 [`improvement-plan-2026-12.md`](improvement-plan-2026-12.md)。
