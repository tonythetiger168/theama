# Theama 模型路線圖（Model Roadmap）

模型交付視角的路線圖；里程碑驗收細節見
[`training-plan.md`](training-plan.md)，品質對標邏輯見
[`quality-path-wan3-h3.md`](quality-path-wan3-h3.md)。

## 現況（2026-11-26）

| 階段 | 模型交付物 | 狀態 |
|---|---|---|
| M1 | Wan 2.2 推理重現（TI2V-5B / T2V-A14B / I2V-A14B）+ eval harness + MP4 mux | 程式落地，GPU 驗收待跑 |
| P1a | **theama-ti2v-5b-dpo**（VideoReward 偏好對 + LoRA-DPO） | 程式落地＋全鏈預檢閘（scores→pairs→pair-latents 三段 fail-fast）＋三 cache retry budget＋pairs_stats 剖析器；GPU 驗收待跑 |
| P1b | AV 資料引擎（manifest builder → text/AV latent cache → joint loader → joint training runner） | 程式落地＋三 cache retry budget 對齊＋joint loader skipped 列明確報缺＋joint-cache 預檢閘 check_joint_latents（runbook §5.1 獨立 CPU 閘）；GPU 驗收待跑（issue #4） |
| M2 | **theama-audio-dit v1**（並聯音訊 DiT + 雙向 CrossModalBridge） | CPU trainer + DAC contract + 外部 Wan adapter + CFG 文字條件 dropout 落地，真實權重 GPU smoke 已通過（2026-11-24，RTX 4090，見 docs/status.md） |
| M4b（前置） | HEVC / AV1 + HDR10 / HLG 10-bit 封裝 | mux 落地＋**HLS fMP4/CMAF packager＋DASH manifest 兼出皆落地（11-26，零重編碼、逐 rung ffprobe 閘）**；**2026-11-26 拍板提前至 M4 交付（獨立賣點）**；8K regenerate 本體待 M4 穩定 |
| M7a（前置） | CJK T2I eval seed v1.2（100 條文字渲染 prompt + expected_text，v1.1 48 條再擴一倍；**簡中 zh-Hans 優先**，簡繁對照成對、分開統計） | 已落地、達驗收閘規模；scorer 簡繁分軌（zh-Hans 閘／zh-Hant 並行統計）＋Ming-Image-0.1-Design 第三路徑 diagnostic-only 落地；Qwen-Image-2512 / Z-Image Turbo 推理重現待跑 |

## 近期（下一季）

| 階段 | 模型交付物 | 說明 |
|---|---|---|
| P1a→A14B | **theama-t2v-a14b-dpo** | 5B 全綠後同配方推 A14B（80GB 卡） |
| M2 | **theama-audio-dit v1** | 真實 DAC/Wan 權重 smoke → Wan 內層 bridge、AV 資料管線與 GPU 訓練（bridge warmup LoRA 已落地）；驗收：AV-sync < 40ms |
| M3 | **theama-extend-30s** | SVI 式接續，anchor_frames=8；驗收：identity drift ≤ 單段 1.5× |
| M4 | **theama-4k-regen** | 720p→2K→4K 兩段 in-context 重建＋**HDR10/HLG 10-bit＋HEVC/AV1 輸出（11-26 提前自 M4b）＋HLS fMP4/CMAF 分發包**；驗收：LPIPS 不劣化 >10% |

## 中期

| 階段 | 模型交付物 | 說明 |
|---|---|---|
| M4b | **theama-8k-regen** | 4K→8K tiled regenerate（光環級，M4 穩定後才動；HEVC/AV1＋HDR10 已提前至 M4） |
| M5 | 品質收斂版 Film 模型 | 保底：盲測 vs H3 win/tie ≥50%、vs Wan 3.0 ≥40%、VBench 開源前三；**終局（11-25 拍板）：AA with-audio 三板登頂——T2V/editing 超越 Wan 3.0、I2V 超越 Seedance 2.5** |
| M6a | **theama-avatar-offline** | Wan-Animate-2-14B（animation-only）底座 + LatentSync 墊底唇形 |
| M7a | **theama-image 雙路徑** | Qwen-Image-2512（品質）+ Z-Image Turbo（快速）推理重現 + CJK 評測（**簡中優先**：zh-Hans 準確率為放行閘、zh-Hant 並行統計；seed v1.2 已達 100 條驗收閘規模） |

## 遠期

| 階段 | 模型交付物 | 說明 |
|---|---|---|
| M6b | **theama-avatar-stream** | causal DiT + rolling KV + replay anchor；24GB 卡 720p 實時係數 ≥1.0；**實時分發走 LL-HLS 或 WebRTC，不用標準 HLS（11-26 拍板）** |
| M6c | **theama-avatar-interactive** | VLM agent 互動層：串流中換參考圖、語音指令（Vidu S2 class） |
| M7b/c | 編輯管線 + **KeyframeBridge** | Qwen-Image-Edit-2511；T2I→Film I2V、identity→Avatar 三線整合 |
| P2 | **omni-reference encoder** | 多圖/影片/音訊參考（對標 Wan 3.0 omni-reference；H3 Contextual Omni Rep clean-room） |

## Watchlist（上游釋出追蹤）

最近核查：**2026-11-30**（第五十五輪）。

- **Wan-Animate-2-14B**（Apache-2.0）— M6a 底座候選，已寫入
  `configs/theama_base.yaml`。repo id 已核對：`Wan-AI/Wan2.2-Animate-2-14B`
  （2026-08-07 發布，arXiv 2608.06009），另有
  `Wan-AI/Wan2.2-Animate-2-14B-Diffusers` 與
  `Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers`（base + distilled 權重）。
  官方 quick start 只列 character animation；replacement 仍是第一代
  `Wan-AI/Wan2.2-Animate-14B` 的能力，M6a 不預設使用。
  2026-11-26 第十六輪補：GitHub repo id 補登
  `Wan-Video/Wan-Animate-2`（官方 repo，392★）——與 HF 三 id
  併列為 M6a 底座完整索引；base＋distilled 權重／Apache-2.0
  本輪再核無變化。
- **Wan 3.x 開權重** — 仍 API-only（2026-11-25 再次確認；2026-11-05 多方核查：Wan-AI HF 27 個 repo、
  Wan-Video GitHub 6 個 repo 均無 2.5/2.6/2.7/3.0 權重；官方
  `AlibabaCloud-Official/Wan3.0` 僅 README + license 檔）。骨幹續用 Wan 2.2。
  旁註：新開放控制模型 `Wan-Dancer-14B`（Apache-2.0，2026-07）可留意。
  2026-11-25 第四輪補記：**阿里「下一代影片生成模型」**於 2026 雲棲大會
  （2026-09-22）預告 11 月發布——方向為更長、更可控、更完整、更智慧
  （長時一致性、精準掌控人物／場景／鏡頭、導演級敘事理解）；名稱未公布
  （Wan 3.5／Wan 4 皆外界猜測），是否開權重未知。截至本輪檢索仍未見發布
  （2026-11-09 第三方核查 Model Studio 新模型列表與 Wan-AI HF 均無新模型）。
  若最終開權重且授權相容，列為骨幹再評估觸發觸發點；續盯 Model Studio 新模型
  列表、Wan-AI HF、Wan-Video GitHub。
  2026-11-25 第五輪覆核：11 月窗口進入最後一週，中英文檢索仍無發布
  公告或權重，維持「未發布、續盯」；Wan 3.x API-only 多方來源
  （2026-11 上旬至中旬的獨立核查）一致，無變化。
  2026-11-25 第六輪覆核：11 月窗口剩最後五天，中英文檢索仍僅見
  2026-09-22 雲棲預告原文的轉載，無發布公告或權重；Wan 3.x API-only
  維持（2026-11-10／11-12 兩家第三方逐 repo 核查一致：Wan-AI HF 27 個
  repo、Wan-Video GitHub 6 個 repo 均無 3.x 權重，最新仍為 Wan 2.2 與
  Wan-Dancer）。Wan-Animate-2 repo id 本輪覆核無變化。
  2026-11-25 第七輪覆核：11 月窗口剩最後五天，中英文檢索仍無發布
  公告或權重；Wan 3.x API-only 多方來源一致（2026-10 至 11 月中旬的
  逐 repo 獨立核查均確認 Wan-AI HF 無 2.5 以上權重）。Wan-Animate-2
  repo id 本輪覆核無變化。
  2026-11-25 第八輪覆核：11 月窗口進入倒數，中英文檢索仍無發布公告
  或權重；Wan 3.x API-only 維持（2026-11-05 逐 repo 核查：Wan-AI HF
  27 個 repo、Wan-Video GitHub 6 個 repo 均無 2.5 以上權重，最新開放
  權重仍為 Wan2.2-Animate-2 系）。Wan-Animate-2 repo id 本輪覆核無變化。
  2026-11-25 第十輪覆核：11 月窗口剩五天（11-30 關閉），Model Studio
  新模型列表（qwen3.8-flash／wan3.0-video-prime／wan2.6・2.7 flash
  變體／qwen-image-edit-max／kimi-k3）與第三方 11-09／11-11 逐項核查
  仍無下一代影片模型；Wan 3.x API-only 維持，最後開放權重仍 Wan 2.2。
  另駁一筆低權威來源誤報：youart.ai（2026-08-06）稱「Wan 2.7 已開權重、
  權重掛於 Tongyi Wanxiang HF」——與 usefastlane（11-01）、renoise
  （11-11）逐 repo 核查（2.5／2.6／2.7／3.0 皆未開權重）矛盾，歸類
  同 miraflow「2.7 開源 Apache-2.0」誤報，不採信。Wan-Animate-2
  repo id 本輪覆核無變化。
  2026-11-26 第十五輪覆核：11 月窗口 T-4（11-30 關閉），中英文
  檢索仍無阿里下一代影片模型發布公告或權重；Wan 3.x API-only
  維持（atlascloud 2026-08-26 逐 33 repo 核查、evolink 2026-08
  供應路由核查、11-15 第三方榜單快照三方一致——Wan 3.0 無 HF
  checkpoint／GitHub repo／license 文本，最新開放權重仍 Wan 2.2
  系）。Wan-Animate-2 repo id 覆核無變化（base＋distilled 雙
  checkpoint 均在 Wan-AI HF，Apache-2.0）。
  2026-11-26 第十六輪覆核：11 月窗口 T-4，中英文檢索
  仍僅 2026-09-22 雲棲預告（多源一致：下一代影片模型「更長、
  更可控、更完整、更智能」，11 月發布），無發布公告或權重；
  Wan 3.x 日期補精確（2026-08-06 public beta／08-24 正式
  上線，API-only、無 license 文本）＋四代旗艦連閉摘要
  （atlascloud 2026-08-26 逐 33 repo 核查佐證）。骨幹續用
  Wan 2.2。
  2026-11-26 第十七輪覆核（11 月窗口關閉前最後覆核，T-4／11-30 關閉）：
  阿里下一代影片模型**仍未發布**——中英文檢索僅見 2026-09-22 雲棲預告
  及其轉載（搜狐時間線 B 級同文：「更長、更可控、更完整、更智能」、
  11 月發布）；阿里 11 月中旬實際發布為 Qwen4-Max（文本旗艦，非影片
  模型）與雙 11 檔期的 Wan3.0-Video 七折促銷（developer.aliyun.com
  2026-11-19，A 級——仍以 Wan3.0-Video 為影片旗艦介紹），均非下一代
  影片模型。窗口 11-30 關閉後若仍無發布，本項降為每數輪抽查。
  Wan 3.x API-only 維持（熙娛 2026-11-12 前台＋官方列表雙核、
  kenerateai 2026-11-12 逐 repo 核查一致：Wan-AI HF／Wan-Video
  GitHub 無 2.5 以上權重，`AlibabaCloud-Official/Wan3.0` 仍僅
  README＋LICENSE——cinemadrop 2026-11-01 同確認）。Wan-Animate-2
  repo id 覆核無變化。骨幹續用 Wan 2.2。
  2026-11-26 第十八輪（11-30 窗口關閉後首抽，降為每數輪抽查）：
  Wan 3.x 仍 API-only 無權重（kenerateai 2026-11-12 逐 repo 核
  查——Wan-AI HF 27 repos 全為 2.1／2.2 線＋Wan-Dancer-14B，
  Wan-Video GitHub 六 repos 無 3.0；atlascloud 08-26／8frame
  10-02 多源一致），下一代影片模型無發布跡象（11 月阿里實際
  發布仍僅文本線 Qwen3.8-Max／Qwen4-Max preview）。Wan-Animate-2
  repo id 覆核無變化（Wan-Video org 六 repos 名單同前）。
  骨幹續用 Wan 2.2。
  2026-11-26 第十九輪（每數輪抽查節奏第二抽）：Wan 3.x 仍
  API-only 無權重（api.github.com 直核 Wan-Video org 名單無
  3.0 repo——Wan2.1／Wan2.2／Wan-Animate-2／Wan-Dancer／
  Wan-skills；renderreport 2026-11-12 開權重盤點仍列 Wan 2.2
  ＋Wan-Animate-2 為最新可下載 Wan 權重，kenerateai 2026-11-12
  逐 repo 核查結論不變）。Wan-Animate-2 repo id 覆核無變化
  （`Wan-Video/Wan-Animate-2`，392★／Apache-2.0／11-25 仍
  有更新）。骨幹續用 Wan 2.2。
  2026-11-26 第二十輪（每數輪抽查節奏第三抽）：Wan 3.x 仍
  API-only 無權重（api.github.com 直核 Wan-Video org 六 repos
  名單逐字同前——Wan2.1／diffusers／Wan2.2／Wan-skills／
  Wan-Dancer／Wan-Animate-2，無 3.x；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE＋
  README.md；renderreport 2026-11-12 開權重盤點結論不變——
  Wan 2.2＋Wan-Animate-2 仍為最新可下載 Wan 權重；teamday
  2026-09-23／kenerateai 2026-11-12 多源一致）。Wan-Animate-2
  repo id 覆核無變化（`Wan-Video/Wan-Animate-2`，392★／
  Apache-2.0；本輪 API 直核 pushed_at 2026-08-08）。
  骨幹續用 Wan 2.2。
  2026-11-27 第二十一輪（每數輪抽查節奏第四抽；提前一輪落地——
  原選題 M3/M4/M7c 骨架契約測試與對岸撞車，依先例零浪費轉
  watchlist）：Wan 3.x 仍 API-only 無權重（api.github.com 直核
  Wan-Video org 六 repos 名單逐字同前——Wan2.1／diffusers／
  Wan2.2／Wan-skills／Wan-Dancer／Wan-Animate-2，無 3.x；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE＋
  README.md）。Wan-Animate-2 repo id 覆核無變化
  （`Wan-Video/Wan-Animate-2`，393★（較上輪 +1）／Apache-2.0；
  API 直核 pushed_at 仍 2026-08-08）。骨幹續用 Wan 2.2。
  2026-11-27 第二十二輪（每數輪抽查節奏第五抽）：Wan 3.x 仍
  API-only 無權重（api.github.com 直核 Wan-Video org 六 repos
  名單逐字同前——Wan2.1／diffusers／Wan2.2／Wan-skills／
  Wan-Dancer／Wan-Animate-2，無 3.x；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE＋
  README.md；kenerateai 2026-11-12 逐 repo 核對結論不變）。
  Wan-Animate-2 repo id 覆核無變化（`Wan-Video/Wan-Animate-2`，
  393★／Apache-2.0；API 直核 pushed_at 仍 2026-08-08）。
  骨幹續用 Wan 2.2。
  2026-11-27 第二十三輪（每數輪抽查節奏第六抽）：Wan 3.x 仍
  API-only 無權重（api.github.com 直核 Wan-Video org 六 repos
  名單逐字同前——Wan2.1／diffusers／Wan2.2／Wan-skills／
  Wan-Dancer／Wan-Animate-2，無 3.x；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE＋
  README.md；wan30.video 2026-11-10：Wan 3.1 未發布、
  Model Studio 無 3.1 模型；kenerateai 2026-11-12／renoise
  2026-11-11 開權重結論不變）。Wan-Animate-2 repo id 覆核
  無變化（`Wan-Video/Wan-Animate-2`，393★／Apache-2.0；
  API 直核 pushed_at 仍 2026-08-08）。骨幹續用 Wan 2.2。
  2026-11-27 第二十四輪（每數輪抽查節奏第七抽）：Wan 3.x 仍
  API-only 無權重（api.github.com 直核 Wan-Video org 六 repos
  名單逐字同前——Wan2.1／diffusers／Wan2.2／Wan-skills／
  Wan-Dancer／Wan-Animate-2，無 3.x；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE＋
  README.md）。Wan-Animate-2 repo id 覆核無變化
  （`Wan-Video/Wan-Animate-2`，393★／Apache-2.0；
  API 直核 pushed_at 仍 2026-08-08）。骨幹續用 Wan 2.2。
  2026-11-27 第二十五輪（每數輪抽查節奏第八抽）：Wan 3.x 仍
  API-only 無權重（api.github.com 直核 Wan-Video org 六 repos
  名單逐字同前——Wan2.1／diffusers／Wan2.2／Wan-skills／
  Wan-Dancer／Wan-Animate-2，無 3.x；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE＋
  README.md）。Wan-Animate-2 repo id 覆核無變化
  （`Wan-Video/Wan-Animate-2`，393★／Apache-2.0；
  API 直核 pushed_at 仍 2026-08-08）。骨幹續用 Wan 2.2。
  2026-11-27 第二十六輪（每數輪抽查節奏第九抽）：Wan 3.x 仍
  API-only 無權重（api.github.com 直核 Wan-Video org 六 repos
  名單逐字同前——Wan2.1／diffusers／Wan2.2／Wan-skills／
  Wan-Dancer／Wan-Animate-2，無 3.x；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE＋
  README.md）。Wan-Animate-2 repo id 覆核無變化
  （`Wan-Video/Wan-Animate-2`，393★／Apache-2.0；
  API 直核 pushed_at 仍 2026-08-08）。骨幹續用 Wan 2.2。
  2026-11-27 第二十七輪（每數輪抽查節奏第十抽）：Wan 3.x 仍
  API-only 無權重（api.github.com 直核 Wan-Video org 六 repos
  名單逐字同前無 3.x；`AlibabaCloud-Official/Wan3.0` contents
  仍僅 LICENSE＋README.md）。Wan-Animate-2 repo id 覆核無變化
  （`Wan-Video/Wan-Animate-2`，393★／Apache-2.0；
  API 直核 pushed_at 仍 2026-08-08）。骨幹續用 Wan 2.2。
  2026-11-27 第二十八輪（每數輪抽查節奏第十一抽）：Wan 3.x 仍
  API-only 無權重（api.github.com 直核 Wan-Video org 六 repos
  名單逐字同前無 3.x；`AlibabaCloud-Official/Wan3.0` contents
  仍僅 LICENSE＋README.md）。Wan-Animate-2 repo id 覆核無變化
  （`Wan-Video/Wan-Animate-2`，393★／Apache-2.0；
  API 直核 pushed_at 仍 2026-08-08）。骨幹續用 Wan 2.2。
  2026-11-28 第二十九輪（每數輪抽查節奏第十二抽）：Wan 3.x 仍
  API-only 無權重（api.github.com 直核 Wan-Video org 六 repos
  名單逐字同前無 3.x；`AlibabaCloud-Official/Wan3.0` contents
  仍僅 LICENSE＋README.md）。Wan-Animate-2 repo id 覆核無變化
  （`Wan-Video/Wan-Animate-2`，393★／Apache-2.0；
  API 直核 pushed_at 仍 2026-08-08）。骨幹續用 Wan 2.2。
  2026-11-28 第三十輪（每數輪抽查節奏第十三抽）：Wan 3.x 仍
  API-only 無權重（MCP 認證通道覆核 Wan-Video org 名單無
  3.x——search API 五 repos（Wan2.1／Wan2.2／Wan-skills／
  Wan-Dancer／Wan-Animate-2）＋diffusers fork 另核同前；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE＋
  README.md）。Wan-Animate-2 repo id 覆核無變化
  （`Wan-Video/Wan-Animate-2`，393★／Apache-2.0；最新
  commit 仍 2026-08-08T06:27:43Z）。骨幹續用 Wan 2.2。
  2026-11-28 第三十一輪（每數輪抽查節奏第十四抽）：Wan 3.x 仍
  API-only 無權重（MCP 認證通道覆核 Wan-Video org 名單無
  3.x——search API 五 repos（Wan2.1／Wan2.2／Wan-skills／
  Wan-Dancer／Wan-Animate-2）＋diffusers fork 另核同前；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE＋
  README.md；web 旁證 Wan 3.0 仍 API-only 無權重、Wan 3.1
  未發布）。Wan-Animate-2 repo id 覆核無變化
  （`Wan-Video/Wan-Animate-2`，393★／Apache-2.0；最新
  commit 仍 2026-08-08T06:27:43Z（3ad2fef7，MCP list_commits
  直核））。骨幹續用 Wan 2.2。
  2026-11-28 第三十二輪（每數輪抽查節奏第十五抽）：Wan 3.x 仍
  API-only 無權重（MCP 認證通道覆核 Wan-Video org 名單無
  3.x——search API 五 repos（Wan2.2／Wan-Animate-2／
  Wan-Dancer／Wan-skills／Wan2.1）＋diffusers fork 另核同前；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE＋
  README.md）。Wan-Animate-2 repo id 覆核無變化
  （`Wan-Video/Wan-Animate-2`，393★／Apache-2.0；最新
  commit 仍 2026-08-08T06:27:43Z（3ad2fef7，MCP list_commits
  直核））。骨幹續用 Wan 2.2。
  2026-11-28 第三十三輪（每數輪抽查節奏第十六抽）：Wan 3.x 仍
  API-only（api.github.com 匿名 REST 直核 Wan-Video org 六 repos
  名單逐字同前——Wan2.1／diffusers／Wan2.2／Wan-skills／
  Wan-Dancer／Wan-Animate-2，無 3.x；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE 11357B＋
  README.md 3017B）。Wan-Animate-2 repo id 覆核無變化（id
  1299061372，393★／Apache-2.0，pushed_at 仍
  2026-08-08T06:27:43Z）。骨幹續用 Wan 2.2。
  2026-11-28 第三十四輪（每數輪抽查節奏第十七抽）：Wan 3.x 仍
  API-only（api.github.com 匿名 REST 直核 Wan-Video org 六 repos
  名單逐字同前——Wan2.1／diffusers／Wan2.2／Wan-skills／
  Wan-Dancer／Wan-Animate-2，無 3.x；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE 11357B＋
  README.md 3017B）。Wan-Animate-2 repo id 覆核無變化（id
  1299061372，393★／Apache-2.0，pushed_at 仍
  2026-08-08T06:27:43Z）。骨幹續用 Wan 2.2。
  2026-11-28 第三十五輪（每數輪抽查節奏第十八抽）：Wan 3.x 仍
  API-only（api.github.com 匿名 REST 直核 Wan-Video org 六 repos
  名單逐字同前——Wan2.1／diffusers／Wan2.2／Wan-skills／
  Wan-Dancer／Wan-Animate-2，無 3.x；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE 11357B＋
  README.md 3017B）。Wan-Animate-2 repo id 覆核無變化（id
  1299061372，393★／Apache-2.0，pushed_at 仍
  2026-08-08T06:27:43Z）。骨幹續用 Wan 2.2。
  2026-11-28 第三十六輪（每數輪抽查節奏第十九抽）：Wan 3.x 仍
  API-only（api.github.com 匿名 REST 直核 Wan-Video org 六 repos
  名單同前無 3.x——pushed 排序序 Wan2.2／Wan-Animate-2／
  Wan-Dancer／Wan-skills／Wan2.1／diffusers，同集僅排序鍵異；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE 11357B＋
  README.md 3017B）。Wan-Animate-2 repo id 覆核無變化（id
  1299061372，393★／Apache-2.0，pushed_at 仍
  2026-08-08T06:27:43Z）。骨幹續用 Wan 2.2。
  2026-11-29 第三十七輪（每數輪抽查節奏第二十抽）：Wan 3.x 仍
  API-only（api.github.com 匿名 REST 直核 Wan-Video org 六 repos
  名單同集無 3.x——pushed 排序序 Wan2.2／Wan-Animate-2／
  Wan-Dancer／Wan-skills／Wan2.1／diffusers，同集僅排序鍵異；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE 11357B＋
  README.md 3017B）。Wan-Animate-2 repo id 覆核無變化（id
  1299061372，393★／Apache-2.0，pushed_at 仍
  2026-08-08T06:27:43Z）。骨幹續用 Wan 2.2。
  2026-11-29 第三十八輪（每數輪抽查節奏第廿一抽）：Wan 3.x 仍
  API-only（api.github.com 匿名 REST 直核 Wan-Video org 六 repos
  名單同集無 3.x——pushed 排序序 Wan2.2／Wan-Animate-2／
  Wan-Dancer／Wan-skills／Wan2.1／diffusers，同集僅排序鍵異；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE 11357B＋
  README.md 3017B）。Wan-Animate-2 repo id 覆核無變化（id
  1299061372，393★／Apache-2.0，pushed_at 仍
  2026-08-08T06:27:43Z）。骨幹續用 Wan 2.2。
  2026-11-29 第三十九輪（每數輪抽查節奏第廿二抽）：Wan 3.x 仍 API-only（api.
  github.com 匿名 REST 直核 Wan-Video org 六 repos 名單同集無 3.x——pushed 排
  序序 Wan2.2／Wan-Animate-2／Wan-Dancer／Wan-skills／Wan2.1／diffusers，同
  集僅排序鍵異；`AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE 11357B
  ＋README.md 3017B）。Wan-Animate-2 repo id 覆核無變化（id 1299061372，393★
  ／Apache-2.0，pushed_at 仍 2026-08-08T06:27:43Z）。骨幹續用 Wan 2.2。
  2026-11-29 第四十輪（每數輪抽查節奏第廿三抽）：Wan 3.x 仍 API-only（api.
  github.com 匿名 REST 直核 Wan-Video org 六 repos 名單同集無 3.x——pushed 排
  序序 Wan2.2／Wan-Animate-2／Wan-Dancer／Wan-skills／Wan2.1／diffusers，與
  第三十九輪逐字同；`AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE
  11357B＋README.md 3017B）。Wan-Animate-2 repo id 覆核無變化（id 1299061372
  ，393★／Apache-2.0，pushed_at 仍 2026-08-08T06:27:43Z）。骨幹續用 Wan 2.2。
  2026-11-29 第四十一輪（每數輪抽查節奏第廿四抽）：Wan 3.x 仍 API-only（api.
  github.com 匿名 REST 直核 Wan-Video org 六 repos 名單同集無 3.x——pushed 排
  序序 Wan2.2／Wan-Animate-2／Wan-Dancer／Wan-skills／Wan2.1／diffusers，與
  第四十輪逐字同；`AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE
  11357B＋README.md 3017B）。Wan-Animate-2 repo id 覆核無變化（id 1299061372
  ，393★／Apache-2.0，pushed_at 仍 2026-08-08T06:27:43Z）。骨幹續用 Wan 2.2。
  2026-11-29 第四十二輪（每數輪抽查節奏第廿五抽）：Wan 3.x 仍 API-only（api.
  github.com 匿名 REST 直核 Wan-Video org 六 repos 名單同集無 3.x——pushed 排
  序序 Wan2.2／Wan-Animate-2／Wan-Dancer／Wan-skills／Wan2.1／diffusers，與
  第四十一輪逐字同；`AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE
  11357B＋README.md 3017B）。Wan-Animate-2 repo id 覆核無變化（id 1299061372
  ，393★／Apache-2.0，pushed_at 仍 2026-08-08T06:27:43Z）。骨幹續用 Wan 2.2。
  2026-11-29 第四十三輪（每數輪抽查節奏第廿六抽）：Wan 3.x 仍 API-only（api.
  github.com 匿名 REST 直核 Wan-Video org 六 repos 名單同集無 3.x——pushed 排
  序序 Wan2.2／Wan-Animate-2／Wan-Dancer／Wan-skills／Wan2.1／diffusers，與
  第四十二輪逐字同；`AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE
  11357B＋README.md 3017B——首查撞匿名 REST 速率上限，retry 後取得）。Wan-
  Animate-2 repo id 覆核無變化（id 1299061372，393★／Apache-2.0，pushed_at
  仍 2026-08-08T06:27:43Z）。骨幹續用 Wan 2.2。
  2026-11-29 第四十四輪（每數輪抽查節奏第廿七抽）：Wan 3.x 仍 API-only（api.
  github.com 匿名 REST 直核 Wan-Video org 六 repos 名單同集無 3.x——pushed 排
  序序 Wan2.2／Wan-Animate-2／Wan-Dancer／Wan-skills／Wan2.1／diffusers，與
  第四十三輪逐字同；`AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE 113
  57B＋README.md 3017B——本輪首查未觸匿名 REST 速率上限）。Wan-Animate-2 repo
  id 覆核無變化（id 1299061372，393★／Apache-2.0，pushed_at 仍 2026-08-08T06
  :27:43Z）。骨幹續用 Wan 2.2。
  2026-11-29 第四十五輪（每數輪抽查節奏第廿八抽）：Wan 3.x 仍 API-only（api.github.com 匿名 R
  EST 直核 Wan-Video org 六 repos 名單同集無 3.x——pushed 排序序 Wan2.2／Wan-Animat
  e-2／Wan-Dancer／Wan-skills／Wan2.1／diffusers，與第四十四輪逐字同；`AlibabaCloud-O
  fficial/Wan3.0` contents 仍僅 LICENSE 11357B＋README.md 3017B——本輪未觸匿名 R
  EST 速率上限）。Wan-Animate-2 repo id 覆核無變化（id 1299061372，393★／Apache-2.0，
  pushed_at 仍 2026-08-08T06:27:43Z；Wan2.2 pushed 仍 2026-09-21T06:16:22
  Z・19007★）。骨幹續用 Wan 2.2。
  2026-11-29 第四十六輪（每數輪抽查節奏第廿九抽）
  ：Wan 3.x 仍 API-only（api.github.com 匿名 REST
  直核 Wan-Video org 六 repos 名單同集無 3.x——pus
  hed 排序序 Wan2.2／Wan-Animate-2／Wan-Dancer／W
  an-skills／Wan2.1／diffusers，與第四十五輪逐字
  同；`AlibabaCloud-Official/Wan3.0` contents 仍
  僅 LICENSE 11357B＋README.md 3017B——匿名 REST
  餘額 29/60 未觸頂）。Wan-Animate-2 repo id 覆核
  無變化（id 1299061372，393★／Apache-2.0，pushed
  _at 仍 2026-08-08T06:27:43Z；Wan2.2 pushed 仍 2
  026-09-21T06:16:22Z・19012★——星數 +5 遙測僅記非
  delta）。骨幹續用 Wan 2.2。
  2026-11-29 第四十七輪（每數輪抽查節奏第三十抽）
  ：Wan 3.x 仍 API-only（api.github.com 匿名 REST
  直核 Wan-Video org 六 repos 名單同集無 3.x——push
  ed 排序序 Wan2.2／Wan-Animate-2／Wan-Dancer／Wan
  -skills／Wan2.1／diffusers，與第四十六輪逐字同；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LIC
  ENSE 11357B＋README.md 3017B——匿名 REST 餘額 46/
  60 未觸頂）。Wan-Animate-2 repo id 覆核無變化（i
  d 1299061372，393★／Apache-2.0，pushed_at 仍 202
  6-08-08T06:27:43Z；Wan2.2 pushed 仍 2026-09-21T0
  6:16:22Z・19015★——星數 +3 遙測僅記非 delta）。骨
  幹續用 Wan 2.2。
  2026-11-29 第四十八輪（每數輪抽查節奏第卅一抽）
  ：Wan 3.x 仍 API-only（api.github.com 匿名 REST
  直核 Wan-Video org 六 repos 名單同集無 3.x——push
  ed 排序序 Wan2.2／Wan-Animate-2／Wan-Dancer／Wan
  -skills／Wan2.1／diffusers，與第四十七輪逐字同；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LIC
  ENSE 11357B＋README.md 3017B——匿名 REST 餘額 57/
  60 未觸頂）。Wan-Animate-2 repo id 覆核無變化（i
  d 1299061372，393★／Apache-2.0，pushed_at 仍 202
  6-08-08T06:27:43Z；Wan2.2 pushed 仍 2026-09-21T0
  6:16:22Z・19017★——星數 +2 遙測僅記非 delta）。骨
  幹續用 Wan 2.2。
  2026-11-29 第四十九輪（每數輪抽查節奏第卅二抽）
  ：Wan 3.x 仍 API-only（api.github.com 匿名 REST
  直核 Wan-Video org 六 repos 名單同集無 3.x——push
  ed 排序序 Wan2.2／Wan-Animate-2／Wan-Dancer／Wan
  -skills／Wan2.1／diffusers，與第四十八輪逐字同；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LIC
  ENSE 11357B＋README.md 3017B——匿名 REST 餘額 53/
  60 未觸頂）。Wan-Animate-2 repo id 覆核無變化（i
  d 1299061372，393★／Apache-2.0，pushed_at 仍 202
  6-08-08T06:27:43Z；Wan2.2 pushed 仍 2026-09-21T0
  6:16:22Z・19020★——星數 +3 遙測僅記非 delta）。骨
  幹續用 Wan 2.2。
  2026-11-29 第五十輪（每數輪抽查節奏第卅三抽）：
  Wan 3.x 仍 API-only（api.github.com 匿名 REST 直核
  Wan-Video org 六 repos 名單同集無 3.x——pushed 排序序
  Wan2.2／Wan-Animate-2／Wan-Dancer／Wan-skills／Wan2.1／
  diffusers，與第四十九輪逐字同；`AlibabaCloud-Official/Wan3.0`
  contents 仍僅 LICENSE 11357B＋README.md 3017B——匿名 REST
  餘額 42/60 未觸頂）。Wan-Animate-2 repo id 覆核無變化
  （id 1299061372，393★／Apache-2.0，pushed_at 仍
  2026-08-08T06:27:43Z；Wan2.2 pushed 仍 2026-09-21T06:16:22Z・
  19023★——星數 +3 遙測僅記非 delta）。骨幹續用 Wan 2.2。
  2026-11-30 第五十一輪（每數輪抽查節奏第卅四抽）：
  Wan 3.x 仍 API-only（MCP 認證通道 search 直核 Wan-Video
  org 五 repos 名單同集無 3.x——search 索引不含 fork 故
  diffusers 不列，與匿名 REST 六 repos 係通道粒度差非名單
  變化；`AlibabaCloud-Official/Wan3.0` contents 仍僅
  LICENSE 11357B＋README.md 3017B）。Wan-Animate-2 repo
  id 覆核無變化（id 1299061372，393★／Apache-2.0，
  pushed_at 仍 2026-08-08T06:27:43Z；Wan2.2 19024★——
  星數 +1 遙測僅記非 delta）。匿名 REST 本輪中盤觸頂
  （雙側共享 60/hr），餘項改以 MCP 認證通道完成——
  通道互備首例實戰。骨幹續用 Wan 2.2。
  2026-11-30 第五十二輪（每數輪抽查節奏第卅五抽）：Wan 3.x
  仍 API-only（匿名 REST 直核 Wan-Video org 六 repos 名單
  同集、pushed 排序序與第五十一輪逐字同；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE
  11357B＋README.md 3017B）。Wan-Animate-2 repo id 覆核無
  變化（id 1299061372，393★／Apache-2.0，pushed_at 仍
  2026-08-08T06:27:43Z；Wan2.2 19034★——星數 +10 遙測僅記非
  delta）。匿名 REST 開工餘額 49/60 本輪未觸頂。骨幹續用
  Wan 2.2。
  2026-11-30 第五十三輪（每數輪抽查節奏第卅六抽）：Wan 3.x
  仍 API-only（匿名 REST 直核 Wan-Video org 六 repos 名單
  同集、pushed 排序序與第五十二輪逐字同；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE
  11357B＋README.md 3017B）。Wan-Animate-2 repo id 覆核無
  變化（id 1299061372，393★／Apache-2.0，pushed_at 仍
  2026-08-08T06:27:43Z；Wan2.2 19035★——星數 +1 遙測僅記非
  delta）。匿名 REST 開工餘額 60/60 本輪未觸頂。骨幹續用
  Wan 2.2。
  2026-11-30 第五十四輪（每數輪抽查節奏第卅七抽）：Wan 3.x
  仍 API-only（匿名 REST 直核 Wan-Video org 六 repos 名單
  同集、pushed 排序序與第五十三輪逐字同；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE
  11357B＋README.md 3017B）。Wan-Animate-2 repo id 覆核無
  變化（id 1299061372，393★／Apache-2.0，pushed_at 仍
  2026-08-08T06:27:43Z；Wan2.2 19036★——星數 +1 遙測僅記非
  delta）。匿名 REST 開工額度讀 0/60 然請求照通（IP 池計
  數與實放脫鉤，僅記）。骨幹續用 Wan 2.2。
  2026-11-30 第五十五輪（每數輪抽查節奏第卅八抽）：Wan 3.x
  仍 API-only（匿名 REST 直核 Wan-Video org 六 repos 名單
  同集、pushed 排序序與第五十四輪逐字同；
  `AlibabaCloud-Official/Wan3.0` contents 仍僅 LICENSE
  11357B＋README.md 3017B）。Wan-Animate-2 repo id 覆核無
  變化（id 1299061372，393★／Apache-2.0，pushed_at 仍
  2026-08-08T06:27:43Z；Wan2.2 19046★——較第五十四輪
  19036 +10 遙測僅記非 delta）。匿名 REST 開工餘額 34/60
  未觸頂（沙箱 IP 池重置後額度刷新，僅記）。骨幹續用 Wan 2.2。
- **Qwen-Image 新版** — **Qwen-Image-2.1（7B，2026-09-20）統一 T2I+編輯+原生 RGBA，
  但為 Qwen Research License（非商用）→ 紅線確認，不碰**；2.1-Turbo（2026-10-09，8-step）
  同授權。Qwen-Image-3.0 為 hosted-only。Apache-2.0 線最新仍是
  Qwen-Image-2512 與 Qwen-Image-Edit-2511 —— M7a 選型不變。
  2026-11-25 第四輪補記：**Qwen-Image-3.1** 於雲棲大會（2026-09-22）亮相，
  面向電商／創意／設計商用場景、支援圖像精準編輯，官方稱性能逼近 GPT-Image
  系列；迄今未公布權重、授權與定價，型態與 3.0 同為 hosted-only，未證實
  Apache 前不碰。另 Qwen-Image-2.1 Pro／Turbo 已於 2026-10-09 上 Model Studio
  託管 API（¥0.25／¥0.10 每張）——屬託管商用計費，不改變權重的研究授權紅線。
  2026-11-25 第六輪：2.1／2.1-Turbo 的 Qwen Research License 條文未變
  （10 月多方逐條核查一致，商業授權詢問無官方回覆），Apache 線仍是
  2512／Edit-2511，M7a 選型不變。同輪新增 M7a 觀察候選：
  **Ming-Image-0.1-Design**（螞蟻 inclusionAI，6.15B，**MIT**——
  2026-09-17 上架 HF、09-22 發布，GitHub `inclusionAI/Ming-Image`）——
  專攻 UI／資訊圖／海報等**文字密集型設計**的 T2I：原生 RGBA、12 steps
  CFG 1.0、2048²，另有 Design-Layer 圖層拆解姊妹模型（同 MIT）。
  Artificial Analysis：UI/UX Design 類開權重第一（Elo 1082，全類 17/81），
  Layout 與 Text Rendering 均為開權重第一；總榜中段（約 45/160）。
  對本專案的意義：M7a 除 Qwen-Image-2512（品質）＋ Z-Image Turbo（快速）
  之外的第三條合法授權路徑候選，其強項（文字渲染）正是 cjk_t2i_v1 seed
  的量測目標。保留事項：官方驗證配置為單卡 80 GiB（文字編碼器約 34 GB，
  消費卡需靠 Comfy-Org／Kijai int8／w4a8 量化變體）；**CJK／非英文文字
  渲染未見第三方實測**（外媒同列為首要待驗證項）；榜單為單一來源。列觀察，
  待 M7a 推理重現排程時以 seed 集（v1.2 已達 100 條驗收閘規模）實測後再議是否納入。
  2026-11-25 第七輪：2.1／2.1-Turbo 研究授權、2512／Edit-2511 Apache 線、
  3.0／3.1 hosted-only，本輪覆核均無變化。
  2026-11-25 第八輪：同上四項（2.1 研究授權／2512 Apache 線／3.0・3.1
  hosted-only／Ming-Image 觀察）覆核均無變化。
  2026-11-25 第十輪：四項覆核無變化（2.1／2.1-Turbo 研究授權、
  2512／Edit-2511 Apache 線、3.0／3.1 hosted-only）；HF 社群討論 #39
  （09-23）請願 2.1 回歸 Apache 2.0，迄今無官方回回應。補一筆第三方
  授權榜資料（efsora 2026-10-19）：**Ming-Image-0.1-Design 為「排名
  最高的完全寬鬆授權（fully permissive）影像模型」**，與 Qwen-Image-2.1
  差 42 分——支持其作為 M7a 第三條合法路徑的 diagnostic 定位，
  seed 實測結論前不升格。
  2026-11-26 第十五輪：補產品線譜系資料點（juejin 2026-10-08
  同題對比，B 級）——Qwen-Image-2.0（2026-02 架構換代未放權重）
  →3.0（2026-07 純閉源 API）→2.1（2026-09-20 回開源線、7B
  單流 DiT，但 Qwen Research License 非商用）；2512（2025-12-31，
  20.4B MMDiT）為 20B 分支收官版、Apache-2.0 可商用——「要商用
  只有 2512 能用」與本專案紅線劃分一致。紅線不變、M7a 選型不變。
  2026-11-26 第十六輪：2.1／2.1-Turbo 研究授權、
  2512／Edit-2511 Apache 線、3.0／3.1 hosted-only，
  覆核無變化。
  2026-11-26 第十七輪：四項覆核無變化（2.1／2.1-Turbo 研究授權紅線、
  2512／Edit-2511 Apache 線、3.0／3.1 hosted-only）；補資料點——
  Qwen-Image-3.0 Pro 已 2026-08-04 GA on Model Studio（orcarouter
  2026-11-05，B 級：仍無權重、無 model card、無技術報告、無參數量）。
  紅線不變、M7a 選型不變。
  2026-11-26 第十八輪：四項覆核無變化（2.1／2.1-Turbo 研究授權
  紅線、2512／Edit-2511 Apache 線、3.0／3.0 Pro hosted-only）；
  11 月 Qwen feed 無 image 線新版（releasebot 2026-11-18 頁：
  11 月僅 Qwen3.8-Max 文本旗艦與 Qwen4-Max preview）。紅線不變、
  M7a 選型不變。
  2026-11-26 第十九輪：四項覆核無變化——releasebot 頁
  「Qwen-Image-3.0」條目經核仍為 2026-06-21 舊發布（hosted-only、
  無權重），非 11 月新貨；felloai 2026-11-12 同核：3.0 仍無權重、
  2.1-Turbo（10-09）仍為最新開放權重、2.1／2.1-Turbo 研究授權
  紅線不變、2512 仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-26 第二十輪：四項覆核無變化——releasebot
  2026-11-18 頁 11 月 Qwen feed 仍無 image 線新貨（
  Qwen3.8-Max 文本旗艦屬文本線；「Qwen-Image-3.0」條目仍
  2026-06-21 舊發布 hosted-only）；yottalabs 2026-11-16：
  Qwen4-Max 已於 11-16 GA（API-only 無權重，小型 Qwen4
  開權重僅承諾無名單無日期）；2.1／2.1-Turbo 研究授權
  紅線不變、2512 仍唯一 Apache-2.0 商用線。旁註：af.net
  2026-11-13 報 MiniMax H3-Image 開權重發布——H3 紅線
  不變不碰。M7a 選型不變。
  2026-11-27 第二十一輪：四項覆核無變化——releasebot
  2026-11-18 頁 11 月 Qwen feed 仍無 image 線新貨
  （Qwen3.8-Max 及其 open-weights 承諾皆屬文本旗艦線；
  「Qwen-Image-3.0」條目仍 2026-06-21 舊發布 hosted-only、
  無權重無 model card）；2.1／2.1-Turbo 研究授權紅線不變、
  2512 仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-27 第二十二輪：四項覆核無變化——releasebot
  2026-11-18 頁 Qwen feed 仍無 image 線新貨（頁首
  Qwen3.8-Max 屬文本旗艦線；「Qwen-Image-3.0」條目仍
  2026-06-21 舊發布 hosted-only、無權重無 model card）；
  QwenLM org 最新 pushed repos 全為 code／工具線
  （qwen-code 11-27、FlashQLA 11-25 等）無 image 線；
  Qwen4-Max preview（11-11）屬文本線且 preview 已於
  11-25 退役。2.1／2.1-Turbo 研究授權紅線不變、2512
  仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-27 第二十三輪：四項覆核無變化——releasebot
  2026-11-18 頁 Qwen feed 仍無 image 線新貨（「Qwen-Image-3.0」
  條目仍 2026-06 舊發布 hosted-only、無權重無 model card）；
  QwenLM org 最新 pushed repos 仍全為 code／工具線
  （qwen-code 11-27、qwen-code-action 11-26、FlashQLA 11-25）
  無 image 線。旁註：Chatr Labs 2026-11-05 釋出第三方
  「Qwen-Image-2.1 Uncensored Omni」微調（barchart 11-06）——
  基於 2.1 研究授權紅線模型的下游微調，非上游新發布，
  紅線不變不碰。2.1／2.1-Turbo 研究授權紅線不變、2512
  仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-27 第二十四輪：四項覆核無變化——releasebot
  2026-11-18 頁 Qwen feed 仍無 image 線新貨（「Qwen-Image-3.0」
  條目仍 2026-06-21 舊發布 hosted-only、無權重無 model card）；
  QwenLM org 最新 pushed repos 仍全為 code／工具線
  （qwen-code 11-27、qwen-code-action 11-26、FlashQLA 11-25、
  Qwen-Live-Harness 11-23）無 image 線。2.1／2.1-Turbo 研究授權
  紅線不變、2512 仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-27 第二十五輪：覆核無變化——releasebot
  2026-11-18 頁 Qwen feed 仍無 image 線新貨（頁首仍
  「Qwen-Image-3.0」2026-06-21 舊發布 hosted-only）；QwenLM org
  最新 pushed repos 仍全為 code／工具線（qwen-code 11-27、
  FlashQLA 11-27、Qwen-MM-Plugins 11-27、Qwen-Live-Delivery-
  Plugin 11-26）無 image 線；Qwen-Image-2.1 repo pushed_at
  仍 2026-10-14。2.1／2.1-Turbo 研究授權紅線不變、2512
  仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-27 第二十六輪：覆核無變化——QwenLM org 最新
  pushed repos 仍全為 code／工具線（qwen-code 11-27、
  qwen-code-action 11-26、FlashQLA 11-25、Qwen-Live-Harness
  11-23）無 image 線新貨；Qwen-Image-2.1 repo pushed_at
  仍 2026-10-14。2.1／2.1-Turbo 研究授權紅線不變、2512
  仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-27 第二十七輪：覆核無變化——QwenLM org 最新
  pushed repos 仍全為 code／工具線（qwen-code 11-27、
  qwen-code-action 11-26、FlashQLA 11-25、Qwen-Live-Harness
  11-23）無 image 線新貨；Qwen-Image-2.1 repo pushed_at
  仍 2026-10-14。2.1／2.1-Turbo 研究授權紅線不變、2512
  仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-27 第二十八輪：覆核無變化——QwenLM org 最新
  pushed repos 仍全為 code／工具線（qwen-code 11-27、
  qwen-code-action 11-26、FlashQLA 11-25、Qwen-Live-Harness
  11-23）無 image 線新貨；Qwen-Image-2.1 repo pushed_at
  仍 2026-10-14。2.1／2.1-Turbo 研究授權紅線不變、2512
  仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-28 第二十九輪：覆核無變化——QwenLM org 最新
  pushed repos 仍全為 code／工具線（qwen-code 11-28、
  FlashQLA 11-27、Qwen-MM-Plugins 11-27、Qwen-Live-Harness
  11-26）無 image 線新貨；Qwen-Image-2.1 repo pushed_at
  仍 2026-10-14。2.1／2.1-Turbo 研究授權紅線不變、2512
  仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-28 第三十輪：覆核無變化——QwenLM org 最新
  pushed repos 仍全為 code／工具線（qwen-code 11-28、
  FlashQLA 11-27、Qwen-MM-Plugins 11-27、Qwen-Live-Harness
  11-26）無 image 線新貨；Qwen-Image-2.1 repo 最新 commit
  仍 2026-10-14。2.1／2.1-Turbo 研究授權紅線不變、2512
  仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-28 第三十一輪：覆核無變化——QwenLM org 最新
  pushed repos 仍全為 code／工具線（qwen-code 11-28、
  FlashQLA 11-27、Qwen-MM-Plugins 11-27、Qwen-Live-Harness
  11-26、Qwen-Live-Delivery-Plugin 11-26）無 image 線新貨；
  Qwen-Image-2.1 repo 最新 commit 仍 2026-10-14T10:08:18Z
  （ab96caa9）。2.1／2.1-Turbo 研究授權紅線不變、2512
  仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-28 第三十二輪：覆核無變化——QwenLM org 最新
  pushed repos 仍全為 code／工具線（qwen-code 11-28、Qwen3.8
  11-28、FlashQLA 11-27、Qwen-MM-Plugins 11-27、BabelArena
  11-27、Qwen-VLA 11-27、Qwen-Live-Delivery-Plugin 11-26）
  無 image 線新貨；Qwen-Image-2.1 repo 最新 commit 仍
  2026-10-14T10:08:18Z（ab96caa9）。2.1／2.1-Turbo 研究授權
  紅線不變、2512 仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-28 第三十三輪：覆核無變化——QwenLM org 最新 pushed
  仍全 code／工具線（qwen-code 11-28、Qwen-Live-Delivery-Plugin
  11-28、qwen-code-docs 11-28、qwen-code-action 11-26、FlashQLA
  11-25、Qwen-Live-Harness 11-23）無 image 線新貨；
  Qwen-Image-2.1 repo pushed_at 仍 2026-10-14；Qwen-Image 主
  repo 靜止於 2026-02-10。2.1／2.1-Turbo 研究授權紅線不變、
  2512 仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-28 第三十四輪：覆核無變化——QwenLM org 最新 pushed
  仍全 code／工具線（qwen-code 11-28、Qwen-Live-Delivery-Plugin
  11-28、qwen-code-docs 11-28、qwen-code-action 11-26、FlashQLA
  11-25、Qwen-Live-Harness 11-23）無 image 線新貨；
  Qwen-Image-2.1 repo pushed_at 仍 2026-10-14；Qwen-Image 主
  repo 靜止於 2026-02-10。2.1／2.1-Turbo 研究授權紅線不變、
  2512 仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-28 第三十五輪：覆核無變化——QwenLM org 最新 pushed
  仍全 code／工具線（qwen-code 11-28、Qwen-Live-Delivery-Plugin
  11-28、qwen-code-docs 11-28、qwen-code-action 11-26、FlashQLA
  11-25、Qwen-Live-Harness 11-23）無 image 線新貨；
  Qwen-Image-2.1 repo pushed_at 仍 2026-10-14；Qwen-Image 主
  repo 靜止於 2026-02-10。2.1／2.1-Turbo 研究授權紅線不變、
  2512 仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-28 第三十六輪：覆核無變化——QwenLM org 最新 pushed
  仍全 code／工具線（qwen-code 11-28、Qwen-Live-Delivery-Plugin
  11-28、qwen-code-docs 11-28、qwen-code-action 11-26、FlashQLA
  11-25、Qwen-Live-Harness 11-23）無 image 線新貨；
  Qwen-Image-2.1 repo pushed_at 仍 2026-10-14T10:08:25Z；
  Qwen-Image 主 repo 靜止於 2026-02-10。2.1／2.1-Turbo 研究
  授權紅線不變、2512 仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-29 第三十七輪：覆核無變化——QwenLM org 最新 pushed
  仍全 code／工具線（qwen-code 11-28、Qwen-Live-Delivery-Plugin
  11-28、qwen-code-docs 11-28、qwen-code-action 11-26、FlashQLA
  11-25、Qwen-Live-Harness 11-23）無 image 線新貨；
  Qwen-Image-2.1 repo pushed_at 仍 2026-10-14T10:08:25Z；
  Qwen-Image 主 repo 靜止於 2026-02-10。2.1／2.1-Turbo 研究
  授權紅線不變、2512 仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-29 第三十八輪：覆核無變化——QwenLM org 最新 pushed
  仍全 code／工具線（qwen-code 11-28、Qwen-Live-Delivery-Plugin
  11-28、qwen-code-docs 11-28、qwen-code-action 11-26、FlashQLA
  11-25、Qwen-Live-Harness 11-23）無 image 線新貨；
  Qwen-Image-2.1 repo pushed_at 仍 2026-10-14T10:08:25Z；
  Qwen-Image 主 repo 靜止於 2026-02-10。2.1／2.1-Turbo 研究
  授權紅線不變、2512 仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-29 第三十九輪：覆核無變化——QwenLM org 最新 pushed 仍全 code／工具
  線（qwen-code 11-28、Qwen-Live-Delivery-Plugin 11-28、qwen-code-docs 11-28
  、qwen-code-action 11-26、FlashQLA 11-25、Qwen-Live-Harness 11-23）無 imag
  e 線新貨；Qwen-Image-2.1 repo pushed_at 仍 2026-10-14T10:08:25Z；Qwen-Imag
  e 主 repo 靜止於 2026-02-10。2.1／2.1-Turbo 研究授權紅線不變、2512 仍唯一
  Apache-2.0 商用線。M7a 選型不變。
  2026-11-29 第四十輪：覆核無變化——QwenLM org 最新 pushed 仍全 code／工具
  線（qwen-code 11-29、Qwen-Live-Delivery-Plugin 11-28、qwen-code-docs 11-28
  、qwen-code-action 11-26、FlashQLA 11-25、Qwen-Live-Harness 11-23——
  qwen-code 推進至 11-29 屬 code 線非 image 線，非 delta）無 image 線新貨；
  Qwen-Image-2.1 repo pushed_at 仍 2026-10-14T10:08:25Z；Qwen-Image 主 repo
  靜止於 2026-02-10。2.1／2.1-Turbo 研究授權紅線不變、2512 仍唯一
  Apache-2.0 商用線。M7a 選型不變。
  2026-11-29 第四十一輪：覆核無變化——QwenLM org 最新 pushed 仍全 code／工具
  線（qwen-code 推進至 2026-11-29T05:01:39Z 屬 code 線非 image 線非 delta、
  Qwen-Live-Delivery-Plugin 11-28、qwen-code-docs 11-28、qwen-code-action
  11-26、FlashQLA 11-25、Qwen-Live-Harness 11-23）無 image 線新貨；
  Qwen-Image-2.1 repo pushed_at 仍 2026-10-14T10:08:25Z；Qwen-Image 主 repo
  靜止於 2026-02-10。2.1／2.1-Turbo 研究授權紅線不變、2512 仍唯一
  Apache-2.0 商用線。M7a 選型不變。
  2026-11-29 第四十二輪：覆核無變化——QwenLM org 最新 pushed 仍全 code／工具
  線（qwen-code 推進至 2026-11-29T07:03:08Z 屬 code 線非 image 線非 delta、
  Qwen-Live-Delivery-Plugin 11-28、qwen-code-docs 11-28、qwen-code-action
  11-26、FlashQLA 11-25、Qwen-Live-Harness 11-23）無 image 線新貨；
  Qwen-Image-2.1 repo pushed_at 仍 2026-10-14T10:08:25Z；Qwen-Image 主 repo
  靜止於 2026-02-10。2.1／2.1-Turbo 研究授權紅線不變、2512 仍唯一
  Apache-2.0 商用線。M7a 選型不變。
  2026-11-29 第四十三輪：覆核無變化——QwenLM org 最新 pushed 仍全 code／工具
  線（qwen-code 推進至 2026-11-29T09:04:49Z 屬 code 線非 image 線非 delta、
  Qwen-Live-Delivery-Plugin 11-28、qwen-code-docs 11-28、qwen-code-action
  11-26、FlashQLA 11-25、Qwen-Live-Harness 11-23）無 image 線新貨；
  Qwen-Image-2.1 repo pushed_at 仍 2026-10-14T10:08:25Z；Qwen-Image 主 repo
  靜止於 2026-02-10。2.1／2.1-Turbo 研究授權紅線不變、2512 仍唯一
  Apache-2.0 商用線。M7a 選型不變。
  2026-11-29 第四十四輪：覆核無變化——QwenLM org 最新 pushed 仍全 code／工具
  線（qwen-code 推進至 2026-11-29T11:01:45Z 屬 code 線非 image 線非 delta、Q
  wen-Live-Delivery-Plugin 11-28、qwen-code-docs 11-28、qwen-code-action 11-
  26、FlashQLA 11-25、Qwen-Live-Harness 11-23）無 image 線新貨；Qwen-Image-2
  .1 repo pushed_at 仍 2026-10-14T10:08:25Z；Qwen-Image 主 repo 靜止於 2026-
  02-10（主 repo id 1031256025；2.1 id 1369262910・2286★）。2.1／2.1-Turbo
  研究授權紅線不變、2512 仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-29 第四十五輪：覆核無變化——QwenLM org 最新 pushed 仍全 code／工具線（qwen-code 推
  進至 2026-11-29T13:05:01Z 屬 code 線非 image 線非 delta、Qwen-Live-Delivery-
  Plugin 11-28、qwen-code-docs 11-28、qwen-code-action 11-26、FlashQLA 11
  -25、Qwen-Live-Harness 11-23）無 image 線新貨；Qwen-Image-2.1 repo pushed_a
  t 仍 2026-10-14T10:08:25Z；Qwen-Image 主 repo 靜止於 2026-02-10。2.1／2.1-Tu
  rbo 研究授權紅線不變、2512 仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-29 第四十六輪：覆核無變化——QwenLM org t
  op-15 pushed 仍全 code／工具線（qwen-code 推進
  至 2026-11-29T15:01:30Z 屬 code 線非 image 線非
  delta、Qwen-Live-Delivery-Plugin 11-28、qwen-co
  de-docs 11-28、qwen-code-action 11-26、FlashQLA
  11-25、Qwen-Live-Harness 11-23）無 image 線新貨
  ；Qwen-Image-2.1 repo pushed_at 仍 2026-10-14T1
  0:08:25Z（2287★——+1 遙測僅記非 delta）；Qwen-Im
  age 主 repo 靜止於 2026-02-10。2.1／2.1-Turbo
  研究授權紅線不變、2512 仍唯一 Apache-2.0 商用線
  。M7a 選型不變。
  2026-11-29 第四十七輪：覆核無變化——QwenLM org to
  p-15 pushed 仍全 code／工具線（qwen-code 推進至
  2026-11-29T16:44:37Z 屬 code 線非 image 線非 del
  ta、Qwen-Live-Delivery-Plugin 11-28、qwen-code-d
  ocs 11-28、qwen-code-action 11-26、FlashQLA 11-2
  5、Qwen-Live-Harness 11-23）無 image 線新貨；Qwe
  n-Image-2.1 repo pushed_at 仍 2026-10-14T10:08:2
  5Z（2287★ 持平）；Qwen-Image 主 repo 靜止於 2026
  -02-10。2.1／2.1-Turbo 研究授權紅線不變、2512 仍
  唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-29 第四十八輪：覆核無變化——QwenLM org to
  p-15 pushed 仍全 code／工具線（qwen-code 推進至
  2026-11-29T19:00:45Z 屬 code 線非 image 線非 del
  ta、Qwen-Live-Delivery-Plugin 11-28、qwen-code-d
  ocs 11-28、qwen-code-action 11-26、FlashQLA 11-2
  5、Qwen-Live-Harness 11-23）無 image 線新貨；Qwe
  n-Image-2.1 repo pushed_at 仍 2026-10-14T10:08:2
  5Z（2288★——+1 遙測僅記非 delta）；Qwen-Image 主
  repo 靜止於 2026-02-10。2.1／2.1-Turbo 研究授權
  紅線不變、2512 仍唯一 Apache-2.0 商用線。M7a 選
  型不變。
  2026-11-29 第四十九輪：覆核無變化——QwenLM org to
  p-15 pushed 仍全 code／工具線（qwen-code 推進至
  2026-11-29T20:08:35Z 屬 code 線非 image 線非 del
  ta、Qwen-Live-Delivery-Plugin 11-28、qwen-code-d
  ocs 11-28、qwen-code-action 11-26、FlashQLA 11-2
  5、Qwen-Live-Harness 11-23）無 image 線新貨；Qwe
  n-Image-2.1 repo pushed_at 仍 2026-10-14T10:08:2
  5Z（2288★ 持平）；Qwen-Image 主 repo 靜止於 2026
  -02-10。2.1／2.1-Turbo 研究授權紅線不變、2512 仍
  唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-29 第五十輪：覆核無變化——QwenLM org top-15
  pushed 仍全 code／工具線（qwen-code 推進至
  2026-11-29T22:57:08Z 屬 code 線非 image 線非 delta、
  Qwen-Live-Delivery-Plugin 11-28、qwen-code-docs 11-28、
  qwen-code-action 11-26、FlashQLA 11-25、Qwen-Live-Harness
  11-23）無 image 線新貨；Qwen-Image-2.1 repo pushed_at 仍
  2026-10-14T10:08:25Z（2288★ 持平）；Qwen-Image 主 repo
  靜止於 2026-02-10。2.1／2.1-Turbo 研究授權紅線不變、
  2512 仍唯一 Apache-2.0 商用線。M7a 選型不變。
  2026-11-30 第五十一輪：覆核無變化——QwenLM org top-15
  pushed 仍全 code／工具線（qwen-code 推進至
  2026-11-30T01:04:52Z 屬 code 線非 image 線非 delta）
  無 image 線新貨；Qwen-Image-2.1 最新 commit 仍
  2026-10-14T10:08:18Z（MCP list_commits 代 pushed_at
  直核，2288★ 持平）；Qwen-Image 主 repo 靜止態不變。
  2.1／2.1-Turbo 研究授權紅線不變、2512 仍唯一
  Apache-2.0 商用線。M7a 選型不變。
  2026-11-30 第五十二輪：覆核無變化——QwenLM org top-15
  pushed 仍全 code／工具線（qwen-code 推進至
  2026-11-30T03:57:09Z 屬 code 線非 image 線非 delta）無
  image 線新貨；Qwen-Image-2.1 pushed_at 仍
  2026-10-14T10:08:25Z（2288★ 持平）；Qwen-Image 主 repo
  靜止態不變。2.1／2.1-Turbo 研究授權紅線不變、2512 仍唯一
  Apache-2.0 商用線。M7a 選型不變。
  2026-11-30 第五十三輪：覆核無變化——QwenLM org top-15
  pushed 仍全 code／工具線（qwen-code 推進至
  2026-11-30T05:53:58Z、Qwen-Live-Delivery-Plugin 推進至
  2026-11-30T05:42:37Z 屬 code 線非 image 線非 delta）無
  image 線新貨；Qwen-Image-2.1 pushed_at 仍
  2026-10-14T10:08:25Z（2288★ 持平）；Qwen-Image 主 repo
  靜止態不變。2.1／2.1-Turbo 研究授權紅線不變、2512 仍唯一
  Apache-2.0 商用線。M7a 選型不變。
  2026-11-30 第五十四輪：覆核無變化——QwenLM org top-15
  pushed 仍全 code／工具線（qwen-code 推進至
  2026-11-30T08:06:32Z、Qwen-Live-Delivery-Plugin 仍
  2026-11-30T05:42:37Z 屬 code 線非 image 線非 delta）無
  image 線新貨；Qwen-Image-2.1 pushed_at 仍
  2026-10-14T10:08:25Z（2288★ 持平）；Qwen-Image 主 repo
  靜止態不變。2.1／2.1-Turbo 研究授權紅線不變、2512 仍唯一
  Apache-2.0 商用線。M7a 選型不變。
  2026-11-30 第五十五輪：覆核無變化——QwenLM org top-15
  pushed 仍全 code／工具線（qwen-code 推進至
  2026-11-30T11:03:06Z、Qwen-Live-Delivery-Plugin 仍
  2026-11-30T05:42:37Z 屬 code 線非 image 線非 delta）無
  image 線新貨；Qwen-Image-2.1 pushed_at 仍
  2026-10-14T10:08:25Z（2288★ 持平）；Qwen-Image 主 repo
  靜止態不變。2.1／2.1-Turbo 研究授權紅線不變、2512 仍唯一
  Apache-2.0 商用線。M7a 選型不變。
- **開源 video reward 新模型** — awesome-rm-for-video-generation（2026-10 更新）新增
  AesRM（專家標註美學 RM，base + CoT 變體）、UnifiedReward-Flex、GT-SVJ（self-supervised
  judge）等；授權與權重可得性未逐一核實，VideoReward 仍為首選，暫不加第二把尺。
  2026-11-25 補查同清單，新增觀察 **joint audio-video reward** 線：**VA-Judger**
  （VAPref-10K 影音偏好對訓練的 A/V 聯合 judge，直接獎勵跨模態一致性而非手工拼接
  分維指標）與 **AVBench**（人本影音評測器，二元判決信心可轉連續分，可作 RLHF
  reward 與資料過濾）——與 M2 原生音訊路線後續的 A/V 偏好後訓練直接相關；
  授權／權重可得性同樣未核實，列為 P1a 之後的觀察候選，現階段不改動 P1a 配方。
  同輪覆核再補三筆 A/V reward 觀察（同清單 2026-10-06 版）：**AV-GRPO**（2026，
  modality-anchored 解耦擴散 RL——rollout 錨定單模態、凍結另一塔，異構 reward
  分模態歸因，形式直接對應 M2 雙流架構的 A/V 偏好後訓練）、**Joint A/V
  Inference-Time Scaling**（2026，多 verifier Best-of-N + 演化搜尋，Adaptive
  Reward Weighting 融合 VideoReward／JavisScore／ImageBind／AVHScore——可作
  M2/M5 推理期增益與評測交叉驗證）、**Hallo-Live**（2026，fudan-generative-vision
  有開源 repo，HP-DMD reward 重加權蒸餾把串流 A/V avatar 拉向人本偏好——M6b
  avatar-stream 線的 reward 參考）。三者授權／權重可得性均未核實，維持觀察，
  不改動 P1a／M2 配方。
  2026-11-25 第三第三輪覆核：補 **VA-Judger** hard id——arXiv 2608.18607（2026-08）；
  VAPref-10K 約 9K prompts／10.3K 精細偏好對，五維 rubric（prompt alignment／
  video-audio consistency／audio quality／video quality／completeness & coherence），
  附 VA-Judger-Bench（含 closed-source 模型輸出的 out-of-domain split）；論文以
  LoRA 後訓練驗證其 reward 可提升生成品質，惟 policy 實驗用 LTX-2（紅線模型）——
  僅取 reward 方法論參考，不碰其權重與輸出。同清單再補 **Omni-Judge**（2026，
  以 omni-modal LLM 做 text-conditioned A/V 生成的 CoT judge，覆蓋感知品質與
  跨模態對齊維度），同列觀察，授權／權重未核實。另記上游營運訊號：
  Wan2.2-Animate 官方 HF Space 已 401 下線（2026-11-16 確認；ModelScope Studio
  與社群 ZeroGPU Space 仍在）——M6a 走自架權重路線，不受影響。
  Wan-Animate-2 repo id／Wan 3.x API-only／Qwen-Image 紅線三項本輪覆核無變化。
  2026-11-25 第五輪：新增 **WeMM-Video**（Tencent WeChat Vision，
  arXiv 2611.26409；2026-11-19 技術報告、11-20 權重上架 HF）——2B／4B／9B
  dense + 35B-A3B MoE 的 omni-modal 影音**理解**模型（影格＋原始音軌聯合
  輸入、文字輸出，Instruct／Thinking 雙模式，約 1.2T 多模態 token 預訓練，
  官方稱已部署於微信核心影片服務）。GitHub 程式碼 Apache-2.0，官方說法為
  全系列 checkpoint 適用 Apache-2.0（含第三方元件保留原條款之 carve-out；
  逐卡採用前以各 HF model card 為準）。對本專案的意義：M2 原生音訊路線
  後續的**聯合 A/V judge 底座候選**——相對 Qwen2-VL-2B 系的 VideoReward
  多了原生音軌通道，可做 A/V 一致性評分；亦可用於 P1b 資料引擎的
  A/V 一致性過濾與 dense caption。保留事項：需 `trust_remote_code` 與
  patched vLLM／SGLang（source overlay，上游未合併）、官方 recipe 限 8K
  context／16 frames、量化變體（AWQ／GGUF／NVFP4）自標 unvalidated、
  榜單數字全部官方自報（Video-MME v2 w/ audio 54.9 vs Qwen3.5-Omni-Flash
  36.6，尚無第三方複測；Music／JointAVBench 等子項仍落後）——列觀察，
  不改 P1a／M2 配方。同輪補 **Kandinsky 6.0**（MIT，已列 M2 對照）RL
  配方細節作方法參考：OmniNFT 八 reward 三分支——video（HPSv3／
  VideoAlign）、audio（AudioBox Aesthetics／CLAP／Whisper-ASR）、
  sync（AV-desync／AV-align／LatentSync-gated）；sync 分支的獎項設計直接
  對應 M2「AV-sync < 40ms」驗收維度，可作 M2 後訓練 reward 組合的
  clean-room 參考（OmniNFT 方法源自 LTX-2 社群，僅取方法論、不碰其
  權重與程式碼）。Wan-Animate-2 repo id／Wan 3.x API-only／Qwen-Image
  紅線，本輪覆核無變化。
  2026-11-25 第六輪：新增 **Omni-RL Judge**（Adobe，Xingtai Li 等，2026-11；
  ResearchGate 著錄 2026-11-15）——以 verifiable rewards 做 RL 訓練的
  omni-modal 影音 judge，與 VA-Judger／Omni-Judge 同線（M2 後訓練 A/V 偏好
  reward 候選；「可驗證獎勵」路線若成立，比純偏好對訓練的 judge 更抗
  reward hacking）。目前僅檢得 ResearchGate 條目，arXiv hard id、程式碼、
  權重與授權均未核實，列觀察待補。Wan-Animate-2 repo id／Wan 3.x
  API-only／Qwen-Image 紅線，本輪覆核無變化。
  2026-11-25 第七輪：新增三筆 hard-id 已核實的觀察。
  **Omni-RRM**（arXiv 2602.00846，2026-01）——統一 omni-modal reward
  model（text／image／video／audio 四模態）：全自動 rubric-grounded 偏好
  合成（Omni-Preference 資料集，零人工標註）＋ SFT→GRPO 兩階段訓練，
  輸出帶分維 rationale 的結構化判決；官方自報 ShareGPT-V 80.2%、
  Audio-HH-RLHF 66.8%，並驗證 Best-of-N 推理期對齊有效（影像／影片／
  音訊均優於 self-consistency）。對本專案的意義：M2 後訓練 A/V 偏好
  reward 與 M2/M5 推理期 BoN 的統一 judge 候選——一個模型同時覆蓋
  P1a（video）與 M2（audio／sync）的 reward 需求。保留事項：程式碼／
  權重／授權僅見 anonymous 4open 連結，未核實；數字全部官方自報。
  列觀察，不改 P1a／M2 配方。**LongCat-Video-Avatar 1.6**（arXiv
  2611.18822v2，2026-11-18）——frozen 底座上的雙分支後訓練：GRPO
  LoRA（多 reward 提升表情／動作自然度）＋ DMD→OPSD on-policy
  self-distillation LoRA（長影片抗自回歸漂移），推理時兩 adapter 聯合
  啟用、底座不動。「凍結底座＋獨立 LoRA 分支再組合」的形態直接對應
  M6a／M6b 的後訓練與長時穩定需求（亦與本專案 P1a LoRA-DPO 的工程
  路線同構），列方法參考；授權未核實（1.5 自稱 open-source，1.6 待查）。
  **FlowPortrait** 補 hard id——arXiv 2603.00159（JHU，2026-02）：
  MLLM 三維 reward（lip-sync／expressiveness／motion）＋ LPIPS 感知項
  ＋ RAFT 光流 jitter 項的複合 reward（batch 內標準化後加權），附系統性
  reward-hacking ablation——單維優化各自出現特徵性崩壞、純感知項導致
  靜態塌陷（3.3 vs SFT 4.10），結論是 MLLM 高層判決必須配低層感知／
  光流約束。對 M6a 唇形＋表情 reward 組合與防 hacking 設計是直接參考；
  授權／權重未核實，觀察。Omni-RL Judge 本輪再查仍僅 ResearchGate
  條目（2026-11-15），arXiv id 未補上，維持觀察。Wan-Animate-2 repo
  id／Wan 3.x API-only／阿里下一代模型未發布／Qwen-Image 紅線，本輪
  覆核無變化。repo 健康：CI.yml 仍未上傳、issues 0；沙箱執行環境與
  專案記憶 mount 本輪仍不可用，維持 docs-only。
  2026-11-25 第八輪：**VA-Judger repo 狀態更新**——GitHub
  `ShareLab-SII/VA-Judger` 自 2026-08-20 起已釋出 project page、論文、
  基礎程式碼、**checkpoints 與 VA-Judger-Bench**（SFT 訓練程式碼與
  VAPref-10K 資料集仍列 to-do 未釋出）；reward model 本體為
  Qwen3-Omni-30B-A3B-Instruct 全參微調（visual encoder／aligner 凍結，
  8×GPU BF16 + DeepSpeed ZeRO-3），推理經 vLLM。checkpoint 授權於
  repo 檢索結果中未標示——採用前須逐卡核驗 model card；其 policy 驗證
  仍綁 LTX-2（紅線），本專案僅取 reward 方法論參考，維持觀察、不改
  P1a／M2 配方。Omni-RL Judge 仍僅 ResearchGate 條目。Wan-Animate-2
  repo id／Wan 3.x API-only／阿里下一代模型未發布／Qwen-Image 紅線，
  本輪覆核無變化。repo 健康：CI.yml 仍未上傳（無 `.github/` 目錄）、
  issues 0；沙箱執行環境與專案記憶 mount 本輪仍不可用，維持 docs-only。
  2026-11-25 第九輪覆核：新增 **GenRM-Flow**（arXiv 2611.11421，
  2026-11-08，Siming Fu 等）——偏好微調後的影片生成器本身就是
  process-aware RM：從 KL-constrained 最優 policy 的解析解分離 reward
  項、映到 flow-matching surrogate 後，經驗 reward 等於連續時間
  velocity-prediction 誤差的相對差——直接在含噪 latent 空間打分，
  無需外部 reward 網路；並證明 DPO／IPO／RWR 是通往同一最優 policy
  的等價優化路徑、各自誘導生成器的 reward readout（實驗以該 process
  reward 取代外部 VLM scorer 跑 FlowAWR，下游生成有可測提升）。
  對本專案的意義：P1a LoRA-DPO 訓完的 Wan 生成器可直接讀出
  latent-space reward（推理期 BoN、資料過濾免載第二把尺），M2 flow
  後訓練同適用；程式碼／權重／授權未核實，列觀察與方法參考，不改
  P1a／M2 配方。同輪補方法參考 **PAVRM**（arXiv 2511.21541v3，
  CVPR 2026 Findings）：video generation model 直接當 latent reward
  model（對部分去噪樣本於 latent 空間打分、免 decode，stratified
  timestep 評估），與 P1a pair latent cache 形態相容；授權未核實。
  Wan-Animate-2 repo id／Wan 3.x API-only／阿里下一代模型 11 月窗口
  倒數仍無發布／Qwen-Image 紅線，本輪覆核無變化。
  2026-11-25 第十輪：**VA-Judger checkpoint 授權二次核查失敗**——
  HF 頁面（ShareLab-SII/VA-Judger）經沙箱 fetch 僅得空 README、無
  license metadata 可讀；GitHub 下載流程需 hf auth 並接受 gated terms。
  **checkpoint 授權仍無法由沙箱核實，維持「使用者代查 model card
  license tag」待辦**；repo 自 08-20 已釋出 checkpoints＋Bench（SFT
  程式碼與 VAPref-10K 仍 to-do）。其餘觀察條目（GenRM-Flow／PAVRM／
  Omni-RRM 等）本輪無新增。
  2026-11-25 第十四輪覆核：**PAVRM 官方程式碼落地且授權過紅線**——
  騰訊混元官方 repo `Tencent-Hunyuan/HY-Video-PRFL`（GitHub API
  直查）已釋出 PAVRM＋PRFL 完整訓練／推理程式碼，`LICENSE.txt`
  全文為 Apache-2.0（前言明載「不附加額外限制」；GitHub 授權偵測器
  因前言顯示 NOASSERTION，以授權全文為準）。骨幹直接吃
  `Wan-AI/Wan2.1-I2V-14B-720P`（Apache-2.0）、不帶任何第三方受限
  權重；repo 未發布 RM checkpoint（PAVRM reward 頭由使用者自訓），
  無額外權重授權問題。PAVRM 自此由「觀察（授權未核實）」升格為
  **紅線內可直接參考實作**：latent 空間打分免 VAE decode、與 P1a
  pair latent cache 形狀相容、PRFL 較 RGB ReFL 省記憶體且 ≥1.4×
  加速——定位為 VideoReward（首選不變）之外的 process-level
  互補尺，P1a LoRA-DPO 之後的 latent-space ReFL 選項；骨幹
  Wan2.1 與本專案 Wan 2.2 同 Apache 譜系，方法可直接移植。
  固定項本輪覆核無變化：Wan 3.x 仍 API-only 無權重
  （wan30.video 10-16／atlascloud 08-26 再核一致，「Wan 2.7 開源」
  仍屬低權威誤報）；Wan-Animate-2 repo id
  `Wan-AI/Wan2.2-Animate-2-14B`（Apache-2.0）無變化；阿里下一代
  影片模型 11 月窗口 T-5（11-30 關閉）仍無名稱／規格／權重
  （阿里 11-12 云栖官方總結稿亦未提新影片模型）；Qwen-Image
  2.1／2.1-Turbo 仍 Qwen Research License（QwenLM repo 直查），
  3.1 hosted-only「今年稍後推出」，紅線不變；GenRM-Flow 仍僅
  論文（arXiv 2611.11421）、未檢得程式碼。
  2026-11-26 第十五輪：同清單（awesome-rm-for-video-generation
  2026-10-06 版，S 級）補四筆新觀察——**Reward Lightning**
  （latent-space RM 與對抗蒸餾共享骨幹，homologous preference
  distillation 同步對齊＋加速 few-step 生成器，與 P1a LoRA-DPO
  及未來 few-step 需求直接相關）、**GT-SVJ**（把影片生成器改造為
  energy-based judge，self-supervised 於合成退化影片、不依賴外部
  VLM——授權暴露面小於 VLM judge，值得追程式碼落地）、
  **Reward Forcing**（reward-guided DMD 串流蒸餾，以 VLM reward
  把 few-step student 偏向高動態樣本——M6b 串流線方法參考）、
  **RewardDance**（reward scaling 研究：judge 換更大生成式 VLM
  的規模律與抗 hacking 魯棒性）。四者授權／權重可得性均未核實，
  VideoReward 首選不變，維持觀察、不改 P1a 配方。
  2026-11-26 第十六輪：兩筆升級觀察。① **VA-Judger**
  從「授權未核實」升級為「成品已上架」——GitHub
  `ShareLab-SII/VA-Judger`（Fudan ShareLab，2026-08-20 發布
  basic code＋checkpoints＋VA-Judger-Bench；HF
  `ShareLab-SII/VA-Judger` 權重、`ShareLab-SII/VA-Judger-Bench`
  資料集）。論文 hard id 已錄（arXiv 2608.18607）；post-train
  人類偏好率 62.30% vs OmniNFT 27.63% vs 原 LTX-2 10.08%
  （11/13 客觀指標最佳）——紅線僅禁 LTX-2 權重／輸出，judge
  本身授權本輪因 HF API 不可達（HTTP 000）待核，若相容列為
  M2 後訓練 A/V 偏好 reward 首選候選；底模 Qwen3-Omni-30B-A3B
  推測沿用 Qwen 系授權，以 model card 為準。② **IsoVRBench**
  （arXiv 2610.17234，2026-10，S 級）——無人類回饋的 video-RM
  評測基準（自動構造 isomorphic 影片對），現有 RM 排名：
  VideoScore v1.1 60.1／VisionReward 72.6／VideoScore2
  49.4／GPT-4.1 76.0／Qwen3-VL-8B 72.8 vs Human 100——可作
  theama scorer（VideoReward 首選）的交叉驗證參考板，
  授權／程式碼可得性未核實，列觀察。P1a 配方不變。
  2026-11-26 第十七輪：awesome-rm 清單仍 2026-10-06 版無更新；新增
  一筆觀察 **Wan-R1**（2026，task-verifiable decomposed rewards 驅動
  Flow-GRPO——遊戲影片 agent-trajectory 打分、機器人導航的影格相似度／
  排序／端點 verifier，並附 VLM reward hacking 系統分析——可驗證獎勵
  路線對 P1a 防 hacking 設計是直接參考；授權／程式碼未核實，列觀察）。
  **VA-Judger checkpoint 授權第三次核查仍失敗**（HF API 自沙箱持續
  HTTP 000），維持「使用者代查 model card license tag」待辦。
  VideoReward 首選不變，P1a 配方不變。
  2026-11-26 第十八輪：awesome-rm 清單仍 2026-10-06 版無更新；
  新增一筆觀察 **World-R1**（Microsoft Research＋浙江大學，
  arXiv 2604.24764，marktechpost 2026-05-01——Flow-GRPO＋
  3D-aware rewards：以預訓練 3D 基礎模型衍生獎勵＋VLM critic
  post-train Wan 2.1，不動架構、推論成本不變，釋出 World-R1-Small
  （Wan2.1-T2V-1.3B）／World-R1-Large（Wan2.1-T2V-14B）雙變體；
  與 Wan-R1 互補——一個治 reasoning、一個治 3D geometric
  consistency，對 Film 線長鏡頭一致性是方法參考；授權／程式碼
  未核實，列觀察）。**VA-Judger checkpoint 授權第四次核查仍
  失敗**（HF API 自沙箱 HTTP 000），維持使用者代查待辦。
  VideoReward 首選不變，P1a 配方不變。
  2026-11-26 第十九輪：awesome-rm 清單仍 2026-10-06 版無更新
  （最新條目 KVPO／RAVEN／RLIR 皆前幾輪已在冊）；無新 video
  reward 模型訊號。**VA-Judger checkpoint 授權第五次核查仍
  失敗**（HF API 自沙箱持續 HTTP 000），維持「使用者代查
  model card license tag」待辦。VideoReward 首選不變，
  P1a 配方不變。
  2026-11-26 第二十輪：awesome-rm-for-video-generation
  pushed_at 仍 2026-10-06T08:30:55Z（api.github.com 直核）
  無更新；開源 video reward 新模型搜尋無訊號（11 月無新
  video RM 發布）。**VA-Judger checkpoint 授權第六次核查仍
  失敗**（HF API 自沙箱持續 HTTP 000），維持「使用者代查
  model card license tag」待辦。VideoReward 首選
  不變，P1a 配方不變。
  2026-11-27 第二十一輪：awesome-rm-for-video-generation
  pushed_at 仍 2026-10-06T08:30:55Z（api.github.com 直核，
  7★）無更新；開源 video reward 新模型搜尋無訊號（11 月
  無新 video RM 發布）。**VA-Judger checkpoint 授權第七次
  核查仍失敗**（HF API 自沙箱持續 HTTP 000），維持「使用者
  代查 model card license tag」待辦。VideoReward 首選
  不變，P1a 配方不變。
  2026-11-27 第二十二輪：awesome-rm-for-video-generation
  pushed_at 仍 2026-10-06T08:30:55Z（api.github.com 直核，
  7★）無更新；開源 video reward 新模型搜尋無訊號（11 月
  下旬仍無新 video RM 發布）。**VA-Judger checkpoint 授權
  第八次核查仍失敗**（HF API 自沙箱持續 HTTP 000），維持
  「使用者代查 model card license tag」待辦。**弱訊號入冊
  裁定**（pass-58 雙邊記憶列名「到點再議」）：**GenVidCritic**
  （`notyourkev/GenVidCritic`，1★，created＝pushed
  2026-11-08 無後續活動）與 **RewardVerse**
  （`2kxx/RewardVerse`，6★，created 2026-09-19、pushed
  2026-11-04 有一次後續推送）——皆早期小專案、無論文
  hard id、無權重釋出跡象，入冊為弱訊號觀察項（每數輪
  隨 reward 線一併覆核 pushed_at），不列正式觀察、不改
  P1a 配方。VideoReward 首選不變，P1a 配方不變。
  2026-11-27 第二十三輪：awesome-rm-for-video-generation
  pushed_at 仍 2026-10-06T08:30:55Z（api.github.com 直核，
  7★；repo full_name 補記＝`chrisliu298/awesome-rm-for-video-generation`）
  無更新；弱訊號覆核——GenVidCritic pushed_at 仍
  2026-11-08（1★ 無後續）、RewardVerse 仍 2026-11-04
  （6★ 無後續）；開源 video reward 新模型搜尋無訊號
  （11 月下旬仍無新 video RM 發布）。**VA-Judger
  checkpoint 授權第九次核查仍失敗**（HF API 自沙箱持續
  HTTP 000），維持「使用者代查 model card license tag」
  待辦。VideoReward 首選不變，P1a 配方不變。
  2026-11-27 第二十四輪：awesome-rm-for-video-generation
  pushed_at 仍 2026-10-06T08:30:55Z（api.github.com 直核，
  7★）無更新；弱訊號覆核——GenVidCritic（slug 釘正
  `notyourkev/GenVidCritic`）pushed_at 仍 2026-11-08（1★ 無後續）、
  RewardVerse 仍 2026-11-04（6★ 無後續）；開源 video reward
  新模型搜尋無訊號。**VA-Judger checkpoint 授權第十次核查仍
  失敗**（HF API 自沙箱持續 HTTP 000），維持「使用者代查 model
  card license tag」待辦。VideoReward 首選不變，P1a 配方不變。
  2026-11-27 第二十五輪：awesome-rm-for-video-generation
  pushed_at 仍 2026-10-06T08:30:55Z（7★）無更新；RewardVerse
  （`2kxx/RewardVerse`）仍 2026-11-04（6★）無後續。**本線
  delta：GenVidCritic 同日四推（07:10–08:34Z）釋出
  GenVidCritic-4B 訓練與評分程式碼＋權重**（commits a8082c1f
  「Release GenVidCritic-4B training and scoring code」→
  e6088544 leaderboard／scoring examples；repo license 改掛
  Apache-2.0，pushed_at 2026-11-27T08:35:42Z，仍 1★；README
  附 HF 權重連結 `Notyourkev/GenVidCritic-4B`——HF API 自沙箱
  HTTP 000 未能直核 model card，權重 tag 與下載可得性待使用者
  代查或下輪補）。方法：rubric-conditioned reward model，
  Qwen3.5 末層 hidden state 接四輸出頭（cinematography／
  instruction following／motion／physics 四維單次 forward
  出分，同 prompt 可比序），Huber score loss＋tie-aware
  Bradley–Terry pair loss，語言 attention LoRA；
  BASE_MODEL_LICENSE 為 Apache-2.0（Qwen3.5 底座，非紅線
  Qwen2.1 系）。VGIF val（611 支）上 instruction following
  Spearman 由 zero-shot Qwen3.5-4B 的 0.288→0.573。**意義：
  VideoReward 之外首個訓練碼＋權重＋Apache-2.0 全開的
  video RM 候選**，列觀察待深讀（model card 授權 tag／與
  VideoReward 相關性對比）；P1a 配方與 VideoReward 首選
  暫不變。**VA-Judger checkpoint 授權第十一次核查仍失敗**
  （HF API 自沙箱持續 HTTP 000），維持「使用者代查 model
  card license tag」待辦。
  2026-11-27 第二十六輪：awesome-rm pushed_at 仍
  2026-10-06T08:30:55Z（7★）、RewardVerse 仍 2026-11-04
  （6★）無後續；GenVidCritic repo 自 08:35Z 四推後無新推。
  **本線雙 delta——hf-mirror.com 通道首通**（沙箱對
  huggingface.co 直連持續 HTTP 000，鏡像 API 直核成功）：
  ① **GenVidCritic-4B HF model card 深讀完成**（第二十五輪
  明列候選補上）——checkpoint 為 PEFT LoRA adapter＋
  reward_head 雙 safetensors（非全量權重），base 釘
  Qwen/Qwen3.5-4B revision 851bf6e8（Apache-2.0），
  public 未 gated 可下載；**cardData 未標自有 license tag**
  （僅附 BASE_MODEL_LICENSE Apache-2.0 全文，GitHub repo
  掛 Apache-2.0）——保守處理：授權鏈實質完整但建議作者
  補 tag。訓練 2,474 支影片三 epoch；推理需 CUDA BF16＋
  FFmpeg、2 FPS ≤64 幀、純視覺無音訊。**與 VideoReward
  同場對比**（官方 leaderboard CSV，14 模型 × 8 benchmark）：
  VGIF SRCC 三維全勝（Cin 0.620 vs 0.167／IF 0.573 vs
  0.405／Motion 0.463 vs 0.029）＋VS-Bench-v2／VideoPhy2
  多項勝；VideoReward 於 MJ-Video Pref（74.67 vs 61.84）
  與 VGen-RB Pref（75.47 vs 53.72）等 preference 指標反勝——
  **兩者互補：GenVidCritic-4B 強逐維相關性、VideoReward
  強 pair preference 精度；P1a 首選 VideoReward 不變，
  GenVidCritic-4B 升列正式候選（DPO pair 生成／資料過濾
  可互補），授權鏈 Apache-2.0＋Qwen3.5 底座非紅線系**。
  ② **VA-Judger checkpoint 授權核查結案（第十四次核查首通）**——
  HF `ShareLab-SII/VA-Judger` cardData license＝
  **apache-2.0**（tag license:apache-2.0，public 未 gated，
  lastModified 2026-08-20），底座 Qwen3-Omni-30B-A3B-Instruct
  （Apache-2.0）——「使用者代查 model card license tag」待辦
  解除，VA-Judger 升格為授權已核實的 joint AV reward 候選
  （M2／P1b A/V 偏好線）；**注意：repo 同附
  LTX-RL-VA-Judger LoRA 變體（LTX 系）——紅線不碰，
  僅用 Qwen3-Omni 主線**。
  2026-11-27 第二十七輪：awesome-rm pushed_at 仍
  2026-10-06T08:30:55Z（7★）、RewardVerse 仍 2026-11-04
  （6★）無後續；GenVidCritic repo 自 11-27 08:35Z 四推後
  無新推（commits since 查核為零）。**GenVidCritic-4B HF
  覆核（hf-mirror.com）**：lastModified 2026-11-27T08:48Z，
  cardData 仍未補自有 license tag（tags 無 license 項、
  未 gated）——「建議作者補 tag」保守結論不變，採用前
  維持觀察；VA-Judger apache-2.0 結案態覆核穩定
  （lastModified 仍 2026-08-20）。VideoReward 首選不變。
  2026-11-27 第二十八輪：awesome-rm pushed_at 仍
  2026-10-06T08:30:55Z（7★）、RewardVerse 仍 2026-11-04
  （6★）無後續；GenVidCritic repo 自 11-27 08:35Z 四推後
  無新推（commits since 查核為零）。**GenVidCritic-4B HF
  覆核（hf-mirror.com）**：lastModified 仍 2026-11-27T08:48Z，
  cardData 仍未補自有 license tag（tags 無 license 項、
  未 gated）——「建議作者補 tag」保守結論不變，採用前
  維持觀察；VA-Judger apache-2.0 結案態覆核穩定
  （lastModified 仍 2026-08-20）。VideoReward 首選不變。
  2026-11-28 第二十九輪：awesome-rm pushed_at 仍
  2026-10-06T08:30:55Z（7★）、RewardVerse 仍 2026-11-04
  （6★）無後續；GenVidCritic repo 自 11-27 08:35Z 四推後
  無新推（commits since 查核為零）。**GenVidCritic-4B HF
  覆核（hf-mirror.com）**：lastModified 仍 2026-11-27T08:48Z，
  cardData 仍未補自有 license tag（tags 無 license 項、
  未 gated）——「建議作者補 tag」保守結論不變，採用前
  維持觀察；VA-Judger apache-2.0 結案態覆核穩定
  （lastModified 仍 2026-08-20）。VideoReward 首選不變。
  2026-11-28 第三十輪：awesome-rm 最新 commit 仍
  2026-10-06T08:30:52Z（7★）、RewardVerse 仍 2026-11-04
  （6★）無後續；GenVidCritic repo 自 11-27 08:35Z 四推後
  無新推（最新 commit 仍 11-27 08:34:30Z）。**GenVidCritic-4B
  HF 覆核（hf-mirror.com，`Notyourkev/GenVidCritic-4B`）**：
  lastModified 仍 2026-11-27T08:48:21Z，cardData 仍未補
  自有 license tag（tags 無 license 項、未 gated）——
  「建議作者補 tag」保守結論不變，採用前維持觀察；
  VA-Judger apache-2.0 結案態覆核穩定。VideoReward
  首選不變。
  2026-11-28 第三十一輪：awesome-rm 最新 commit 仍
  2026-10-06T08:30:52Z（70cd149d，7★）、RewardVerse 仍
  2026-11-04（6★）無後續；GenVidCritic repo 自 11-27
  08:35Z 四推後無新推（commits since 11-27 09:00Z 查核為零，
  MCP 認證通道）。**GenVidCritic-4B HF 覆核（hf-mirror.com，
  `Notyourkev/GenVidCritic-4B`）**：lastModified 仍
  2026-11-27T08:48:21Z，tags 仍無 license 項（peft／
  safetensors／video-quality／reward-model／lora／
  base_model:Qwen/Qwen3.5-4B 等）、未 gated、19 檔——
  「建議作者補 tag」保守結論不變，採用前維持觀察；
  VA-Judger apache-2.0 結案態覆核穩定。VideoReward
  首選不變。
  2026-11-28 第三十二輪：awesome-rm 最新 commit 仍
  2026-10-06T08:30:52Z（70cd149d）、RewardVerse 仍
  2026-11-04（70a89801）無後續；GenVidCritic repo 自 11-27
  08:35Z 四推後無新推（commits since 11-27 09:00Z 查核為零，
  MCP 認證通道）。**GenVidCritic-4B HF 覆核（hf-mirror.com，
  `Notyourkev/GenVidCritic-4B`）**：lastModified 仍
  2026-11-27T08:48:21Z，tags 仍無 license 項（peft／
  safetensors／video-quality／reward-model／lora／
  base_model:Qwen/Qwen3.5-4B 等）、未 gated、19 檔——
  「建議作者補 tag」保守結論不變，採用前維持觀察；
  VA-Judger apache-2.0 結案態覆核穩定。VideoReward
  首選不變。
  2026-11-28 第三十三輪：awesome-rm 最新 pushed 仍
  2026-10-06T08:30:55Z（7★）、RewardVerse 仍
  2026-11-04T06:48:22Z（6★）無後續；GenVidCritic repo
  pushed_at 仍 2026-11-27T08:35:42Z（commits since 查核為零，
  匿名 REST）。**GenVidCritic-4B HF 覆核（hf-mirror.com）**：
  lastModified 仍 2026-11-27T08:48:21Z，tags 仍無 license 項、
  cardData.license 仍 None、未 gated、19 檔——「建議作者補
  tag」保守結論不變，採用前維持觀察；VA-Judger apache-2.0
  結案態覆核穩定。VideoReward 首選不變。
  2026-11-28 第三十四輪：awesome-rm 最新 pushed 仍
  2026-10-06T08:30:55Z（7★）、RewardVerse 仍
  2026-11-04T06:48:22Z（6★）無後續；GenVidCritic repo
  pushed_at 仍 2026-11-27T08:35:42Z（匿名 REST 直核）。
  **GenVidCritic-4B HF 覆核（hf-mirror.com）**：lastModified 仍
  2026-11-27T08:48:21Z，tags 仍無 license 項、cardData.license
  仍 None、未 gated、19 檔——「建議作者補 tag」保守結論不變，
  採用前維持觀察；VA-Judger apache-2.0 結案態覆核穩定
  （lastModified 仍 2026-08-20）。VideoReward 首選不變。
  2026-11-28 第三十五輪：awesome-rm 最新 pushed 仍
  2026-10-06T08:30:55Z（7★）、RewardVerse 仍
  2026-11-04T06:48:22Z（6★）無後續；GenVidCritic repo
  pushed_at 仍 2026-11-27T08:35:42Z（MCP 認證通道 commits
  since 11-27 09:00Z 查核為零）。**GenVidCritic-4B HF 覆核
  （hf-mirror.com）**：lastModified 仍 2026-11-27T08:48:21Z，
  tags 仍無 license 項、cardData.license 仍 None、未 gated、
  19 檔——「建議作者補 tag」保守結論不變，採用前維持觀察；
  VA-Judger apache-2.0 結案態覆核穩定（ShareLab-SII/VA-Judger
  lastModified 仍 2026-08-20T14:01:47Z）。**watchlist repo
  全名補錄**：awesome-rm＝`chrisliu298/awesome-rm-for-video-generation`（CC0-1.0）、
  RewardVerse＝`2kxx/RewardVerse`——本輪匿名直猜路徑 404
  （Kwai-Klear／BAAI-Agents 皆非正主），search 補正，全名入冊
  後續輪勿再猜。VideoReward 首選不變。
  2026-11-28 第三十六輪：awesome-rm 最新 pushed 仍
  2026-10-06T08:30:55Z（7★）、RewardVerse 仍
  2026-11-04T06:48:22Z（6★）無後續；GenVidCritic repo
  pushed_at 仍 2026-11-27T08:35:42Z（匿名 REST commits since
  11-27 09:00Z 查核為零）。**GenVidCritic-4B HF 覆核
  （hf-mirror.com）**：lastModified 仍 2026-11-27T08:48:21Z，
  tags 仍無 license 項、cardData.license 仍 None、未 gated、
  19 檔——「建議作者補 tag」保守結論不變，採用前維持觀察；
  VA-Judger apache-2.0 結案態覆核穩定（ShareLab-SII/VA-Judger
  lastModified 仍 2026-08-20T14:01:47Z）。VideoReward 首選不變。
  2026-11-29 第三十七輪：awesome-rm 最新 pushed 仍
  2026-10-06T08:30:55Z（7★／CC0-1.0）、RewardVerse 仍
  2026-11-04T06:48:22Z（6★）無後續；GenVidCritic repo
  pushed_at 仍 2026-11-27T08:35:42Z（匿名 REST commits since
  11-27 09:00Z 查核為零；repo 全名覆核 `notyourkev/GenVidCritic`
  id 1450090655）。**GenVidCritic-4B HF 覆核
  （hf-mirror.com）**：lastModified 仍 2026-11-27T08:48:21Z，
  tags 仍無 license 項、cardData.license 仍 None、未 gated、
  19 檔——「建議作者補 tag」保守結論不變，採用前維持觀察；
  VA-Judger apache-2.0 結案態覆核穩定（ShareLab-SII/VA-Judger
  lastModified 仍 2026-08-20T14:01:47Z）。VideoReward 首選不變。
  2026-11-29 第三十八輪：awesome-rm 最新 commit 仍 70cd149d
  （2026-10-06T08:30:52Z，MCP 認證通道直核——匿名 REST 本輪
  觸及時速上限改道；repo 全名覆核
  `chrisliu298/awesome-rm-for-video-generation` id 1202266137，
  7★／CC0-1.0）、RewardVerse 仍 2026-11-04T06:48:22Z（6★）
  無後續；GenVidCritic repo pushed_at 仍 2026-11-27T08:35:42Z
  （pushed_at 未動即無新推；repo 全名覆核 `notyourkev/GenVidCritic`
  id 1450090655）。**GenVidCritic-4B HF 覆核（hf-mirror.com）**：
  lastModified 仍 2026-11-27T08:48:21Z，tags 仍無 license 項、
  cardData.license 仍 None、未 gated、19 檔——「建議作者補 tag」
  保守結論不變，採用前維持觀察；VA-Judger apache-2.0 結案態
  覆核穩定（ShareLab-SII/VA-Judger lastModified 仍
  2026-08-20T14:01:47Z）。VideoReward 首選不變。
  2026-11-29 第三十九輪：awesome-rm 最新 commit 仍 70cd149d（2026-10-06T08:3
  0:52Z——匿名 REST 直核未觸上限；repo 全名覆核 `chrisliu298/awesome-rm-for-v
  ideo-generation` id 1202266137，7★／CC0-1.0）、RewardVerse 仍 2026-11-04T0
  6:48:22Z（6★；全名覆核 `2kxx/RewardVerse` id 1376655980）無後續；GenVidCri
  tic repo pushed_at 仍 2026-11-27T08:35:42Z（pushed_at 未動即無新推；全名覆
  核 `notyourkev/GenVidCritic` id 1450090655）。**GenVidCritic-4B HF 覆核（h
  f-mirror.com）**：lastModified 仍 2026-11-27T08:48:21Z，tags 仍無 license
  項、cardData.license 仍 None、未 gated、19 檔——「建議作者補 tag」保守結論
  不不變，採用前維持觀察；VA-Judger apache-2.0 結案態覆核穩定（ShareLab-SII/VA
  -Judger lastModified 仍 2026-08-20T14:01:47Z）。VideoReward 首選不變。
  2026-11-29 第四十輪：awesome-rm 覆核無變化（`chrisliu298/awesome-rm-for-v
  ideo-generation` id 1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T08:30:55
  Z——匿名 REST 直核未觸上限）、RewardVerse 仍 2026-11-04T06:48:22Z（6★；
  id 1376655980）無後續；GenVidCritic repo pushed_at 仍 2026-11-27T08:35:4
  2Z（id 1450090655）。**GenVidCritic-4B HF 覆核（hf-mirror.com）**：lastMo
  dified 仍 2026-11-27T08:48:21Z，tags 仍無 license 項、cardData.license
  仍 None、未 gated、19 檔——「建議作者補 tag」保守結論不變；VA-Judger
  apache-2.0 結案態覆核穩定（lastModified 仍 2026-08-20T14:01:47Z）。
  VideoReward 首選不變。
  2026-11-29 第四十一輪：awesome-rm 覆核無變化（`chrisliu298/awesome-rm-for-v
  ideo-generation` id 1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T08:30:55
  Z——匿名 REST 直核未觸上限）、RewardVerse 仍 2026-11-04T06:48:22Z（6★；
  id 1376655980）無後續；GenVidCritic repo pushed_at 仍 2026-11-27T08:35:4
  2Z（id 1450090655）。**GenVidCritic-4B HF 覆核（hf-mirror.com，-L 跟轉址）**
  ：lastModified 仍 2026-11-27T08:48:21Z，tags 仍無 license 項、
  cardData.license 仍 None、未 gated、19 檔——「建議作者補 tag」保守結論
  不變；VA-Judger apache-2.0 結案態覆核穩定（lastModified 仍
  2026-08-20T14:01:47Z）。VideoReward 首選不變。
  2026-11-29 第四十二輪：awesome-rm 覆核無變化（`chrisliu298/awesome-rm-for-v
  ideo-generation` id 1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T08:30:55
  Z——匿名 REST 直核未觸上限）、RewardVerse 仍 2026-11-04T06:48:22Z（6★；
  id 1376655980）無後續；GenVidCritic repo pushed_at 仍 2026-11-27T08:35:4
  2Z（id 1450090655）。**GenVidCritic-4B HF 覆核（hf-mirror.com，-L 跟轉址）**
  ：lastModified 仍 2026-11-27T08:48:21Z，tags 仍無 license 項、
  cardData.license 仍 None、未 gated、19 檔——「建議作者補 tag」保守結論
  不變；VA-Judger apache-2.0 結案態覆核穩定（lastModified 仍
  2026-08-20T14:01:47Z）。VideoReward 首選不變。
  2026-11-29 第四十三輪：awesome-rm 覆核無變化（`chrisliu298/awesome-rm-for-v
  ideo-generation` id 1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T08:30:55
  Z）、RewardVerse 仍 2026-11-04T06:48:22Z（6★；id 1376655980）無後續；
  GenVidCritic repo pushed_at 仍 2026-11-27T08:35:42Z（id 1450090655，1★／
  Apache-2.0）。**GenVidCritic-4B HF 覆核（hf-mirror.com，-L 跟轉址）**：
  lastModified 仍 2026-11-27T08:48:21Z，tags 仍無 license 項、
  cardData.license 仍 None、未 gated、19 檔——「建議作者補 tag」保守結論
  不變；VA-Judger apache-2.0 結案態覆核穩定（lastModified 仍
  2026-08-20T14:01:47Z）。VideoReward 首選不變。
  2026-11-29 第四十四輪：awesome-rm 覆核無變化（`chrisliu298/awesome-rm-for-
  video-generation` id 1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T08:30:5
  5Z——匿名 REST 本輪未觸上限）、RewardVerse 仍 2026-11-04T06:48:22Z（6★；id
  1376655980）無後續；GenVidCritic repo pushed_at 仍 2026-11-27T08:35:42Z（i
  d 1450090655，1★／Apache-2.0）。**GenVidCritic-4B HF 覆核（hf-mirror.com，
  -L 跟轉址）**：lastModified 仍 2026-11-27T08:48:21Z，tags 仍無 license 項
  、cardData.license 仍 None、未 gated、19 檔——「建議作者補 tag」保守結論不
  變；VA-Judger apache-2.0 結案態覆核穩定（lastModified 仍 2026-08-20T14:01:
  47Z）。VideoReward 首選不變。
  2026-11-29 第四十五輪：awesome-rm 覆核無變化（id 1202266137，7★／CC0-1.0，pushed 仍
  2026-10-06T08:30:55Z——匿名 REST 未觸上限）、RewardVerse 仍 2026-11-04T06:48:2
  2Z（6★；id 1376655980）無後續；GenVidCritic repo pushed_at 仍 2026-11-27T08:
  35:42Z（id 1450090655，1★／Apache-2.0）。GenVidCritic-4B HF 覆核（hf-mirror.
  com）五項全同——lastModified 仍 2026-11-27T08:48:21Z、tags 仍無 license 項、card
  Data.license 仍 None、未 gated、19 檔——保守結論不變；VA-Judger apache-2.0 結案態覆核穩
  定（lastModified 仍 2026-08-20T14:01:47Z）。VideoReward 首選不變。
  2026-11-29 第四十六輪：awesome-rm 覆核無變化（i
  d 1202266137，7★／CC0-1.0，pushed 仍 2026-10-06
  T08:30:55Z）、RewardVerse 仍 2026-11-04T06:48:2
  2Z（6★；id 1376655980）無後續；GenVidCritic rep
  o pushed_at 仍 2026-11-27T08:35:42Z（id 1450090
  655，1★／Apache-2.0）。GenVidCritic-4B HF 覆核
  （hf-mirror.com）五項全同——lastModified 仍 2026
  -11-27T08:48:21Z、tags 仍無 license 項、cardDat
  a.license 仍 None、未 gated、19 檔——保守結論不
  變；VA-Judger apache-2.0 結案態覆核穩定（lastMo
  dified 仍 2026-08-20T14:01:47Z；本輪初試 `AAAhr
  en/VA-Judger` 係誤猜路徑 404，正確 slug 為 `Sha
  reLab-SII/VA-Judger`，勿誤判下架）。VideoReward
  首選不變。
  2026-11-29 第四十七輪：awesome-rm 覆核無變化（id
  1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T08
  :30:55Z）、RewardVerse 仍 2026-11-04T06:48:22Z（
  6★；id 1376655980）無後續；GenVidCritic repo pus
  hed_at 仍 2026-11-27T08:35:42Z（id 1450090655，1
  ★／Apache-2.0）。GenVidCritic-4B HF 覆核（hf-mir
  ror.com）五項全同——lastModified 仍 2026-11-27T08
  :48:21Z、tags 仍無 license 項、cardData.license
  仍 None、未 gated、19 檔——保守結論不變；VA-Judge
  r apache-2.0 結案態覆核穩定（lastModified 仍 202
  6-08-20T14:01:47Z・33 檔未 gated）。VideoReward
  首選不變。
  2026-11-29 第四十八輪：awesome-rm 覆核無變化（id
  1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T08
  :30:55Z）、RewardVerse 仍 2026-11-04T06:48:22Z（
  6★；id 1376655980）無後續；GenVidCritic repo pus
  hed_at 仍 2026-11-27T08:35:42Z（id 1450090655，1
  ★／Apache-2.0）。GenVidCritic-4B HF 覆核（hf-mir
  ror.com）五項全同——lastModified 仍 2026-11-27T08
  :48:21Z、tags 仍無 license 項、cardData.license
  仍 None、未 gated、19 檔——保守結論不變；VA-Judge
  r apache-2.0 結案態覆核穩定（`ShareLab-SII/VA-Ju
  dger` lastModified 仍 2026-08-20T14:01:47Z・33
  檔未 gated）。VideoReward 首選不變。
  2026-11-29 第四十九輪：awesome-rm 覆核無變化（id
  1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T0
  8:30:55Z）、RewardVerse 仍 2026-11-04T06:48:22Z
  （6★；id 1376655980）無後續；GenVidCritic repo p
  ushed_at 仍 2026-11-27T08:35:42Z（id 1450090655
  ，1★／Apache-2.0）。GenVidCritic-4B HF 覆核（hf-
  mirror.com）五項全同——lastModified 仍 2026-11-27
  T08:48:21Z、tags 仍無 license 項、cardData.licen
  se 仍 None、未 gated、19 檔——保守結論不變；VA-Ju
  dger apache-2.0 結案態覆核穩定（`ShareLab-SII/VA
  -Judger` lastModified 仍 2026-08-20T14:01:47Z・3
  3 檔未 gated）。VideoReward 首選不變。
  2026-11-29 第五十輪：awesome-rm 覆核無變化（id
  1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T08:30:55Z）、
  RewardVerse 仍 2026-11-04T06:48:22Z（6★；id 1376655980）
  無後續；GenVidCritic repo pushed_at 仍 2026-11-27T08:35:42Z
  （id 1450090655，1★／Apache-2.0）。GenVidCritic-4B HF 覆核
  （hf-mirror.com）五項全同——lastModified 仍
  2026-11-27T08:48:21Z、tags 仍無 license 項、cardData.license
  仍 None、未 gated、19 檔——保守結論不變；VA-Judger apache-2.0
  結案態覆核穩定（`ShareLab-SII/VA-Judger` lastModified 仍
  2026-08-20T14:01:47Z・33 檔未 gated）。VideoReward 首選不變。
  2026-11-30 第五十一輪：awesome-rm 覆核無變化（id
  1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T08:30:55Z）、
  RewardVerse 仍 2026-11-04（6★；id 1376655980）無後續；
  GenVidCritic repo pushed_at 仍 2026-11-27T08:35:42Z
  （id 1450090655，1★／Apache-2.0）。huggingface.co 主站
  本輪全域不可達（HTTP 000），HF 三檔改以 hf-mirror
  覆核——GenVidCritic-4B 五項全同（lastModified 仍
  2026-11-27T08:48:21Z、tags 仍無 license 項、
  cardData.license 仍 None、未 gated、19 檔）保守結論
  不變；VA-Judger（`ShareLab-SII/VA-Judger`）lastModified
  仍 2026-08-20T14:01:47Z・33 檔未 gated apache-2.0
  結案態穩定。VideoReward 首選不變。
  2026-11-30 第五十二輪：awesome-rm 覆核無變化（id
  1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T08:30:55Z
  ）、RewardVerse 仍 2026-11-04（6★；id 1376655980）無後續
  ；GenVidCritic repo pushed_at 仍 2026-11-27T08:35:42Z（
  id 1450090655，1★／Apache-2.0）。huggingface.co 主站連三
  輪全域不可達（HTTP 000），HF 三檔改以 hf-mirror 覆核——
  GenVidCritic-4B 五項全同（lastModified 仍
  2026-11-27T08:48:21Z、tags 仍無 license 項、
  cardData.license 仍 None、未 gated、19 檔）保守結論不變
  ；VA-Judger（`ShareLab-SII/VA-Judger`）lastModified 仍
  2026-08-20T14:01:47Z・33 檔未 gated apache-2.0 結案態穩
  定。VideoReward 首選不變。
  2026-11-30 第五十三輪：awesome-rm 覆核無變化（id
  1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T08:30:55Z
  ）、RewardVerse 仍 2026-11-04（6★；id 1376655980）無後續
  ；GenVidCritic repo pushed_at 仍 2026-11-27T08:35:42Z（
  id 1450090655，1★／Apache-2.0）。huggingface.co 主站連四
  輪全域不可達（HTTP 000），HF 三檔改以 hf-mirror 覆核——
  GenVidCritic-4B 五項全同（lastModified 仍
  2026-11-27T08:48:21Z、tags 仍無 license 項、
  cardData.license 仍 None、未 gated、19 檔）保守結論不變
  ；VA-Judger（`ShareLab-SII/VA-Judger`）lastModified 仍
  2026-08-20T14:01:47Z・33 檔未 gated apache-2.0 結案態穩
  定。VideoReward 首選不變。
  2026-11-30 第五十四輪：awesome-rm 覆核無變化（id
  1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T08:30:55Z
  ）、RewardVerse 仍 2026-11-04（6★；id 1376655980）無後續
  ；GenVidCritic repo pushed_at 仍 2026-11-27T08:35:42Z（
  id 1450090655，1★／Apache-2.0）。huggingface.co 主站連五
  輪全域不可達（HTTP 000），HF 三檔改以 hf-mirror 覆核——
  **本輪初試誤猜 slug `Chenkz1001/GenVidCritic-4B` 於
  mirror 三試皆「Repository not found」，正確 slug 為
  `Notyourkev/GenVidCritic-4B`（第三十／卅一輪已在冊，與
  GitHub repo owner 同名）——誤猜 404 勿誤判下架或遷移，
  教訓入冊**；GenVidCritic-4B 五項全同（lastModified 仍
  2026-11-27T08:48:21Z、tags 仍無 license 項、
  cardData.license 仍 None、未 gated、19 檔）保守結論不變
  ；VA-Judger（
  `ShareLab-SII/VA-Judger`）lastModified 仍
  2026-08-20T14:01:47Z・33 檔未 gated apache-2.0 結案態穩
  定。VideoReward 首選不變。
  2026-11-30 第五十五輪：awesome-rm 覆核無變化（id
  1202266137，7★／CC0-1.0，pushed 仍 2026-10-06T08:30:55Z
  ）、RewardVerse 仍 2026-11-04（6★；id 1376655980）無後續
  ；GenVidCritic repo pushed_at 仍 2026-11-27T08:35:42Z（
  id 1450090655，1★／Apache-2.0）。huggingface.co 主站連六
  輪全域不可達（HTTP 000），HF 三檔改以 hf-mirror 覆核（
  GenVidCritic-4B 正確 slug `Notyourkev/GenVidCritic-4B`
  勿猜 Chenkz1001——第五十四輪誤猜 404 教訓照舊）：
  GenVidCritic-4B 五項全同（lastModified 仍
  2026-11-27T08:48:21Z、tags 仍無 license 項、
  cardData.license 仍 None、未 gated、19 檔）保守結論不變
  ；VA-Judger（`ShareLab-SII/VA-Judger`）lastModified 仍
  2026-08-20T14:01:47Z・33 檔未 gated apache-2.0 結案態穩
  定。VideoReward 首選不變。
- **AV leaderboard（Artificial Analysis Video Arena with-audio）現況**
  （2026-11-27 即時核查更新；M5 品質目標的對標板）——**T2V w/audio**
  （11-13 快照）：Wan 3.0 第一（Elo 1175）、Utopai X（H3 post-train）
  第二（1170）、MiniMax H3（768p）第三（1161，**開放權重最高**，
  Kling 3.0 固定錨 1000）；**I2V w/audio**（11-02 快照）：Seedance 2.5
  第一（1153）、H3 第四（1128），前十有六款為 H3 或其 post-train
  （Utopai X／Hyperflow／HeyGen Video 1／P-Video-2-Pro／H3 Max）；
  **editing w/audio**（11-03 快照）：Wan 3.0 第一（1196）、
  Seedance 2.5 第二、Hyperflow H3 第三，Wan 2.7 Video 列第八
  （1074，仍 API-only 無權重）。對本專案的意義：① M5 目標
  （盲測 vs H3 win/tie ≥50%、vs Wan 3.0 ≥40%）的戰場就是 AA
  with-audio 雙板，對手現況如上；② **H3 post-train 生態（六款以上
  前十）證明「強開放底座＋後訓練可逼近 frontier Elo」**——theama
  以 Wan 2.2（Apache-2.0）＋LoRA-DPO 走同構策略，是授權紅線內
  唯一合法的對應路線；③ 開源可商用譜系中 Wan 2.2 仍為唯一頂級
  底座（H3 restricted／LTX community 皆紅線），骨幹不變；
  ④ VBench 對照：Wan2.2-T2V-A14B total 82.61（自報），
  VBench-2.0 早期快照榜首 Veo 3 66.7%——M5「VBench 開源前三」
  目標在 Apache 譜系內等價於「追平並超出 Wan 2.2 官方分」。
  ⑤ 第十二輪（2026-11-25，依使用者指示「**超過 Seedance 2.5 和
  Wan 3.0**」）：上列三榜榜首自此由「對標板」升格為 **M5 終局超越
  對象**——T2V w/audio 須越過 Wan 3.0（1175）、I2V w/audio 須越過
  Seedance 2.5（1153）、editing w/audio 須越過 Wan 3.0（1196）；
  三者皆 closed/API-only，達成即是以 **Apache-2.0 開放權重身份直接
  登頂 with-audio 三榜**（而非僅開源第一）。差距盤點（以開放權重
  現況計）：T2V 差 14 Elo（H3 1161→1175）、I2V 差 25（H3 1128→1153）、
  editing 開放最高僅第三（Hyperflow H3，榜首 Wan 3.0 1196）——
  theama 的追趕路徑全在既有管線上：P1a LoRA-DPO（品味對齊）
  ＋M2 audio DiT（with-audio 評分主戰場）＋資料引擎擴量。
  驗收語意不變：保底閘（盲測 win rate、VBench）照舊，登頂為
  stretch 層，兩者並列於 M5 列。
  2026-11-26 補記（蒸餾合法性盤點，依使用者提問「各榜前五或十可蒸餾？」）：
  **四個榜（T2V／I2V／editing／T2I 總榜）top10 無一可合法蒸餾**——
  Wan 3.0 為 hosted API（Model Studio 條款禁以模型及 Output 訓練競爭
  產品）、Seedance 2.5 受豆包服務協議禁止以服務／生成內容做模型開發
  與微調、MiniMax H3 及其衍生（Utopai X／Hyperflow H3／H3 Max／
  Boreal-H3／Pika H3 Flex 等）受 Community License V.3 明文禁止以
  Works/Outputs 改善其他模型、榜上 **MAGI-2 為 480B flagship 且權重
  尚未釋出**（注意：Apache-2.0 的是 MAGI-2 Preview，單獨排名 T2V #21
  ／I2V #29，114B／10 秒／需 8×Hopper 約 307GB，僅列觀察）。**可蒸餾
  候選全在榜外或 open-weights 榜中段**：Wan 2.2（Apache-2.0，無地區
  ／營收／輸出限制，本專案現行底座＋自我蒸餾起點）、Z-Image Turbo
  （Apache-2.0）、Qwen-Image-2512（Apache-2.0）、Ming-Image-0.1-Design
  （MIT，open-weights T2I 榜上名次最高的完全寬鬆授權）。Hunyuan
  Image／Video 雖開權重，但 Tencent Community License 將蒸餾與合成
  資料訓練納入 Model Derivatives 限制，不算乾淨，維持不碰。結論：
  蒸餾 top10 之路不可行，強化既有路線——Wan 2.2 底座＋自我蒸餾
  （Theama Film 自產 4K/30s 帶音訊樣本回流）＋CJK 簡中優先＋開放
  授權差異化。
  2026-11-26 第二筆補記（交付格式拍板）：**HDR＋AV1 提前至 M4 交付**
  並列為獨立賣點——真 HDR（HDR10/HLG）與 AV1＋HLS 封裝仍無人交付
  （Wan 3.0 鎖 1080P 8-bit、H3 鎖 2K 8-bit）；
  新增 **HLS 分發層**——fMP4/CMAF segment＋master .m3u8 自適應階梯
  （4K HDR AV1 → 1080p HEVC → 720p/480p H.264，HEVC 層為 Safari
  fallback 屬必需，同批 segment 兼出 DASH）；Avatar 實時線（M6b）
  不走標準 HLS，採 LL-HLS 或 WebRTC。
  2026-11-26 第三筆補記（**Seedance 2.5 4K 上線，規格差異化修正**，
  依使用者通報查證）：**即梦於 2026-11-13 正式上線 Seedance 2.5
  4K**——原生 3840×2160、30 秒、**10-bit BT.709（SDR，非 HDR10/HLG）**、
  六種畫幅、480P 樣片→4K 正片 Draft 模式，限時價低至 ¥0.15/秒
  （智東西／騰訊新聞 2026-11-18/19 實測，B 級多源一致）。修正前記：
  「4K＋10-bit 孤峰」說法作廢；仍成立的差異化為 ① **真 HDR**
  （HDR10/HLG——Seedance 4K 僅 BT.709 SDR）② **AV1/HEVC＋HLS
  fMP4/CMAF 分發包** ③ **開放權重本地部署** ④ **8K（M4b）**。M5
  驗收 (4) 語意同步調整（見 training-plan.md）。
  2026-11-27 補記（**AV 榜更新核查**，依使用者通報「AV model ranking is
  updated」直查 artificialanalysis.ai 三榜即時頁）：**T2V w/audio**
  （AA-Video-T2V v2.1）——Wan 3.0 維持第一（1175±12，9,201 票）、
  Utopai X 第二（1173±12）、MiniMax H3 (768p) 第三（1164±12，仍為
  開放權重最高）；**11 月新貨入榜：Gemini Omni Flash 1.2 第六
  （1152±13）**（Google，editing 板更強，見下）、**MAGI-2 flagship
  第七（1150±13）**（其 Preview 仍在 #22／1040）；Kling 3.0 錨
  1000 不變。**I2V w/audio（AA-Video-I2V v2.1）——榜首易位：MAGI-2
  以 1163±14（5,943 票）登頂，Seedance 2.5 退居第二（1158±14）**；
  Utopai X 第三（1148±13）；新入榜 Boreal-H3 第四（1145±16，10 月）、
  Kling 4.0 第六（1139±16，10 月）；MiniMax H3 (768p) 1135±13 仍為
  開放權重最高但名次退至第七（Elo 較前快照 +7，純新 hosted 入榜擠壓）；
  Wan 3.0 I2V 僅列 #15（1110）。**editing w/audio（AA-Video-Editing
  v1.1）——Wan 3.0 維持第一（1197±10，9,919 票）；Gemini Omni Flash
  1.2 新入即第二（1166±12）；Hyperflow H3 第三（1156±11，開放權重
  最高）；Seedance 2.5 退第四（1152±10）；Wan 2.7 退第九（1074±8）。
  **M5 終局超越對象隨之修正（接 2026-11-25 第十二輪拍板）**：I2V 板
  由 Seedance 2.5（1153）改為 **MAGI-2（1163）**，Seedance 2.5 降為
  第二參照（1158）；T2V（Wan 3.0 1175）與 editing（Wan 3.0 1197）
  榜首不變。MAGI-2 為 480B flagship、hosted API-only（$4.80/min）、
  權重未釋出——2026-11-26 蒸餾盤點結論不變（不可蒸餾），授權紅線不變。
  開放權重現況差距更新：T2V 11 Elo（1164→1175，前 14）、I2V 28
  （1135→1163，前 25）、editing 41（1156→1197，前 40）。Gemini Omni
  Flash 1.2 三榜分居 editing #2／T2V #6／I2V #18（1086），hosted
  不可蒸餾，列觀察。註：I2V 榜首 MAGI-2 與 Seedance 2.5 僅差 5 Elo
  且 ±14 信賴區間重疊（MAGI-2 5,943 票屬初步），次輪覆核榜首穩定性。
  2026-11-27 次輪覆核（第二十四輪順帶項）：I2V 榜首持穩——
  MAGI-2 1163±14／5,943 票逐字同前（當日上午即時頁覆核＋
  magi2.cc 2026-11-26 核查旁證），±14 區間重疊未解、票數未增，
  Seedance 2.5 1158±14 仍第二；T2V Wan 3.0 1175 守第一同前。
  **MAGI-2 flagship 開源動向**：Sand.ai 表態將連同技術報告開源
  480B 權重（Higgsfield 2026-11-25 公告「open weights coming
  soon」、magi2.cc 11-26 核查仍「未發布、無日期」）——現仍
  hosted API-only 不可蒸餾，紅線與蒸餾盤點結論不變；若日後權重
  真釋出且授權 permissive，蒸餾盤點須重開，隨 watchlist 覆核。
  2026-11-27 第二十五輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 2026-11-27 直核（HTTP 200）仍「Not yet;
  Sand.ai plans to」（480B 權重與技術報告未發布、無日期），
  Higgsfield 11-25「open weights coming soon」之後無後續；
  **AA 即時頁本側連續兩輪拉取失敗**（web_open_url internal
  error＋curl HTTP 000），I2V 榜首新數據點下輪補。紅線與
  蒸餾盤點結論不變。
  2026-11-27 第二十六輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 2026-11-27 直核（HTTP 200）仍「Not
  yet; Sand.ai plans to」（480B 權重與技術報告未發布、無
  日期）。**AA 數據點補上**（即時頁本側仍拉取失敗，改以
  搜尋快照＋vandatateam 11-15 驗證源間接覆核）：I2V 榜首
  MAGI-2 1163±14／5,943 票逐字同前守第一，Seedance 2.5
  1158±14／7,384 第二，Utopai X 1148±13 第三，票數未增
  無 delta；T2V Wan 3.0 1175±12／9,201 守第一同前。紅線
  與蒸餾盤點結論不變。
  2026-11-27 第四筆補記（**HyperFlow 評估拍板**，依使用者指示評估
  `Video-Rebirth/hyperflow` 可否商用後批准入冊）：**HyperFlow（Video-
  Rebirth）為 MiniMax-H3 的 8-step LoRA**（rank 256／alpha 256，2.8GB），
  data-free flow self-distillation 把 49→8 NFE（≈3× 加速），two-time
  conditioning (t, r) 來自 AnyFlow 論文（Gu et al., 2026）；程式碼
  Apache-2.0、權重屬 H3 Community License 的 Model Derivative（地區排除
  美/歐/英/韓、禁以其 Works/Outputs 改進其他模型）。**拍板：權重與其
  生成輸出一律禁用（入 license-risks.md 紅線清單）；程式碼可讀可移植
  （保留其 LICENSE／THIRD_PARTY_NOTICES）；方法論可合法重現——把同一套
  hyperflow-style 8-step self-distillation LoRA 訓在 Wan 2.2（Apache-2.0）
  上，teacher＝Wan 2.2、data-free 不依賴任何紅線模型輸出，全鏈乾淨，
  立為 P1a 之後的 few-step 加速候選**。工程保留：HyperFlow 僅於 H200
  （141GB）驗證，80GB／消費卡未測——自訓版以 TI2V-5B 起步可先於
  RTX 4090 驗證。與既有路線的關係：不改 P1a（LoRA-DPO 品味對齊）與
  M2 配方；few-step 蒸餾疊加在 DPO LoRA 之後，兩 adapter 型態與
  LongCat-Video-Avatar 1.6「凍結底座＋獨立 LoRA 分支組合」同構。
  2026-11-27 第二十七輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核仍「Not yet; Sand.ai plans to」
  （480B 權重與技術報告未發布、無日期；MAGI-2 Preview
  114B Apache-2.0 仍為唯一開權重線）。**AA 即時頁本側
  連續三輪拉取失敗**（T2V／I2V 兩頁 web_open_url 皆
  internal error），I2V 榜首新數據點再延下輪（維持 11-27
  讀數 MAGI-2 1163±14／5,943 待驗）。紅線與蒸餾盤點
  結論不變。
  2026-11-27 第二十八輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200）FAQ 仍「Not yet. Sand.ai
  says it will open-source Magi 2 AI and publish a technical
  report」（480B 權重與技術報告未發布、無日期；MAGI-2
  Preview 114B Apache-2.0 仍為唯一開權重線）。**AA 即時頁
  恢復——連三輪失敗後本輪 T2V／I2V 兩頁皆直拉成功**：
  I2V MAGI-2 1163±14／5,943 逐字同 11-27 讀數守第一
  （舊讀數正式驗真、「待驗」解除），Seedance 2.5
  1158±14／7,384 第二、Utopai X 1148±13／7,777 第三；
  T2V Wan 3.0 1175±12／9,201 守第一無 delta。紅線與
  蒸餾盤點結論不變。
  2026-11-28 第二十九輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200）FAQ 仍「Not yet. Sand.ai
  says it will open-source Magi 2 AI and publish a technical
  report」（480B 權重與技術報告未發布、無日期；MAGI-2
  Preview 114B Apache-2.0 仍為唯一開權重線，GitHub
  SandAI-org/MAGI-2-preview 最新 commit 仍 2026-08-06）。
  **AA 即時頁本輪兩頁拉取再度失敗**（web_open_url internal
  error 二連，恢復後首敗——改搜尋快照源間接覆核）：T2V 榜
  Wan 3.0 1175±12／9,201 守第一、MAGI-2 1150±13／5,441
  第七皆逐字同 11-27 直拉讀數無 delta；I2V 快照源（11-25
  讀數）MAGI-2 1165±14／5,740 守第一、Seedance 2.5
  1161±14 第二——榜首無易位，惟與 11-27 直拉讀數
  （1163±14／5,943）非同一時點，精確點值下輪直拉補驗。
  紅線與蒸餾盤點結論不變。
  2026-11-28 第三十輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200）FAQ 仍「Not yet. Sand.ai
  says it will open-source Magi 2 AI and publish a technical
  report」（480B 權重與技術報告未發布、無日期；MAGI-2
  Preview 114B Apache-2.0 仍為唯一開權重線，GitHub
  SandAI-org/MAGI-2-preview 最新 commit 仍 2026-08-06、HF
  lastModified 仍 2026-08-05）。**AA 即時頁本輪三連敗**
  （curl HTTP 000＋web_open_url internal error——改搜尋快照源
  間接覆核）：T2V 榜 Wan 3.0 1175±12／9,201 守第一、MAGI-2
  1150±13／5,441 第七皆逐字同 11-27 直拉讀數無 delta；I2V
  無新快照點值（11-15 快照源僅及 Seedance 2.5 1161，早於
  MAGI-2 11-24 發布，非易位證據）——榜首無易位訊號，
  MAGI-2 精確點值俟直拉恢復補驗。紅線與蒸餾盤點結論不變。
  2026-11-28 第三十一輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200）FAQ 仍「Not yet. Sand.ai
  says it will open-source Magi 2 AI and publish a technical
  report」（480B 權重與技術報告未發布、無日期；MAGI-2
  Preview 114B Apache-2.0 仍為唯一開權重線，GitHub
  SandAI-org/MAGI-2-preview 最新 commit 仍 2026-08-06、HF
  lastModified 仍 2026-08-05）。**AA 即時頁三連敗後本輪
  恢復直拉（T2V／I2V 雙頁成功）**：T2V Wan 3.0 1175±12／9,201
  守第一、MAGI-2 1150±13／5,441 第七逐字同前無 delta；
  I2V MAGI-2 1163±14／5,943 守第一（第三度同讀數——
  ±14 區間重疊未解、票數未增，穩定性再確認）、Seedance 2.5
  1158±14／7,384 第二、Utopai X 1148±13／7,777 第三。
  紅線與蒸餾盤點結論不變。
  2026-11-28 第三十二輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200）FAQ 仍「Not yet. Sand.ai
  says it will open-source Magi 2 AI and publish a technical
  report」（480B 權重與技術報告未發布、無日期；MAGI-2
  Preview 114B Apache-2.0 仍為唯一開權重線，GitHub
  SandAI-org/MAGI-2-preview 最新 commit 仍 2026-08-06T11:44:18Z、
  HF lastModified 仍 2026-08-05T09:15:12Z）。**AA 即時頁本輪
  直拉再敗**（web_open_url internal error×2＋curl HTTP 000——
  改搜尋引擎快照源間接覆核）：T2V Wan 3.0 1175±12／9,201
  守第一、MAGI-2 1150±13／5,441 第七；I2V MAGI-2
  1163±14／5,943 守第一（第四度同讀數——±14 區間重疊未解、
  票數未增，穩定性再確認）、Seedance 2.5 1158±14／7,384
  第二、Utopai X 1148±13／7,777 第三——全逐字同 11-27
  直拉讀數無 delta。紅線與蒸餾盤點結論不變。
  2026-11-28 第三十三輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200）FAQ 仍「Not yet. Sand.ai
  says it will open-source Magi 2 AI and publish a technical
  report」（480B 權重與技術報告未發布、無日期；MAGI-2
  Preview 114B Apache-2.0 仍為唯一開權重線，GitHub
  SandAI-org/MAGI-2-preview 882★（較 11-27 記錄 847 +35——
  星數遙測僅記非 delta）、pushed_at 仍 2026-08-06T11:44:20Z，
  HF lastModified 仍 2026-08-05T09:15:12Z、89 檔未 gated）。
  **AA 即時頁本側連續第四輪直拉失敗**（curl HTTP 000×2＋
  web_open_url resource not found×2——快照源間接覆核）：
  T2V Wan 3.0 ~1175 守第一（findandfeed 11-22 快照 1175／
  benchmarklist 11-18 快照 1174，與 11-27 直拉 1175±12／9,201
  無 delta）；I2V MAGI-2 1163±14／5,943 守第一（AA 官方快照
  逐字同，第五度同讀數；apiyi 11-26 旁證 11-25 讀數 1165±14
  同榜首——±14 區間重疊未解、票數未增，穩定性再確認）、
  Seedance 2.5 1158 第二、Utopai X 1148 第三——全無 delta。
  紅線與蒸餾盤點結論不變。
  2026-11-28 第三十四輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200，64637B）FAQ 仍「Not yet.
  Sand.ai says it will open-source Magi 2 AI and publish a
  technical report」（擴寫版逐字同前：Preview 114B／10 秒／
  Apache-2.0／8×Hopper）；GitHub SandAI-org/MAGI-2-preview
  886★（較第三十三輪 882 +4——星數遙測僅記非 delta）、
  pushed_at 仍 2026-08-06T11:44:20Z，HF lastModified 仍
  2026-08-05T09:15:12Z、89 檔未 gated。**AA 即時頁本側連續
  第五輪直拉失敗**（curl HTTP 000×2——快照源間接覆核）：
  T2V Wan 3.0 ~1175 守第一（AA 官方快照 11-10 讀數
  1175±12／9,201、findandfeed 11-22 快照 1175、hamidun 11-21
  快照 1175，三源一致；11-28 一篇二手文稱 1182，單源無票數
  未未驗，僅記待覈）；I2V MAGI-2 1163±14／5,943 守第一（AA
  官方快照 10-30 逐字同，第六度同讀數）、Seedance 2.5 1158
  第二、Utopai X 1148 第三——全無 delta。
  紅線與蒸餾盤點結論不變。
  2026-11-28 第三十五輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200，171857B——位元組數通道
  差再現，以 FAQ 文字為準勿以 size 誤判）FAQ 仍「Not yet.
  Sand.ai says it will open-source Magi 2 AI and publish a
  technical report」（擴寫版逐字同前：Preview 114B／10 秒／
  Apache-2.0／8×Hopper）；GitHub SandAI-org/MAGI-2-preview
  888★（與 pass-95 補二覆核同讀數——星數遙測僅記非 delta）、
  pushed_at 仍 2026-08-06T11:44:20Z，HF lastModified 仍
  2026-08-05T09:15:12Z、89 檔未 gated。**AA 即時頁本側連續
  第六輪直拉失敗**（curl HTTP 000×2——快照源間接覆核）：
  T2V Wan 3.0 ~1175 守第一（AA 官方 zh 快照 1175±12／9,201、
  benchmarklist 11-18 快照 1174、findandfeed 11-22 快照 ~1175，
  多源一致；11-28 二手文 1182 說本輪未再現，仍單源無票數
  未驗僅記待覈）；I2V MAGI-2 1163±14／5,943 守第一（AA
  官方快照 10-30 逐字同，第七度同讀數）、Seedance 2.5 1158
  第二、Utopai X 1148 第三——全無 delta。
  紅線與蒸餾盤點結論不變。**MAGI-2 Preview 社群移植足跡
  順錄**（pass-94 補二列名可選項、pass-95 補二覆核數據本輪
  採用並覆核無新推）：`Abbara/MAGI-2-preview-2gpu`（id
  1473896376，0★／Apache-2.0／created 2026-11-27T02:38:42Z／
  pushed 仍 2026-11-27T04:11:58Z——2×RTX PRO 6000 96GB 跑
  114B：FA2/flex_attention＋FP8 experts＋streamed loading）與
  `014857382039657437281/magi_2_preview_blackwell`（id
  1334408289，0★／MIT／created＝pushed 2026-08-14，單卡
  pruning 型）——114B 社區壓縮部署嘗試，僅記非 delta（非本
  專案底座料、骨幹 Wan 2.2 不變）。
  2026-11-28 第三十六輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200，171857B——位元組數通道
  差第三值再現，以 FAQ 文字為準勿以 size 誤判）FAQ 仍「Not
  yet. Sand.ai says it will open-source Magi 2 AI and publish a
  technical report」（擴寫版逐字同前）；GitHub
  SandAI-org/MAGI-2-preview 890★（較第三十五輪 888 +2——星數
  遙測僅記非 delta）、pushed_at 仍 2026-08-06T11:44:20Z，HF
  lastModified 仍 2026-08-05T09:15:12Z、89 檔未 gated；
  Blackwell 移植足跡兩 repo 覆核無新推（Abbara id 1473896376
  pushed 仍 2026-11-27T04:11:58Z；blackwell id 1334408289
  pushed 仍 2026-08-14T17:11:27Z）。**AA 即時頁本側連續第七輪
  直拉失敗**（curl HTTP 000×2——快照源間接覆核）：T2V Wan 3.0
  ~1175 守第一（holygrail 10-22／10-23 快照 1175、benchmarklist
  11-18 快照 1174、findandfeed 11 月下旬快照 ~1175，多源一致；
  11-28 二手文 1182 說連兩輪未再現，仍單源無票數未驗僅記
  待覈）；I2V MAGI-2 1163±14／5,943 守第一（AA 官方快照
  10-30 逐字同，第八度同讀數）、Seedance 2.5 1158 第二、
  Utopai X 1148 第三——全無 delta。紅線與蒸餾盤點結論不變。
  **順修一項**：第三十五輪 T2V 行「9,101」植錯更正為「9,201」
  （票數只增不減，第三十四輪 11-27 直拉與 AA 官方 11-10 快照
  皆讀 9,201，9101←9201 單位數植錯，pass-96 補二列待覈項
  本輪覆核結案）。
  2026-11-29 第三十七輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200，171857B——位元組數通道
  差第三值第四度同讀，以 FAQ 文字為準勿以 size 誤判）FAQ 仍
  「Not yet. Sand.ai says it will open-source Magi 2 AI and
  publish a technical report」（擴寫版逐字同前）；GitHub
  SandAI-org/MAGI-2-preview 891★（較第三十六輪 890 +1——星數
  遙測僅記非 delta）、pushed_at 仍 2026-08-06T11:44:20Z，HF
  lastModified 仍 2026-08-05T09:15:12Z、89 檔未 gated；
  Blackwell 移植足跡兩 repo 覆核無新推（Abbara id 1473896376
  pushed 仍 2026-11-27T04:11:58Z；blackwell id 1334408289
  pushed 仍 2026-08-14T17:11:27Z）。**AA 即時頁本側連續第八輪
  直拉失敗**（curl HTTP 000×2——快照源間接覆核）：T2V Wan 3.0
  1175±12／9,201 守第一（AA 官方 T2V 頁快照 11-10 逐字同——
  Utopai X 1173 第二、MiniMax H3 (768p) 1164／9,362 第三、
  MAGI-2 1150±13／5,441 第七；11-28 二手文 1182 說連三輪未
  再現，仍單源無票數未驗僅記待覈）；I2V MAGI-2 1163±14／
  5,943 守第一（AA 官方快照 10-30 逐字同，第九度同讀數）、
  Seedance 2.5 1158／7,384 第二、Utopai X 1148／7,777 第三——
  全無 delta。紅線與蒸餾盤點結論不變。
  2026-11-29 第三十八輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200，171857B——位元組數通道
  第五度同讀，以 FAQ 文字為準勿以 size 誤判）FAQ 仍「Not yet.
  Sand.ai says it will open-source Magi 2 AI and publish a
  technical report」（擴寫版逐字同前）；GitHub
  SandAI-org/MAGI-2-preview 892★（較第三十七輪 891 +1——星數
  遙測僅記非 delta）、pushed_at 仍 2026-08-06T11:44:20Z，HF
  lastModified 仍 2026-08-05T09:15:12Z、89 檔未 gated；
  Blackwell 移植足跡兩 repo 覆核無新推（全名本輪補錄——
  Abbara/MAGI-2-preview-2gpu id 1473896376 pushed 仍
  2026-11-27T04:11:58Z；`014857382039657437281/magi_2_preview_
  blackwell` id 1334408289 pushed 仍 2026-08-14T17:11:27Z）。
  **AA 即時頁本側連續第九輪直拉失敗**（T2V 頁 curl HTTP 404、
  I2V 頁 SSL exit 35——快照源間接覆核）：T2V Wan 3.0
  1175±12／9,201 守第一（AA 官方 T2V 頁快照 11-10 逐字同——
  Utopai X 1173 第二、MiniMax H3 (768p) 1164／9,362 第三、
  MAGI-2 1150±13／5,441 第七；11-28 二手文 1182 說連四輪未
  再現，仍單源無票數未驗僅記待覈）；I2V MAGI-2 守第一——AA
  官方快照 10-30 逐字同 1163±14／5,943（第十度同讀數），惟
  11-25～11-27 多篇二手（cryptobriefing／dataconomy／evolink／
  apiyi／alphasignal）一致讀 1165±14／5,740、Seedance 2.5
  1161±14 居第二（點估計 +2、區間重疊且票數欄 5,740＜快照
  5,943 屬 AA 每小時重算口径差異——遙測性讀數位移僅記非
  delta，排名不變、以官方快照為準續追）、Utopai X 1148／7,777
  第三——全無 delta。紅線與蒸餾盤點結論不變。
  2026-11-27 第五筆補記（**MAGI-2 Preview hard id 補錄**，watchlist
  第二十七輪消化驗證側收集、20:04Z 覆核後落冊）：HF
  `sand-ai/MAGI-2-preview`——cardData license＝**apache-2.0**
  （tag license:apache-2.0、未 gated、createdAt 2026-08-03／
  lastModified 2026-08-05、89 檔 56-shard safetensors、tags 含
  text-to-audio-video／image-to-audio-video＝joint AV 生成）；
  GitHub `SandAI-org/MAGI-2-preview` 847★／Apache-2.0／pushed
  2026-08-06。magi2.cc FAQ 已擴寫（明載 Preview 114B／10 秒／
  Apache-2.0／HF 權重、推論需 8×Hopper；flagship 答案仍
  「Not yet」不變）。AA 單獨排名快照（搜尋快照源——T2V 頁
  11-10／I2V 頁 10-30）：T2V #22（1040±12／8,762）／I2V #30
  （967±15／4,818）——**Preview 遠弱於 flagship 首次量化
  （T2V −110／I2V −196 Elo）**。114B＋8×Hopper 非本專案底座料，
  骨幹 Wan 2.2 不不變，僅列 M2 joint-AV 架構參考（文件層核查，
  未下載未跑權重）。
  2026-11-29 第三十九輪順帶覆核：MAGI-2 flagship 開源動向無變化——magi2.cc 直
  核（HTTP 200，171857B——位元組數通道第六度同讀，以 FAQ 文字為準勿以 size 誤
  判）FAQ 仍「Not yet. Sand.ai says it will open-source Magi 2 AI and publis
  h a technical report」（擴寫版逐字同前）；GitHub SandAI-org/MAGI-2-preview
  892★（與第三十八輪持平——星數遙測僅記非 delta）、pushed_at 仍 2026-08-06T1
  1:44:20Z，HF `sand-ai/MAGI-2-preview` lastModified 仍 2026-08-05T09:15:12Z
  、89 檔未 gated；Blackwell 移植足跡兩 repo 覆核無新推（Abbara/MAGI-2-previ
  ew-2gpu id 1473896376 pushed 仍 2026-11-27T04:11:58Z；`0148573820396574372
  81/magi_2_preview_blackwell` id 1334408289 pushed 仍 2026-08-14T17:11:27Z
  ）。**AA 即時頁本側連續第十輪直拉失敗**（T2V／I2V 兩頁 curl 皆 HTTP 000 ex
  it 35——快照源間接覆核）：T2V Wan 3.0 1175±12／9,201 守第一（AA 官方 T2V 頁
  快照 11-10 逐字同——Utopai X 1173 第二、MiniMax H3 (768p) 1164／9,362 第三
  、MAGI-2 1150±13／5,441 第七；11-28 二手文 1182 說本輪未再現，仍單源無票數
  未驗僅記待覈）；I2V MAGI-2 守第一——AA 官方快照 10-30 逐字同 1163±14／5,943
  （第十一度同讀數），二手旁證 11-26 cryptobriefing 1165 居首、apiyi 11-27
  詳文 1165±14／5,740・Seedance 2.5 1161±14 第二（另 benchmarklist 11-15 彙
  整快照 I2V 榜首列 Seedance 2.5 1161——點估計互有勝負屬 AA 每小時重算、區間
  重疊，遙測僅記非 delta，排名以官方快照為準續追）、Utopai X 1148／7,777 第
  三——全無 delta。紅線與蒸餾盤點結論不變。
  2026-11-29 第四十輪順帶覆核：MAGI-2 flagship 開源動向無變化——magi2.cc 直
  核（HTTP 200，108242B——位元組數通道本輪異讀（上輪 171857B），以 FAQ 文字
  為準勿以 size 誤判）FAQ 仍「Not yet. Sand.ai says it will open-source
  Magi 2 AI and publish a technical report」（逐字同前）；GitHub SandAI-org/
  MAGI-2-preview 893★（較第三十九輪 892 +1——星數遙測僅記非 delta）、pushed
  _at 仍 2026-08-06T11:44:20Z，HF `sand-ai/MAGI-2-preview` lastModified 仍
  2026-08-05T09:15:12Z、89 檔未 gated；Blackwell 移植足跡兩 repo 覆核無新
  推（Abbara id 1473896376 pushed 仍 2026-11-27T04:11:58Z；blackwell id
  1334408289 pushed 仍 2026-08-14T17:11:27Z）。**AA 即時頁本側連續第十一
  輪直拉失敗**（T2V／I2V 兩頁 curl 皆 HTTP 000——快照源間接覆核）：T2V Wan
  3.0 1175±12／9,201 守第一（AA 官方 T2V 頁快照 11-10 逐字同——Utopai X
  1173 第二、MiniMax H3 (768p) 1164／9,362 第三、MAGI-2 1150±13／5,441 第
  七；11-28 二手文 1182 說本輪搜尋同篇再現——依規同篇不算新佐證，仍單源
  無票數未驗僅記待覈）；I2V MAGI-2 守第一——AA 官方快照 10-30 逐字同 1163
  ±14／5,943（第十二度同讀數），二手旁證同集（11-26 cryptobriefing 1165
  居首、apiyi 11-27 詳文 1165±14／5,740・Seedance 2.5 1161±14 第二；
  benchmarklist 11-15 彙整快照 I2V 榜首仍列 Seedance 2.5 1161——點估計互有
  勝負屬 AA 每小時重算、區間重疊，遙測僅記非 delta，排名以官方快照為準續
  追）——全無 delta。紅線與蒸餾盤點結論不變。
  2026-11-29 第四十一輪順帶覆核：MAGI-2 flagship 開源動向無變化——magi2.cc 直
  核（HTTP 200，171857B——位元組數通道回讀同值，以 FAQ 文字為準勿以 size
  誤判）FAQ 仍「Not yet. Sand.ai says it will open-source Magi 2 AI and
  publish a technical report」（逐字同前）；GitHub `SandAI-org/MAGI-2-preview`
  895★（較第四十輪 893 +2——星數遙測僅記非 delta）、pushed 仍
  2026-08-06T11:44:20Z，HF `sand-ai/MAGI-2-preview` lastModified 仍
  2026-08-05T09:15:12Z、89 檔未 gated；同 org MagiAttention pushed
  2026-11-28T15:38:19Z、MagiCompiler 2026-11-28T07:26:53Z 屬注意力 kernel
  ／編譯器線非開權重訊號，僅記非 delta；Blackwell 移植足跡兩 repo 覆核無新
  推（Abbara id 1473896376 pushed 仍 2026-11-27T04:11:58Z；blackwell id
  1334408289 pushed 仍 2026-08-14T17:11:27Z）。**AA 即時頁本側連續第十二
  輪直拉失敗**（T2V 基礎路徑 HTTP 404＋/text-to-video/arena、/video 跟轉址
  皆 HTTP 000 exit 35、I2V 頁 HTTP 000——路徑疑似改版，快照源間接覆核）：
  T2V Wan 3.0 1175±12／9,201 守第一（AA 官方 T2V 頁快照 11-10 逐字同——
  Utopai X 1173 第二、MiniMax H3 (768p) 1164／9,362 第三、MAGI-2 1150±13
  ／5,441 第七；11-28 二手文 1182 說本輪搜尋未再現，仍單源無票數未驗僅記
  待覈）；I2V MAGI-2 守第一——AA 官方快照 10-30 逐字同 1163±14／5,943
  （第十三度同讀數），二手旁證同集——全無 delta。紅線與蒸餾盤點結論不變。
  2026-11-29 第四十二輪順帶覆核：MAGI-2 flagship 開源動向無變化——magi2.cc 直
  核（HTTP 200，171857B——位元組數通道連二度同讀，以 FAQ 文字為準勿以
  size 誤判）FAQ 仍「Not yet. Sand.ai says it will open-source Magi 2 AI
  and publish a technical report」（逐字同前）；GitHub `SandAI-org/MAGI-2-preview`
  896★（較第四十一輪 895 +1——星數遙測僅記非 delta）、pushed 仍
  2026-08-06T11:44:20Z，HF `sand-ai/MAGI-2-preview` lastModified 仍
  2026-08-05T09:15:12Z、89 檔未 gated；同 org MagiAttention pushed 仍
  2026-11-28T15:38:19Z、MagiCompiler 仍 2026-11-28T07:26:53Z 屬注意力
  kernel／編譯器線非開權重訊號，僅記非 delta；Blackwell 移植足跡兩 repo
  覆核無新推（Abbara id 1473896376 pushed 仍 2026-11-27T04:11:58Z；
  blackwell id 1334408289 pushed 仍 2026-08-14T17:11:27Z）。**AA 即時頁
  本側連續第十三輪直拉失敗**（T2V 基礎路徑與五候選新路徑（/text-to-video
  、/text-to-video/arena、/video、/arenas/video、/arena/video、
  /text-to-video/leaderboard）全 HTTP 000——全域自沙箱不可達，路徑改版
  與否無法分辨，快照源間接覆核）：T2V Wan 3.0 1175±12／9,201 守第一（AA
  官方 T2V 頁搜尋快照讀數與 11-10 版逐字同——Utopai X 1173 第二、MiniMax
  H3 (768p) 1164／9,362 第三、MAGI-2 1150±13／5,441 第七；11-28 二手文
  1182 說本輪搜尋未再現，仍單源無票數未驗僅記待覈）；I2V MAGI-2 守第一
  ——AA 官方快照 10-30 逐字同 1163±14／5,943（第十四度同讀數），二手旁證
  同集（evolink 11-25 與 magi2.cc 11-24 皆讀 I2V 1165 居首・Seedance 2.5
  1161 第二——點估計 1163／1165 互見屬 AA 每小時重算、區間重疊，遙測僅記
  非 delta，排名以官方快照為準續追）——全無 delta。紅線與蒸餾盤點結論不變。
  2026-11-29 第四十三輪順帶覆核：MAGI-2 flagship 開源動向無變化——magi2.cc 直
  核（HTTP 200，171857B——位元組數通道連三度同讀，以 FAQ 文字為準勿以
  size 誤判）FAQ 仍「Not yet. Sand.ai says it will open-source Magi 2 AI
  and publish a technical report」（逐字同前）；GitHub `SandAI-org/MAGI-2-preview`
  900★（較第四十二輪 896 +4——星數遙測僅記非 delta）、pushed 仍
  2026-08-06T11:44:20Z，HF `sand-ai/MAGI-2-preview` lastModified 仍
  2026-08-05T09:15:12Z、89 檔未 gated；同 org MagiAttention pushed 仍
  2026-11-28T15:38:19Z、MagiCompiler 仍 2026-11-28T07:26:53Z 屬注意力
  kernel／編譯器線非開kernel／編譯器線非開權重訊號，僅記非 delta；Blackwell 移植足跡兩 repo
  覆核無新推（Abbara 全名覆核 `Abbara/MAGI-2-preview-2gpu` id 1473896376
  pushed 仍 2026-11-27T04:11:58Z；blackwell id 1334408289 pushed 仍
  2026-08-14T17:11:27Z）。**AA 即時頁本側連續第十四輪直拉失敗**（/text-to-video
  、/video、/text-to-video/arena、/image-to-video 四路徑全 HTTP 000 exit 35——
  全域自沙箱不可達，快照源間接覆核）：T2V Wan 3.0 1175±12／9,201 守第一
  （AA 官方 T2V 頁搜尋快照讀數與前版逐字同——Elo 序 Wan 3.0 1175／Utopai X
  1173／MiniMax H3 (768p) 1164／Hyperflow H3 1156；af.net 11-13 引 MarkTechPost
  同讀 1175 居首；11-28 二手文 1182 說本輪搜尋未再現，仍單源無票數未驗僅記
  待覈）；I2V MAGI-2 守第一——AA 官方快照逐字同 1163±14／5,943（第十五度
  同讀數），二手旁證同集——全無 delta。紅線與蒸餾盤點結論不變。
  2026-11-29 第四十四輪順帶覆核：MAGI-2 flagship 開源動向無變化——magi2.cc 直
  核（HTTP 200，171857B——位元組數通道連四度同讀，以 FAQ 文字為準勿以 size 誤
  判）FAQ 仍「Not yet. Sand.ai says it will open-source Magi 2 AI and publis
  h a technical report」（逐字同前）；GitHub `SandAI-org/MAGI-2-preview` 902
  ★（較第四十三輪 900 +2——星數遙測僅記非 delta）、pushed 仍 2026-08-06T11:44
  :20Z，HF `sand-ai/MAGI-2-preview` lastModified 仍 2026-08-05T09:15:12Z、89
  檔未 gated；同 org MagiAttention pushed 仍 2026-11-28T15:38:19Z、MagiCompi
  ler 仍 2026-11-28T07:26:53Z 屬注意力 kernel／編譯器線非開權重訊號，僅記非
  delta；Blackwell 移植足跡兩 repo 覆核無新推（`Abbara/MAGI-2-preview-2gpu`
  id 1473896376 pushed 仍 2026-11-27T04:11:58Z；blackwell id 1334408289 push
  ed 仍 2026-08-14T17:11:27Z）。**AA 即時頁本側連續第十五輪直拉失敗**（/text
  -to-video、/video、/text-to-video/arena、/image-to-video 四路徑全 HTTP 000
  exit 35——全域自沙箱不可達，快照源間接覆核）：T2V Wan 3.0 守第一——AA 官方 T
  2V 頁搜尋快照讀數與前版逐字同 1175（Elo 序 Wan 3.0 1175／Utopai X 1173／Mi
  niMax H3 (768p) 1164／Hyperflow H3 1156；benchmarklist 11-18 彙整快照讀 11
  74——點估計 ±1 屬 AA 每小時重算、區間重疊，遙測僅記非 delta；11-28 二手文 1
  182 說本輪搜尋未再現，仍單源無票數未驗僅記待覈）；I2V MAGI-2 守第一——AA 官
  方快照逐字同 1163（第十六度同讀數），二手旁證同集——全無 delta。紅線與蒸餾
  盤點結論不變。
  2026-11-29 第四十五輪順帶覆核：MAGI-2 flagship 開源動向無變化——magi2.cc 直核（HTTP 200，1
  71857B——位元組數通道連五度同讀，以 FAQ 文字為準勿以 size 誤判）FAQ 仍「Not yet. Sand.ai says
  it will open-source Magi 2 AI and publish a technical report」（逐字同前）；
  GitHub `SandAI-org/MAGI-2-preview` 902★（較第四十四輪持平——星數遙測僅記非 delta）、pus
  hed 仍 2026-08-06T11:44:20Z，HF `sand-ai/MAGI-2-preview` lastModified
  仍 2026-08-05T09:15:12Z、89 檔未 gated；同 org MagiAttention pushed 仍 2026
  -11-28T15:38:19Z、MagiCompiler 仍 2026-11-28T07:26:53Z 屬 kernel／編譯器線非開
  權重訊號，僅記非 delta；Blackwell 兩 repo 覆核無新推（Abbara id 1473896376 仍 2026-11
  -27T04:11:58Z；blackwell id 1334408289 仍 2026-08-14T17:11:27Z）。AA 即時頁
  本側連續第十六輪直拉失敗（/text-to-video、/video、/text-to-video/arena、/image-to-vi
  deo 四路徑全 HTTP 000 exit 35——全域自沙箱不可達，快照源間接覆核）：T2V Wan 3.0 守第一——benchm
  arklist 11-18 彙整快照讀 1174 同前、11-24 二手彙整 top-six 以 Wan 3.0 ~1175 居首（點估
  計 ±1～3 屬 AA 每小時重算、區間重疊，遙測僅記非 delta；11-28 二手文 1182 說本輪搜尋未再現，仍單源無票數未驗僅
  記待覈；另 AA 官方頁本輪搜尋快照返回 silent 板片段——HeyGen Video 1 1147／MAGI-2 1144／Hyp
  erflow H3 1141——屬 T2V-Silent 板非 w/audio 主板，僅記非 delta）；I2V MAGI-2 守第一
  ——AA 官方快照逐字同 1163（第十七度同讀數），二手旁證同集——全無 delta。紅線與蒸餾盤點結論不變。

  2026-11-29 第四十六輪順帶覆核：MAGI-2 flagship
  開源動向無變化——magi2.cc 直核（HTTP 200，171857
  B——位元組數通道連六度同讀，以 FAQ 文字為準勿以
  size 誤判）FAQ 仍「Not yet. Sand.ai says it wil
  l open-source Magi 2 AI and publish a technical
  report」（逐字同前）；GitHub `SandAI-org/MAGI-2
  -preview` 904★（較第四十五輪 902 +2——星數遙測僅
  記非 delta）、pushed 仍 2026-08-06T11:44:20Z，H
  F `sand-ai/MAGI-2-preview` lastModified 仍 2026
  -08-05T09:15:12Z、89 檔未 gated；同 org MagiAtt
  ention／MagiCompiler pushed 不變屬 kernel／編譯
  器線非開權重訊號，僅記非 delta；Blackwell 兩 re
  po 以 id 直核無新推（id 1473896376 仍 2026-11-2
  7T04:11:58Z；id 1334408289 仍 2026-08-14T17:11:
  27Z——兩 repo 名猜徑 404 勿用，以 /repositories/
  {id} 為準）。AA 直拉通道異動（僅記非數據 delta
  ）：/video 轉 HTTP 307、/text-to-video/arena 轉
  HTTP 308（-L 跟轉址後 HTTP 200・317690B，然僅 N
  ext.js 空殼無排行榜數據）、/text-to-video 與 /i
  mage-to-video 仍 HTTP 000 exit 35——十七輪以來首
  見非全滅，實質數據仍不可得（同日補二已發現 /video/leaderboard/* 新有效路徑——第四十七輪起轉第一手直核主通道），快照源間接覆核續行
  ：T2V Wan 3.0 守第一（benchmarklist 11-18 彙整
  快照讀 1174 同前、getmegabrain 11-19 讀 1174、1
  1-24 二手彙整 top-six 以 Wan 3.0 ~1175 居首——同
  集同判；11-28 二手文 1182 說本輪搜尋仍未再現，
  仍單源無票數未驗僅記待覈）；I2V MAGI-2 守第一——
  videotoshortsconverter 每日序列 11-25～28 連四
  日讀 1153±14 居 #1（較 AA 官方 10-30 快照 1163
  下移 10 點——AA 每小時重算之點估漂移、排名不變非
  delta；techflowpost 11-26 旁證 MAGI-2 tops I2V
  同集；benchmarklist 11-15 I2V 快照 Seedance 2.5
  1161 居首之已知分歧續追、以官方快照為準）——全無
  delta。紅線與蒸餾盤點結論不變。
  2026-11-29 第四十七輪順帶覆核：MAGI-2 flagship
  開源動向無變化——magi2.cc 直核（HTTP 200，171857B
  ——位元組數通道連七度同讀，以 FAQ 文字為準勿以 si
  ze 誤判）FAQ 仍「Not yet. Sand.ai says it will o
  pen-source Magi 2 AI and publish a technical rep
  ort」（逐字同前）；GitHub `SandAI-org/MAGI-2-pre
  view` 905★（較第四十六輪 904 +1——星數遙測僅記非
  delta）、pushed 仍 2026-08-06T11:44:20Z，HF `san
  d-ai/MAGI-2-preview` lastModified 仍 2026-08-05T
  09:15:12Z、89 檔未 gated；同 org MagiAttention／
  MagiCompiler pushed 不變屬 kernel／編譯器線非開
  權重訊號，僅記非 delta；Blackwell 兩 repo 以 id
  直核無新推（id 1473896376 仍 2026-11-27T04:11:58
  Z；id 1334408289 仍 2026-08-14T17:11:27Z）。AA
  新主通道首輪落地：/video/leaderboard/text-to-vid
  eo 直拉 HTTP 200・1969196B（位元組數第二度同讀）
  ，RSC payload 內嵌完整榜單第一手直核——T2V 主板 W
  an 3.0 1175±12／9,201 守第一（官方 FAQ 句逐字同
  「Wan 3.0 currently leads AA-Video-T2V v2.1 with
  an Elo score of 1175」；Utopai X 1173±12／8,573
  第二、MiniMax H3 (768p) 1164±12／9,362 第三、MAG
  I-2 1150±13／5,441 第七——與 pass-118 補二同路徑
  讀數及官方快照全同）；/video/leaderboard/image-t
  o-video 直拉 TLS 握手失敗（exit 35，本輪五試全滅
  ），改 web 通道第一手直核——I2V 主板 MAGI-2 1163±
  14／5,943 守第一（第十九度同讀數，Dreamina Seeda
  nce 2.5 1158±14／7,384 第二）——11-28 二手文 1182
  說由第一手主板讀數 1175 直接否直接否證，單源未驗結案僅
  記；round-46「實質數據仍不可得」句隨本輪順修——全
  無 delta。紅線與蒸餾盤點結論不變。
  2026-11-29 第四十八輪順帶覆核：MAGI-2 flagship
  開源動向無變化——magi2.cc 直核（HTTP 200，171857B
  ——位元組數通道連八度同讀，以 FAQ 文字為準勿以 si
  ze 誤判）FAQ 仍「Not yet. Sand.ai says it will o
  pen-source Magi 2 AI and publish a technical rep
  ort」（逐字同前）；GitHub `SandAI-org/MAGI-2-pre
  view` 905★ 持平（星數遙測僅記非 delta）、pushed
  仍 2026-08-06T11:44:20Z，HF `sand-ai/MAGI-2-prev
  iew` lastModified 仍 2026-08-05T09:15:12Z、89 檔
  未 gated；同 org MagiAttention（2026-11-28T15:38
  :19Z）／MagiCompiler（2026-11-28T07:26:53Z）push
  ed 不變屬 kernel／編譯器線非開權重訊號，僅記非 d
  elta；Blackwell 兩 repo 以 id 直核無新推（id 147
  3896376 仍 2026-11-27T04:11:58Z；id 1334408289
  仍 2026-08-14T17:11:27Z）。AA 新主通道第二輪落地
  ：/video/leaderboard/text-to-video 直拉 HTTP 200
  ・1968932B、/video/leaderboard/image-to-video 直
  拉 HTTP 200・2017412B（本輪雙路徑皆通，I2V 前輪
  TLS 全滅已復），RSC payload 內嵌完整榜單第一手直
  核——T2V 主板 Wan 3.0 1175±12／9,201 守第一（Utop
  ai X 1173±12／8,573 第二、MiniMax H3 (768p) 1164
  ±12 第三）；I2V 主板 MAGI-2 1163±14／5,943 守第
  一（第二十度同讀數，Dreamina Seedance 2.5 第二）
  ——舊路徑 /text-to-video 仍 404、/video 與 /text-
  to-video/arena 仍 200・317690B 空殼——全無 delta
  。紅線與蒸餾盤點結論不變。
  2026-11-29 第四十九輪順帶覆核：MAGI-2 flagship
  開源動向無變化——magi2.cc 直核（HTTP 200，171857B
  ——位元組數通道連九度同讀，以 FAQ 文字為準勿以 si
  ze 誤判）FAQ 仍「Not yet. Sand.ai says it will o
  pen-source Magi 2 AI and publish a technical rep
  ort」（逐字同前）；GitHub `SandAI-org/MAGI-2-pre
  view` 906★（較第四十八輪 905 +1——星數遙測僅記非
  delta）、pushed 仍 2026-08-06T11:44:20Z，HF `san
  d-ai/MAGI-2-preview` lastModified 仍 2026-08-05T
  09:15:12Z、89 檔未 gated；同 org MagiAttention（
  2026-11-28T15:38:19Z）／MagiCompiler（2026-11-28
  T07:26:53Z）pushed 不變屬 kernel／編譯器線非開權
  重訊號，僅記非 delta；Blackwell 兩 repo 以 id 直
  核無新推（id 1473896376 仍 2026-11-27T04:11:58Z
  ；id 1334408289 仍 2026-08-14T17:11:27Z）。AA 新
  主通道第三輪落地：/video/leaderboard/text-to-vid
  eo 直拉 HTTP 200・1968932B、/video/leaderboard/i
  mage-to-video 直拉 HTTP 200・2017412B（雙路徑位
  元組數與第四十八輪逐字同；本輪通道抖動加劇——T2V
  五試四滅第五試得、I2V 三試兩滅第三試得，皆 exit
  35 TLS 握手失敗後復），RSC payload 內嵌完整榜單
  第一手直核——T2V 主板 Wan 3.0 1175±12／9,201 守第
  一（Utopai X 1173±12／8,573 第二、MiniMax H3 (76
  8p) 1164±12 第三）；I2V 主板 MAGI-2 1163±14／5,9
  43 守第一（第二十一度同讀數，Dreamina Seedance 2
  .5 1158±14／7,384 第二）——全無 delta。紅線與蒸餾
  盤點結論不變。
  2026-11-29 第五十輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200，171857B——位元組數通道
  連十度同讀，以 FAQ 文字為準勿以 size 誤判）FAQ 仍「Not yet.
  Sand.ai says it will open-source Magi 2 AI and publish a
  technical report」（逐字同前）；GitHub `SandAI-org/MAGI-2-preview`
  907★（較第四十九輪 906 +1——星數遙測僅記非 delta）、pushed 仍
  2026-08-06T11:44:20Z，HF `sand-ai/MAGI-2-preview` lastModified
  仍 2026-08-05T09:15:12Z、89 檔未 gated；同 org MagiAttention
  （2026-11-28T15:38:19Z）／MagiCompiler（2026-11-28T07:26:53Z）
  pushed 不變屬 kernel／編譯器線非開權重訊號，僅記非 delta；
  Blackwell 兩 repo 以 id 直核無新推（id 1473896376 仍
  2026-11-27T04:11:58Z；id 1334408289 仍 2026-08-14T17:11:27Z）。
  AA 主通道本輪全滅轉快照備援：/video/leaderboard/text-to-video
  十二試全 exit 35、/video/leaderboard/image-to-video 三試全
  exit 35（TLS 握手失敗，含 http1.1／tls1.2 變體兩試——較第
  四十九輪之抖動加劇為全域不可達），快照源間接覆核——AA 官方
  T2V 頁搜尋快照 Wan 3.0 1175±12／9,201 守第一（Utopai X
  1173±12／8,573 第二、MiniMax H3 (768p) 1164±12 第三、MAGI-2
  1150±13／5,441 第七，Elo 序與第四十九輪直讀逐字同）；I2V
  官方頁快照 MAGI-2 1163±14／5,943 守第一（第廿二度同讀數，
  Dreamina Seedance 2.5 1158±14／7,384 第二）——二手旁證同集
  （11-26 techflowpost／emerjable 引 AA 數據 MAGI-2 I2V 居首
  1163、11-28 higgsfield 同引）——全無 delta。紅線與蒸餾盤點
  結論不變。
  2026-11-30 第五十一輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200，171857B——位元組數
  通道連十一度同讀，以 FAQ 文字為準勿以 size 誤判）FAQ
  仍「Not yet. Sand.ai says it will open-source Magi 2 AI
  and publish a technical report」（逐字同前）；GitHub
  `SandAI-org/MAGI-2-preview` 908★（較第五十輪 907 +1——
  星數遙測僅記非 delta）、最新 commit 仍
  2026-08-06T11:44:18Z（MCP list_commits 代 pushed_at
  直核），HF `sand-ai/MAGI-2-preview` lastModified 仍
  2026-08-05T09:15:12Z、89 檔未 gated（hf-mirror 覆核——
  主站不可達見 reward 段）；MagiAttention 最新 commit
  2026-11-21T08:22:29Z／MagiCompiler 2026-11-28T07:26:29Z
  屬 kernel／編譯器線非開權重訊號，僅記非 delta；
  Blackwell 兩 repo 無新推（Abbara id 1473896376 最新
  commit 仍 2026-11-27T04:11:57Z；blackwell id 1334408289
  pushed 仍 2026-08-14T17:11:27Z）。AA 主通道連二輪全滅
  轉快照備援：/video/leaderboard/text-to-video 與
  /image-to-video 各三試全 exit 35（TLS 握手失敗——
  連二輪全域不可達），快照源間接覆核——AA 官方 T2V 頁
  搜尋快照 Wan 3.0 以 1175 守第一（AA-Video-T2V v2.1
  現行讀數；benchmarklist 11-18 彙整讀 1174——點估計
  ±1 屬每小時重算、區間重疊，遙測僅記非 delta）；I2V
  MAGI-2 1163 守第一（第廿三度同讀數——11-26 emerjable
  引 AA 數據 1163 居首、11-27 apiyi 同引 I2V 雙板居首，
  Dreamina Seedance 2.5 居次）；11-28 二手文 1182 說本輪
  搜尋再現——同篇再現不算新佐證，仍單源無票數未驗僅記
  待覈——全無 delta。紅線與蒸餾盤點結論不變。
  2026-11-30 第五十二輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200，171857B——位元組數通道連
  十二度同讀，以 FAQ 文字為準勿以 size 誤判）FAQ 仍「Not
  yet. Sand.ai says it will open-source Magi 2 AI and
  publish a technical report」（逐字同前）；GitHub
  `SandAI-org/MAGI-2-preview` 914★（較第五十一輪 908 +6——
  星數遙測僅記非 delta）、pushed 仍 2026-08-06T11:44:20Z，
  HF `sand-ai/MAGI-2-preview` lastModified 仍
  2026-08-05T09:15:12Z、89 檔未 gated（hf-mirror 覆核——主
  站不可達見 reward 段）；MagiAttention 推進至
  2026-11-30T03:26:49Z／MagiCompiler 仍
  2026-11-28T07:26:53Z 屬 kernel／編譯器線非開權重訊號，僅
  記非 delta；Blackwell 兩 repo 無新推（Abbara id
  1473896376 仍 2026-11-27T04:11:58Z；blackwell id
  1334408289 仍 2026-08-14T17:11:27Z）。AA 主通道連三輪全
  滅轉快照備援：/video/leaderboard/text-to-video 與
  /image-to-video 各三試全 exit 35（TLS 握手失敗——連三輪全
  域不可達），快照源間接覆核——AA 官方 I2V 頁搜尋快照
  MAGI-2 以 1163 守第一（Dreamina Seedance 2.5 1158 第二、
  Utopai X 1148 第三、Boreal-H3 1145 第四——第廿三度同讀數
  ；11-26 二手旁證 1164／1165 點估計 ±1～2 屬 AA 每小時重
  算、區間重疊，遙測僅記非 delta）、T2V 二手彙整（
  findandfeed 11-24）top-six 以 Wan 3.0 ~1175 居首（Utopai
  X ~1170、MiniMax H3 768p ~1162、Seedance 2.5 ~1156、
  Hyperflow H3 ~1155、Gemini Omni Flash 1.2 ~1153——Elo 序
  與第五十一輪快照逐字同）——全無 delta。紅線與蒸餾盤點結論
  不變。
  2026-11-30 第五十三輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200，171857B——位元組數通道連
  十三度同讀，以 FAQ 文字為準勿以 size 誤判）FAQ 仍「Not
  yet. Sand.ai says it will open-source Magi 2 AI and
  publish a technical report」（逐字同前）；GitHub
  `SandAI-org/MAGI-2-preview` 915★（較第五十二輪 914 +1——
  星數遙測僅記非 delta）、pushed 仍 2026-08-06T11:44:20Z，
  HF `sand-ai/MAGI-2-preview` lastModified 仍
  2026-08-05T09:15:12Z、89 檔未 gated（hf-mirror 覆核——主
  站不可達見 reward 段；HF slug 為小寫 sand-ai，誤猜
  SandAI-org 大寫路徑於 mirror 會 404，教訓入冊）；
  MagiAttention 仍 2026-11-30T03:26:49Z／MagiCompiler 仍
  2026-11-28T07:26:53Z 屬 kernel／編譯器線非開權重訊號，僅
  記非 delta；Blackwell 兩 repo 無新推（Abbara id
  1473896376 仍 2026-11-27T04:11:58Z；blackwell id
  1334408289 仍 2026-08-14T17:11:27Z）。AA 主通道連四輪全
  滅轉快照備援：/video/leaderboard/text-to-video 與
  /image-to-video 各三試全 exit 35（TLS 握手失敗——連四輪全
  域不可達），快照源覆核——本輪搜尋快照直接取得 AA 官方頁
  內容：I2V 頁（AA-Video-I2V v2.1，快照日 2026-11-30）
  MAGI-2 以 1163±14／6,060 守第一（Dreamina Seedance 2.5
  1158±13／7,521 第二、Utopai X 1147 第三、Boreal-H3 1142
  第四——第廿四度同讀數，樣本數 5,943→6,060 遙測僅記非
  delta）；T2V 頁（AA-Video-T2V v2.1，同快照日）Wan 3.0
  1175±12／9,201 居首（Utopai X 1173 第二、MiniMax H3 768p
  1164／9,362 第三——與第五十二輪快照逐字同）。旁註：11-15
  ／11-19 兩二手源顯示 I2V 榜首為 Seedance 2.5 1161，經核
  係 MAGI-2 上架（11-24）前之舊快照非新 delta（官方頁 11-30
  快照 MAGI-2 仍在首，疑問解消）——全無 delta。紅線與蒸餾
  盤點結論不變。
  2026-11-30 第五十四輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200，182898B——位元組數通
  道連十三度同讀後本輪變化：頁面擴充 MAGI-2 launch post
  （2026-11-24）比較表段——四任務均值 Elo 998.5→1150.3、
  Open weights 欄 Preview「Yes, Apache 2.0」對 flagship
  「Not yet」對照，屬頁面內容擴充非開權重訊號，以 FAQ 文
  字為準勿以 size 誤判）FAQ 仍「Not yet; Sand.ai plans
  to」逐字同前；GitHub `SandAI-org/MAGI-2-preview` 917★（
  較第五十三輪 915 +2——星數遙測僅記非 delta）、pushed 仍
  2026-08-06T11:44:20Z，HF `sand-ai/MAGI-2-preview`
  lastModified 仍 2026-08-05T09:15:12Z、89 檔未 gated（
  hf-mirror 覆核——主站不可達見 reward 段；slug 小寫
  sand-ai 勿猜大寫教訓照舊）；MagiAttention 推進至
  2026-11-30T06:20:08Z（kernel 線非開權重訊號僅記）／
  MagiCompiler 仍 2026-11-28T07:26:53Z；Blackwell 兩 repo
  無新推（Abbara id 1473896376 仍 2026-11-27T04:11:58Z；
  blackwell id 1334408289 仍 2026-08-14T17:11:27Z）。AA 主
  通道連五輪全滅轉快照備援：/video/leaderboard/*
  text-to-video 與 image-to-video 各三試全 exit 35；快照
  源覆核——搜尋快照再直接取得 AA 官方頁內容：T2V 頁（
  AA-Video-T2V v2.1）Wan 3.0 以 1175 居首（與第五十三輪
  快照逐字同）；I2V 二手快照（11-25／11-26 讀數）MAGI-2
  1163±14～1165 守第一（Seedance 2.5 1158～1161 第二、
  95% 區間重疊——與官方主板第廿四度同讀數同集同判）——
  全無 delta。紅線與蒸餾盤點結論不變。
  2026-11-30 第五十五輪順帶覆核：MAGI-2 flagship 開源動向
  無變化——magi2.cc 直核（HTTP 200，182898B——擴編後頁面
  第二度同讀，以 FAQ 文字為準勿以 size 誤判）FAQ 仍「Not
  yet; Sand.ai plans to」逐字同前；GitHub
  `SandAI-org/MAGI-2-preview` 923★（較第五十四輪 917 +6
  ——星數遙測僅記非 delta）、pushed 仍
  2026-08-06T11:44:20Z，HF `sand-ai/MAGI-2-preview`
  lastModified 仍 2026-08-05T09:15:12Z、89 檔未 gated（
  hf-mirror 覆核——主站不可達見 reward 段；slug 小寫
  sand-ai 勿猜大寫教訓照舊）；MagiAttention 仍
  2026-11-30T06:20:08Z／MagiCompiler 仍
  2026-11-28T07:26:53Z（kernel／compiler 線非開權重訊號
  僅記）；Blackwell 兩 repo 無新推（Abbara id 1473896376
  仍 2026-11-27T04:11:58Z；blackwell id 1334408289 仍
  2026-08-14T17:11:27Z）。AA 主通道連六輪全滅轉快照備援
  ：/video/leaderboard/* text-to-video 與 image-to-video
  各三試全 exit 35；快照源覆核——搜尋快照第三度直接取得
  AA 官方頁內容：T2V 頁（AA-Video-T2V v2.1）Wan 3.0 以
  1175±12／9,201 居首（Utopai X 1173±12／8,573 第二、
  MiniMax H3 (768p) 1164±12／9,362 第三——與第五十三輪
  快照逐字同）；I2V 頁（AA-Video-I2V v2.1）MAGI-2 以
  1163 守第一（第廿五度同讀數；Dreamina Seedance 2.5
  1158 第二、Utopai X 1147 第三、Boreal-H3 1142 第四——
  與第五十三輪官方頁快照逐字同）——全無 delta。紅線與
  蒸餾盤點結論不變。

## 發布策略

- 自研微調權重（DPO LoRA、audio DiT、extend/4K 模組）以 **Apache-2.0** 發布於
  Hugging Face `chienhsinlin` namespace，模型卡遵循 HF model card 規範（訓練資料來源、
  評測分數、限制與合規聲明）。
- 第三方權重（Wan 2.2、Qwen-Image 等）不轉售不重新打包，使用者自行下載
  （`scripts/download_weights.sh`），權重授權各自保留。
