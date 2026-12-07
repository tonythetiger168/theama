# Seedance 系列可借鏡之處（2026-12-01）

請求：Tony 2026-12-01「聽說 seedance3.0 快出，有什麼可以學習？」。
本筆記只讀公開資料，**未開 pod、未花 GPU 費用**。Seedance 為閉源 API，
豆包／即梦服務協議禁止以其服務或生成內容做模型開發與微調（見
`docs/model-roadmap.md` 2026-11-26 蒸餾合法性盤點）：**只學公開論文的方法論，
Seedance 任何輸出不得進入 Theama 訓練、蒸餾或偏好資料。**

## Seedance 3.0 現況：未發布

| 項目 | 狀態 | 出處 |
|---|---|---|
| 官方是否宣布 3.0 | **否**。截至 2026-11-14 的第三方檢查，Seed／BytePlus／火山引擎均無 3.0 模型 ID 或價格，Seed 網站最新仍為 2.5 | argolink.io（11-09）、seedanceai.dev（11-14）、wavespeed.ai（11-04） |
| 發布時間 | **推測**：ArgoLink 猜 12 月 FORCE 大會；seedanceai.dev 依歷代間隔算約 2027-01 中至 03 底。兩者都自稱非官方 | 同上 |
| 傳聞規格 | **傳聞**：更緊的 A/V 與 lip-sync、多鏡頭角色一致、2K/4K、更強參考、更長更快。無官方佐證 | wavespeed.ai（API 轉售商，有商業利益） |

結論：3.0 沒有可學的技術內容。可學的是已公開的 1.0／1.5 pro／2.0 技術報告與 2.5 官方部落格。

## 已確認的公開技術點

| 版本 | 日期 | 確認內容 | 出處 |
|---|---|---|---|
| 1.0 | 2025-06 | 空間／時間層解耦＋interleaved multimodal 位置編碼，單模型兼做 T2V/I2V/多鏡頭；時間層用 window attention 省算力；多階段蒸餾 >10× 端到端加速；多個 reward model 做影片 RLHF；480p→720p/1080p 級聯 refiner；資料：鏡頭切分（≤12 s）、去浮水印／字幕、品質過濾、語義去重、再平衡；dense caption＋prompt rewriter | arXiv 2506.09113 |
| 1.5 pro | 2025-12 | **原生音畫聯合**：雙分支 MMDiT＋cross-modal joint module；captioning 系統**分開產生 video 與 audio 描述**；curriculum 資料排程；**多任務預訓練 T2VA/I2VA/T2V/I2V**；SFT；多維 reward RLHF（motion、美學、audio fidelity），RLHF 訓練提速約 3×；多階段蒸餾＋量化＋平行 >10×；A/V sync 用人評分兩類：**語音對嘴型**、**音效對事件** | arXiv 2512.13507 |
| 2.0 | 2026-02-12 | 統一多模態音畫架構，輸入文／圖／音／影；15 s 多鏡頭、雙聲道；影片編輯與延長；結語提到「sparse architecture 的效率」。自述弱點含偶發音訊失真 | arXiv 2604.14148（僅讀摘要）、Seed 官方部落格 |
| 2.5 | 2026-07-31 | 單次 30 s＋多輪延長，長片仍保持音畫同步；30 圖＋10 影＋10 音參考；**時間戳級**音畫編輯；刻意壓低「不受控的字幕與背景音樂」 | Seed 官方部落格 |

未公開（不要猜）：參數量、audio codec 與幀率、A/V token 的位置／時間對齊方式、cross-attention 佈局、蒸餾步數、sync 自動指標。

## 對照 Theama：可行動清單

Theama 現況：Wan 2.2 TI2V-5B 凍結骨幹＋clean-room audio DiT＋`CrossModalBridge`；
PR #9 已加 `time_rope`（共享時間軸 RoPE）與 `qk_norm`；預算為單張 A40 48 GB。

架構上 Seedance 是雙分支一起訓練的 MMDiT；Theama 是凍結影像骨幹＋bridge。
**不改路線**：單卡 A40 訓不動雙分支聯合預訓練，而 Seedance 沒公開的對齊細節，
我們已用 MAGI-2 的共享時間軸補上。值得學的是**資料、訓練配方、評測與效率**。

| 優先 | 借鏡點 | Theama 具體動作 | 需 GPU？ |
|---|---|---|---|
| P0 | 分開的 audio caption（1.5） | AV manifest 增加選填 `audio_caption`（環境音、語音內容、音樂有無），`encode_texts.py` 多編一份；audio DiT 的文字條件改吃 audio caption，缺值退回 `caption`。分模態 CFG 才有獨立的條件可以 drop | 否（CPU 改碼＋測試） |
| P0 | 多任務訓練 T2VA/I2VA/T2V/I2V（1.5） | `joint_av_runner` 加 task mix：每個 batch 依比例選 T2VA／I2VA（TI2V-5B 本身支援首幀條件），以及「只訓音訊」的 V2A（影像給乾淨 latent、只算 audio loss）。bridge-warmup 階段先用 V2A 為主，最省算力且直接練對齊 | 否（CPU 實作）；驗證要 A40 |
| P0 | 抑制字幕與 BGM（2.5） | manifest 品質欄位加 `burned_subtitles`、`music_only`／`has_bgm` 旗標，`check_av_manifest.py` 可依旗標過濾或降權；caption 寫明「無背景音樂」讓模型學到可控 | 否 |
| P1 | A/V sync 評測分兩類（1.5） | eval set 拆「語音對嘴型」與「音效對事件（碰撞、腳步、關門）」兩個子集分開計分；自動指標用 AV 偏移估計（需選授權乾淨的 sync 模型，候選要先查授權，ImageBind 為 CC-BY-NC 不可用） | 生成時要 |
| P1 | 多維 reward RLHF（1.0/1.5） | P1a 的 VideoReward＋LoRA-DPO 擴成三軸：影像品質、audio fidelity、A/V sync；偏好對只用 Theama 自產樣本。先做 sync reward（可用人工打亂時間的負例自監督訓練一個小分類器，不依賴外部模型） | 是 |
| P1 | 多階段蒸餾（1.0/1.5 >10×） | 對 A40 最划算：先 CFG 蒸餾（分模態兩個 scale 合成一次前向），再步數蒸餾。只蒸 Wan 2.2／Theama 自己，符合現行自我蒸餾路線。目前 842 s/clip 是主要痛點 | 是 |
| P2 | 時間層 window attention（1.0） | 30 s 接續（THEAMA-Extend）時，audio DiT 的 self-attention 與 bridge 可改區域時間窗；`time_rope` 已提供時間座標，窗內遮罩容易加 | 否（先 CPU） |
| P2 | 30 s 一鏡到底＋多輪延長（2.5） | 驗證 SVI 式接續的方向正確；接續時把前段音訊尾端一起當條件（已在設計內），段間 sync 漂移要列入 eval | 是 |
| P2 | 時間戳級編輯（2.5） | 長期：bridge 已有共享時間軸，可在指定時間區間做 masked re-noise（只重生該段音或畫）。列 M3+ 觀察 | — |
| 觀察 | 級聯 refiner 480p→1080p（1.0） | 與 THEAMA-4K two-stage regenerate 同方向，不需改計畫 | — |

## 下一步（給接手的 agent）

1. ~~CPU 先做 P0 三項~~ **已完成 2026-12-06**：`audio_caption`（`encode_texts.py --field audio` → `train_joint_av.py --audio-text-cache --manifest`）、`training.task_mix`（T2VA／I2VA／V2A，可分 phase）、`burned_subtitles`／`has_bgm`／`music_only` 旗標（`check_av_manifest.py --drop-* --write-filtered`）。皆 opt-in，CPU 測試在 `tests/test_m2_seedance_p0.py`；用法見 `docs/gpu-acceptance-runbook.md` §5.3。 2026-12-07 補上 CPU 標註流程 `scripts/annotate_av_manifest.py`（啟發式＋人工 sidecar，門檻僅以合成訊號校準，需用真實授權素材人工抽查後再調）。
2. 下一次 A40 bridge-warmup 時，用 `time_rope`＋`qk_norm`＋V2A 為主的 task mix，並固定全部 RNG 種子（見 `docs/status.md` 2026-11-30 A/B 說明）。
3. Seedance 3.0 若發布：只更新本檔與 `docs/model-roadmap.md` 的競品表，讀官方技術報告；仍不得用其輸出。

## 來源

- Seedance 1.0 技術報告：https://arxiv.org/abs/2506.09113
- Seedance 1.5 pro 技術報告：https://arxiv.org/abs/2512.13507
- Seedance 2.0 技術報告：https://arxiv.org/abs/2604.14148
- Seedance 2.0 官方發布：https://seed.bytedance.com/en/blog/seedance-2-0-正式发布
- Seedance 2.5 官方發布：https://seed.bytedance.com/en/blog/one-take-creation-flexible-referencing-introducing-seedance-2-5
- 3.0 狀態（第三方）：https://wavespeed.ai/blog/ai-news/seedance-3-0-rumors-what-to-expect/ 、https://argolink.io/en/blog/seedance-3-0-release-date 、https://seedanceai.dev/seedance-3-0
