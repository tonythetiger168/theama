# MAGI-2 商用第二主幹計畫＋開源影音／文生圖／語音模型商用授權與 AA 排名比較（2026-12-20）

請求：Tony（2026-12-20，語音）「再做一個商用主幹，用 MAGI-2 的開源來商用」，
以及「還有什麼可以拿來商用的開源影音 model？」。

本文件為**文件層研究**：未下載權重、未開 pod、未花 GPU 費用。所有 GPU 步驟
都需要 Tony 在 thread 內另外打字核准費用後才會執行。

前情：`docs/magi-2-evaluation.md`（PR #8，2026-11-28）結論是「不換底座、只當讀碼
參考」；`docs/theama-magi.md`（PR #18）是 clean-room 自研研究線。本文件改回答
「直接拿 MAGI-2 開源權重做**商用**」這個新問題，Wan 2.2 主幹不變。

## 一句話結論

**可以合法商用，但只有 114B Preview 能用，而且不是「全棧 Apache」。**
Transformer、文字編碼器、影片 VAE 都是 Apache-2.0；唯一卡點是音訊 VAE 來自
Stable Audio Open 1.0（Stability AI Community License：年營收 < 100 萬美元免費
商用但需註冊，超過要買 Enterprise）。480B 旗艦到今天仍無權重、無授權，**不能
商用、輸出也不能進訓練**。建議分三階段：先花約 $70 做推論試跑比品質，再決定要
不要花 $350–850 做 LoRA 試訓，不建議全參微調。

## 1. MAGI-2 現況重新查核（2026-12-20）

| 項目 | MAGI-2 Preview | MAGI-2 旗艦 |
|---|---|---|
| 權重 | **已開放**，HF `sand-ai/MAGI-2-preview`，約 307 GB，檔案 4 個月未更新 | **仍未開放**（11-24 發表時說「soon」，至今無日期） |
| 授權 | Apache-2.0（model card 與 GitHub LICENSE） | **未公布**；只有 hosted API（Higgsfield、magi-2.run 等） |
| 規模 | 114B MoE、約 6B active/token；preview 228 GB＋refiner 14 GB | 約 480B／28B active |
| 輸出 | 固定 10 秒、preview 512x896 → refiner 1080p，100＋5 步 | 4–30 秒、1080p |
| 訓練碼 | **無**（repo 自述 inference code）；蒸餾版 checkpoint 仍「Coming soon」 | 無 |
| 品質 | AA 榜中段（T2V #22／I2V #30，11 月快照） | AA I2V with audio #1 |

Preview 內含元件與授權（逐一核對）：

| 元件 | 來源 | 授權 | 商用 |
|---|---|---|---|
| Transformer（preview＋refiner） | Sand.ai | Apache-2.0 | ✅ 附 LICENSE／NOTICE |
| Text encoder | Qwen3.5-27B | Apache-2.0 | ✅ |
| Video VAE | Wan2.2-TI2V-5B VAE | Apache-2.0 | ✅（與 Theama 主幹同一 latent 空間） |
| Audio VAE | Stable Audio Open 1.0 | **Stability AI Community License** | ⚠️ 年營收 < $1M 免費、需向 Stability 註冊；≥ $1M 需 Enterprise；違約可撤銷 |
| turbo_vae（蒸餾 VAE decoder） | Sand.ai | 隨 repo（Apache-2.0） | ✅；訓練來源未說明，列觀察 |

社群工程（Apache-2.0 衍生，非官方）：`colinb83/MAGI-2-preview-NVFP4` 與
`Colnb83/MAGI-2-preview-lowmem`，可在 1 張 96 GB（RTX PRO 6000）或 2 張 96 GB
上推論；作者實測 2×96 GB FP8 約 32 分（540p）／42 分（1080p）一支，NVFP4 有可見
量化誤差且無正式品質評測。僅供降本參考，商用前需自己跑品質比對。

## 2. 商用路線選項

### A. 直接服務 Preview（不訓練）

- 做法：官方推論碼 + 8×Hopper（H100/H200）或社群 FP8 版 2×RTX PRO 6000。
- RunPod 今日報價（secure）：H100 SXM $4.39/卡時 → 8 卡約 $35/時；H200 $5.29 →
  8 卡約 $42/時；RTX PRO 6000 $2.69 → 2 卡約 $5.4/時。
- 每支 10 秒成本粗估：2×PRO 6000 FP8 約 42 分 → **約 $3.8/支**；8×H100 的每支
  秒數官方沒公布，**須試跑實測**（估 $3–6/支，未驗證）。對照：Wan 2.2 TI2V-5B
  單張 4090/A40 等級即可，便宜一個數量級。
- 優點：最快能上線、有原生音訊、與我們共用 Wan2.2 VAE。
- 缺點：品質在榜中段、固定 10 秒、每支成本高。

### B. LoRA／部分微調（推薦作為第二階段）

- 沒有官方訓練碼，要自己寫：凍結 MoE experts，只對 attention／dense 層與
  router 外的投影掛 LoRA（社群 ComfyUI LoRA loader 也只套 non-expert 權重）。
  可沿用 PR #18 已寫好的 Muon、vectorised MoE、grad checkpoint 經驗。
- 算力：bf16 權重 228 GB，8×H100（640 GB）用 FSDP/expert parallel 才放得下權重
  ＋activation。試訓 10–20 小時 ≈ **$350–850**；正式 LoRA 依資料量另估。
- 資料：只能用已核驗授權的資料（目前僅 CC0／公有領域 lane，其餘等 PR #20
  verifier 合併）。**不得**用 480B 旗艦、MiniMax H3、LTX-2.x 等輸出。

### C. 全參微調／續訓

- 多節點 H100、數千 GPU 小時，至少上萬美元，且無訓練碼與 router 負載平衡設定。
  **不建議**，除非 A/B 證明值得且有外部資金。

### D. 等 480B 旗艦

- 只有在 Sand.ai 以 Apache／MIT 釋出權重時才重評；在那之前不碰權重、輸出不進
  訓練集。持續列 watchlist。

## 3. 建議路線圖

| 階段 | 內容 | GPU 費用 | 需要 Tony 做的事 |
|---|---|---|---|
| 0（CPU） | 讀官方推論碼；寫 RunPod 推論腳本（自刪 pod、結果回傳 trinity）；把 Wan 2.2 的 50 支 M1 prompt 轉成 MAGI-2 格式；決定 Stable Audio Community License 註冊 | $0 | 決定是否向 Stability 註冊 |
| 1 推論試跑 | 8×H100 約 2 小時：下載 307 GB 到 network volume、跑 10–20 支，量每支秒數／峰值記憶體，和 Wan 2.2 同 prompt 盲比 | 約 $70 ＋ volume 約 $30/月 | 在 thread 打字核准 |
| 2 LoRA 試訓 | 寫 LoRA 訓練碼（CPU 先測）→ 8×H100 10–20 小時，CC0 資料 | 約 $350–850 | 在 thread 打字核准 |
| 3 商用決策 | 依品質／每支成本決定：上線 A、繼續 B、或只留 Wan 2.2 | 依決定 | 決定 |

## 3.1 階段 1 執行手冊（Tony 2026-12-20 選定「先做推論試跑」）

腳本：`scripts/runpod_magi2_probe.sh`（CPU dry run 已過：
`MAGI2_PROBE_DRY_RUN=1 MAGI2_SRC=<MAGI-2-preview clone> bash scripts/runpod_magi2_probe.sh /tmp/ws 10`）。

**Pod 規格**

| 項目 | 設定 |
|---|---|
| GPU | 8× H100 SXM 80GB，secure（$4.39/卡時 → $35.12/時）；缺貨時 8× H200（$42.32/時） |
| Image | `sandai/magi-2-preview:2712106`（官方，只含相依套件；腳本自行 clone 程式碼，鎖 commit `f68a0f9`） |
| 磁碟 | pod volume 400 GB 掛 `/workspace`（跟 pod 一起刪，不留月費）；container disk 50 GB |
| Port | 8000/http（腳本用 `python -m http.server` 提供 `pub/`） |
| 啟動指令 | `bash -c "cd /workspace && git clone https://github.com/tonythetiger168/theama.git && bash theama/scripts/runpod_magi2_probe.sh /workspace 10"`（需要時改成 PR 分支） |

**內容**：1 支 Sand.ai 官方 I2V 範例＋1 支官方強化版 T2V（最佳情況參考），接著
`eval/t2v_v1.jsonl` 前 10 支原始 prompt（和 Wan 2.2 M1 50 支是同一批，可直接盲比
trinity 上 `results/runpod/m1-eval-50`）。全部 1080p、10 秒、seed 42。

**費用上限**：腳本從開始算 120 分鐘內一定結束生成（`MAGI2_MAX_WALL_MIN`），
封包後在 8000 port 等 20 分鐘讓 trinity 下載，再用 RunPod 注入的 pod 專屬
`RUNPOD_API_KEY` 自刪。最壞約 140 分鐘：H100 ≈ **$82**，H200 ≈ **$99**。
trinity 下載驗證完成就應立即刪 pod（不等寬限期），並以 get/list 確認已刪除。
封包失敗時 pod 會保留並印 ERROR，trinity 須手動取證後刪除。

**產出**：`magi2_out/{clips/*.mp4, magi2_probe_report.json, runpod_environment.json,
samples.json, sample_index.json, logs/}`；報告含每支秒數（第一支含載入）、穩態
秒數／支、各卡峰值記憶體、是否有音軌。成功標記 `MAGI2_PROBE_OK`。

**注意**：原始短 prompt 沒做 prompt enhancement（官方 PE 需要外部 LLM API，本次
不呼叫），MAGI-2 會吃虧；官方範例那兩支才代表它的上限。輸出只做評估，不進訓練。

## 4. 授權風險清單

1. **Stable Audio Open VAE（最大風險）**：Community License 非開源授權；年營收
   ≥ $1M 須買 Enterprise、商用須註冊、違約可被撤銷。替代方案是把音訊路徑換成
   DAC（MIT）或自訓 audio VAE，但 transformer 是在 SAO latent 上訓練的，換掉等於
   重訓音訊輸入／輸出層，屬於階段 2 之後的工作。
2. **Apache-2.0 義務**：再散布權重或衍生物時附 LICENSE 與 NOTICE、標示修改；
   Apache-2.0 含專利授權，已釋出的 Preview 授權不可撤回，Sand.ai 只能改未來版本。
3. **480B 旗艦**：無授權，不碰權重、輸出不進訓練、不做蒸餾教師。
4. **訓練資料**：沿用專案紅線，真資料只走已核驗授權 lane。
5. **品質／商譽**：Preview 在 AA 榜中段，商用前需人工審片與安全過濾（沿用
   PR #21 的 nsfw／minor_present 兩道過濾）。

## 5. 其他可商用的開源影音模型（授權以 2026-12-20 查核為準）

| 模型 | 規模 | 音訊 | 授權 | 商用判斷 |
|---|---|---|---|---|
| **Wan 2.2** A14B／TI2V-5B（Alibaba） | 27B MoE／5B | 無（我們自加 DAC＋bridge） | Apache-2.0 | ✅ **現行主幹**，全棧乾淨 |
| **MAGI-2 Preview**（Sand.ai） | 114B MoE | 有 | Apache-2.0（音訊 VAE 例外，見上） | 🟡 有條件可商用 |
| **MAGI-1**（Sand.ai） | 24B／4.5B | 無 | Apache-2.0 | ✅ 自回歸長影片參考 |
| **LongCat-Video**（Meituan） | 13.6B | 無 | MIT | ✅ 長影片 |
| **LongCat-Video-Avatar 1.6** | 基於 13.6B | 吃音訊輸入（對嘴），不生音訊 | MIT | ✅ avatar |
| **LingBot-Video**（Robbyant） | 30B-A3B MoE／1.3B | 無 | Apache-2.0 | ✅ embodied 向 |
| **Mochi 1**（Genmo） | 10B | 無 | Apache-2.0 | ✅ 品質已落後 |
| **CogVideoX 2B** | 2B | 無 | Apache-2.0 | ✅（5B 版為 CogVideoX License，需另核） |
| **Kandinsky 6.0 Video**（Kandinsky Lab） | 29B Pro／3B Lite | 有（44 kHz） | 本體 MIT | 🟡 本體乾淨，但基礎生成器用 **Hunyuan VAE**（Tencent Community License，排除歐盟／英國／南韓）、音訊用 **MMAudio autoencoder**（MMAudio 權重標 CC-BY-NC-4.0，需逐字核對 VAE 部分）；商用前要先核清或替換 |
| LTX-2.x／2.5（Lightricks） | 22B | 有 | LTX-2 Community License | ⚠️ 年營收 < $1,000 萬美元免費；**禁止為商用訓練競爭模型**，與 Theama 定位衝突 → 不用 |
| MiniMax H3 | 33B | 有 | H3 Community License | ❌ 排除美／歐／英／韓、$20M 上限、禁止用輸出改進他模型 → 專案紅線 |
| HunyuanVideo 1.5（Tencent） | 8.3B | 無 | Tencent Community License | ❌ 排除歐盟／英國／南韓 |
| Stable Video Diffusion | — | 無 | Stability Community License | ⚠️ 同 SAO 條件 |

### 5.1 Artificial Analysis（AA）影片榜對照（2026-12-20 讀取，AA-Video v2.1，含音訊）

| 模型 | 開源 | 可商用 | AA T2V（含音訊） | AA I2V（含音訊） |
|---|---|---|---|---|
| MiniMax H3（768p） | 開權重 | ❌ 紅線 | #7（1161），開權重第 1 | #11（1133），開權重第 1 |
| Hyperflow H3／Pika H3 Flex | 開權重（H3 衍生） | ❌ 繼承 H3 授權 | #8（1156）／#21（1119） | #16（1119）／#19（1112） |
| **MAGI-2 Preview** | Apache-2.0（AA 未標開權重） | 🟡 | **#28（1034）** | **#36（967）** |
| LTX-2.5 Pro／Fast | 開權重 | ⚠️ 禁訓競爭模型 | #38–39（931–932） | #42–43（913–914） |
| LTX-2.3 | 開權重 | ⚠️ | #42–43（826–877） | #45–46（828–837） |
| MAGI-2 旗艦（480B） | ❌ 只有 API | ❌ | #11（1149） | #5（1156） |
| HiDream-O1-Video-1.1 | 查無可下載權重（API） | — | — | #14（1125） |

AA v2.1 榜**沒有收** Wan 2.2、Kandinsky 6.0、LongCat、Mochi 等（舊版 v1 榜
2025-08 時 Wan 2.2 A14B 曾是開源第一）。所以在 AA 現行榜上，**完全可商用＋有排名
的開源影音模型只有 MAGI-2 Preview**，而且只在中段；排名較高的開權重模型（H3
系、LTX）授權都不能用。要比 Wan 2.2 與 MAGI-2 Preview 的品質，得用我們自己的
50 支 prompt 盲比（路線圖階段 1）。

重點：**目前沒有「全棧乾淨授權、又原生生成音訊」的開源模型。** MAGI-2 Preview
（卡在音訊 VAE）與 Kandinsky 6.0（卡在 Hunyuan VAE／MMAudio）最接近；這正是
Theama 用 Wan 2.2＋DAC（MIT）自建音訊分支的理由。

## 6. 可商用的開源文生圖模型（2026-12-20 追加，Tony 要求）

| 模型 | 規模 | 授權 | 商用判斷 |
|---|---|---|---|
| **Qwen-Image／Qwen-Image-2512、Edit-2511**（Alibaba） | 20B | Apache-2.0 | ✅ 乾淨授權品質擔當，多語文字渲染強（專案既定 T2I 底座） |
| **Z-Image Turbo／base**（Alibaba Tongyi） | 6B | Apache-2.0 | ✅ 快、16 GB 可跑、LoRA 生態多 |
| **FLUX.1 [schnell]**（BFL） | 12B | Apache-2.0 | ✅ 4 步快速版 |
| **FLUX.2 [klein] 4B**（BFL） | 4B | Apache-2.0 | ✅ 生成＋編輯一體 |
| **HiDream-I1**／**HiDream-O1-Image** | 17B／8B | MIT | ✅ 本體乾淨；I1 的文字編碼器含 Llama 3.1 8B（Llama Community License，月活 > 7 億才受限），需一併附授權 |
| **GLM-Image**（Z.ai） | 9B＋7B | MIT | ✅ 雙語文字 |
| **LongCat-Image／MOSS-Image／ERNIE-Image** | 5–8B | Apache-2.0 | ✅ 備選 |
| SD 3.5（Stability） | 2.5–8B | Stability Community License | ⚠️ 年營收 < $1M 免費、需註冊；以上買 Enterprise |
| FLUX.1 [dev]／FLUX.2 [dev] | 12B／32B | FLUX [dev] Non-Commercial License | ❌ 模型本身不能商用（要另買 BFL 商用授權）；輸出可商用，但**禁止用輸出訓練競爭模型** |
| FLUX 3 Image Klein | 5.6B | FLUX Kommunity（< $5M、輸出限定） | ⚠️ 不當底座 |
| Qwen-Image 2.1／2.1-Turbo | 7B＋8B | Qwen Research License | ❌ 非商用 |
| HunyuanImage（Tencent） | — | Tencent Community License | ❌ 排除歐盟／英國／南韓 |


AA 文生圖開權重榜（2026-12-20 讀取）對照：可商用的 HiDream-O1-Image **#16（979）**、
Z-Image Turbo **#19（935）**、Qwen Image（初版，Apache）**#21（911）**、FLUX.2 [klein] 4B
**#22（835）**、FLUX.1 [schnell] **#24（743）**。排在它們前面的 Ming-Image（InclusionAI）、
H3-Image、Qwen-Image-2.1、FLUX 3 Klein、Fibo 2.0、Ideogram 4.0、FLUX.2 [dev]、NVIDIA
Cosmos3 等，本次未逐一核授權或已知不可商用（H3、Qwen 2.1、FLUX dev），需要時再查。
Qwen-Image-2512 未上 AA 榜。

**Midjourney（MJ）：不是開源，沒有權重可下載或自架**，只能透過其網站／Discord
訂閱使用。條款上：付費用戶擁有輸出（年營收 > $100 萬美元的公司須訂 Pro／Mega
才擁有），但禁止用其服務開發競爭產品、禁止自動化存取，預設輸出公開可被他人
remix，且 Midjourney 對你的輸入與輸出保有廣泛授權。所以 MJ 可以當「設計師手動
出圖的商用工具」，**不能**當 Theama 的主幹，**輸出也不進 Theama 訓練資料**（比照
閉源 API 紅線）。

## 7. AA 語音（TTS）開權重榜：哪些可商用（2026-12-20 讀取）

| AA 名次（Elo） | 模型 | 授權 | 商用判斷 |
|---|---|---|---|
| #1（1280） | Fish Audio Drama 3（35B MoE） | Fish Audio Community License v1.0 | ⚠️ 年營收 < $50 萬美元免費；禁止轉售成 TTS API；需 48 GB+ GPU |
| #2–3（1241） | Fish Audio Drama 3 Preview | 同上 | ⚠️ |
| #2–3（1232） | Breeze TTS 2（BreezeBlue，3B） | 權重 research／non-commercial（程式碼 Apache） | ❌ 商用只能用其 API |
| #4（1174） | **Ming-3.0-tts**（Ant／InclusionAI，0.5B） | MIT | ✅ **可商用中最高分** |
| #5–8（1105） | **Phonon 31M（英文）**（Gradium） | Apache-2.0 | ✅ 裝置端、極小 |
| #5–8（1100） | Fish Audio S2 Pro | Fish Audio Research License | ❌ 商用需另簽 |
| #5–8（1098） | **Step Audio EditX**（StepFun） | Apache-2.0 | ✅ 可做語氣／情緒編輯 |
| #5–8（1096） | Voxtral TTS（Mistral 4B） | CC BY-NC 4.0（隨參考聲音繼承） | ❌ |
| #9–10（1061） | **Magpie-Multilingual 357M**（NVIDIA） | NVIDIA Open Model License | ✅ 官方標「ready for commercial use」，含中文 |
| #9–10（1060） | **Kokoro 82M v1.0** | Apache-2.0 | ✅ |
| #11–12（1047） | **Maya1** | Apache-2.0 | ✅ |
| #9–13（1043） | OpenAudio S1 Mini | CC BY-NC-SA 4.0（據知） | ❌ |
| #13–14（1030） | Higgs Audio V3 TTS（Boson） | Research & Non-Commercial（創作者變現例外，需標示） | ❌ 產品／API 需另簽 |
| #13–14（1021） | Chatterbox（Resemble） | MIT（據知；已停止維護） | ✅ 但無人維護 |
| #15（1000） | **Zonos-v0.1** | Apache-2.0 | ✅ |
| #16–17（957／955） | VibeVoice 1.5B／OpenVoice v2 | MIT（據知）；VibeVoice 微軟不建議商用 | 🟡 |
| #18（914） | XTTS v2（Coqui） | Coqui Public Model License | ❌ 非商用 |
| #19–20 | StyleTTS 2／MetaVoice v1 | MIT／Apache-2.0（據知） | ✅ 品質已落後 |

榜外但常見：CosyVoice 3（Apache-2.0，✅，中文強）、F5-TTS（權重 CC BY-NC，❌）、
Orpheus（Apache 標示但基於 Llama 3.2，需一併遵守 Llama 授權）。

建議：Theama 若要加 TTS／旁白，首選 **Ming-3.0-tts（MIT）**，中文備選
**CosyVoice 3**、**Magpie-Multilingual**；營收 < $50 萬美元期間 Fish Audio Drama 3
可用但要留意門檻與「不得轉售 API」條款。「據知」者使用前需逐字核對 LICENSE。
注意聲音複製一律需本人同意（沿用專案安全規範）。

## 來源（2026-12-20 讀取）

- https://huggingface.co/sand-ai/MAGI-2-preview 、 https://github.com/SandAI-org/MAGI-2-preview （官方）
- https://magi-2.run/magi-2-updates （第三方時間線，最後更新 2026-11-29）
- https://pandaily.com/sand-ai-full-magi-2-video-model-open-weights-planned/ （2026-11-25，旗艦權重「forthcoming」）
- https://huggingface.co/colinb83/MAGI-2-preview-NVFP4 、 https://github.com/Colnb83/MAGI-2-preview-lowmem （社群）
- https://huggingface.co/qwen/Qwen3.5-27B 、 https://huggingface.co/stabilityai/stable-audio-open-1.0 、 https://stability.ai/license
- https://ltx.io/model/license
- https://arxiv.org/pdf/2610.05608 （Kandinsky 6.0 Video 技術報告）
- https://huggingface.co/AEmotionStudio/mmaudio-models （MMAudio 權重 CC-BY-NC-4.0 標示，第三方鏡像）
- https://www.thundercompute.com/blog/best-open-source-ai-video-generation-models （第三方彙整，2026-11-25 更新）
- https://bfl.ai/legal/non-commercial-license-terms （FLUX [dev] Non-Commercial License v2.0）
- https://docs.midjourney.com/docs/terms-of-service （Midjourney 條款）
- `docs/landscape-2026-11.md` T2I 表（11 月逐一核對的授權）
- https://artificialanalysis.ai/video/leaderboard/text-to-video 、 https://artificialanalysis.ai/video/leaderboard/image-to-video （AA-Video v2.1）
- https://artificialanalysis.ai/image/leaderboard/text-to-image/open-weights
- https://artificialanalysis.ai/text-to-speech/leaderboard/open-weights
- https://www.thundercompute.com/blog/best-open-source-text-to-speech-models （TTS 授權彙整，2026-12-10）
- https://alphasignal.ai/news/fish-audio-s-drama-3-tops-open-weight-voice-rankings-at-15-per-million 、 https://huggingface.co/fishaudio/s2-pro/blob/main/LICENSE.md
- https://www.orcarouter.ai/blog/breeze-tts-2-tops-open-weights-speech-arena 、 https://huggingface.co/mistralai/Voxtral-4B-TTS-2603 、 https://huggingface.co/bosonai/higgs-audio-v3-tts-4b 、 https://huggingface.co/nvidia/magpie_tts_multilingual_357m
- https://www.marktechpost.com/2026/10/22/gradium-phonon-31m-on-device-tts/
- RunPod GPU 報價：RunPod API `gpuTypes`（2026-12-20 查詢）
