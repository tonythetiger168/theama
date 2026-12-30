# Theama-MAGI：依 MAGI-2 設計自研的單流 A/V MoE 模型（2026-12-10）

請求：Tony 2026-12-10「依magi-2論文自研模型」。

定位：**並行研究線**。Wan 2.2 + Audio DiT 仍是產品骨幹（2026-11-28 決策，PR #8）；
Theama-MAGI 是從零訓練的自研模型，先在小規模驗證架構與訓練管線，之後用數據決定是否擴大或取代。
若 Tony 改選「全面改用自研骨幹」，本文件的「規模與成本」一節是重排路線圖的起點。

## 資料來源

MAGI-2 **沒有正式論文**。可用的公開資料只有：

1. Sand.ai 技術部落格〈MAGI-2 Preview: Scaling Video Generation Models Efficiently〉
   （<https://sand.ai/blog/magi-2-preview>，2026-08）：架構、訓練系統、資料管線。
2. MAGI-2 Preview 推論碼（`SandAI-org/MAGI-2-preview`，Apache-2.0）：座標與 QK-norm 的讀碼結果已記在
   [`magi-2-av-alignment.md`](magi-2-av-alignment.md)。
3. 前作 MAGI-1 論文（arXiv 2505.13211）：chunk 式自回歸擴散，本輪**未**採用（見「未實作」）。

4. Sand.ai 部落格〈MAGI-2〉正式版（<https://sand.ai/blog/magi-2#architecture>，2026-11-24），
   見下方「MAGI-2 正式版對照（2026-12-17）」。

全部為 clean-room 重寫，沒有複製 MAGI-2 程式碼，也沒有下載 MAGI-2 權重。

## 對照表：MAGI-2 部落格 vs. Theama-MAGI

| 項目 | MAGI-2（部落格） | Theama-MAGI（本 PR） |
|---|---|---|
| 主幹 | 單流 Transformer，文字/影像/音訊一條序列，只用 self-attention | 同（`model/theama_magi.py`） |
| 層數 | 40 層，頭尾 4 層 dense、中間 36 層 MoE | `dense_boundary` 每端 N 層 dense，其餘 MoE |
| MoE | `W_in` 切成 12 個 routing head × 256 維；每 head 256 專家選 Top-6；專家 FFN 256→1280→256 SwiGLU7；`W_out` 合併 | `model/magi_moe.py` `MultiHeadMoE`，同結構，尺寸可設定 |
| 負載平衡 | 無輔助 loss，每 head 獨立的 expert bias | 同；bias 只影響選擇、不影響 gate 值；每步 sign 更新 |
| Routing 精度 | FP32 | 同 |
| 優化器 | MagiMuon：矩陣用 Muon（逐矩陣正交化，router 依 head 分組，專家權重依 head×expert 展平）；adapter、mHC、attention sink、gate 用 Adam | `train/muon.py` `MuonAdamW`：同樣的分流規則，批次 Newton-Schulz |
| 位置 | 每 token 帶座標；影像 t=j、音訊頭尾對齊、文字在負時間 | 同（3 軸 RoPE，接受小數與負數座標） |
| QK-norm | 每模態一組 | 同（`ModalityRMSNorm`） |
| 擴散時間 | 每 token 各自的 t | 同；乾淨條件 token 的 t=0，一個模型同時學 T2VA/I2VA/V2A/A2V |
| CFG | video 5.0、audio 7.0 分開 | `sample_euler` 預設 5.0/7.0 分開 |
| VAE | Wan2.2 TI2V-5B VAE | 同（Apache-2.0，沿用既有 latent cache） |
| 音訊 latent | Stable Audio Open VAE | **DAC 44.1k**（MIT；Stable Audio 授權未核，不用） |
| 文字編碼器 | Qwen3.5-27B | **umT5**（Wan2.2 repo 內，Apache-2.0；沿用既有 text cache） |
| 資料 | 「少過濾、多標註」：保留字幕、多鏡頭、複雜聲音，精細多模態標註 | 已有 P0 down-weighting（PR #16）與 CPU 標註器，方向一致 |

### 部落格沒寫、我們自己決定的部分

- router 分數的非線性用 sigmoid，選中的 gate 每 head 重新正規化到總和 1（DeepSeek-V3 慣例）。
- 「SwiGLU7」解讀為 activation clamp 在 ±7 的 SwiGLU（`swiglu_limit: 7.0`，可設 `null` 關閉）。
- 時間條件用 adaLN：全域 time MLP 產生每 token 的 6 組 shift/scale/gate，每層再加一組可學偏移（Wan 作法）。
- attention 用標準 SDPA 加文字 padding mask；head dim 須為 8 的倍數（t:h:w = 1/2:1/4:1/4）。
- Muon 更新量乘 `0.2·sqrt(max(a,b))`，讓它的 RMS 對齊 AdamW，兩者共用一個學習率。

## 規模與成本

`param_report()` 實算（meta device，不佔記憶體）：

| 設定 | 總參數 | 每 token 啟用 | 用途 |
|---|---|---|---|
| MAGI-2 參考尺寸（測試用） | 111.5B | 5.3B | 驗證結構：部落格公布 114B／6B；差距可能來自部落格沒公開的 attention 與 adapter 細節 |
| `configs/theama_magi_s.yaml` | 1.80B | 0.29B | 單張 A40 48GB 訓練（fp32 權重＋梯度＋動量約 22GB，未含 activation） |
| `configs/theama_magi_xs.yaml` | 0.24B | 0.05B | RTX 4090 除錯，先打通資料路徑 |

實話：從零訓練的 1.8B 模型，畫質不會接近 Wan 2.2 或 MAGI-2。它的價值是（1）驗證單流 A/V
架構在我們的資料上能不能學到同步，（2）累積自研訓練管線，（3）之後擴大時有數據可依。
要達到可用畫質，粗估需要百萬級授權乾淨片段與數千 GPU 小時；這是 Tony 要拍板的預算問題。

## MAGI-2 正式版對照（2026-12-17）

請求：Tony 2026-12-17「做一個像 https://sand.ai/blog/magi-2/#architecture」。

正式版部落格公開的架構重點與本 repo 的對應：

| MAGI-2 正式版（部落格） | Theama-MAGI |
|---|---|
| 480B 總參數、約 28B 啟用 | S 1.8B／0.29B，XS 0.24B／0.05B（研究規模，見「規模與成本」） |
| **Multi-Head Latent MoE**：token 先投影並切成多個 head，每個 head 有自己的 router 與專家池，路由只在 head 內；比 LatentMoE 快約 22%，8 head 版本 val loss 低於標準 MoE | 已有：`MultiHeadMoE`（`w_in` 切 head → 每 head 獨立 router／專家 → `w_out` 合併），單卡不需要 head parallel |
| 數千個窄專家（MagiMoE） | 結構相同，專家數是設定值（S 64、XS 32），規模放大時調 `moe_experts`／`moe_hidden` |
| MagiMuon | 已有：`MuonAdamW` |
| **每次最多 20 張參考圖** | **本次新增**：`refs (B,R,C,H,W)` + `ref_mask`，`max_refs: 20`。參考圖是乾淨 latent（t = 0），自己的模態 id 與 QK-norm scale，RoPE 時間放在文字前每張一格，空間沿用置中格點；被遮罩的參考圖對輸出完全無影響；訓練用 `ref_dropout` 讓同一模型有無參考圖都能用 |
| **latent 時空超解析器**到 1080p／25fps，並重新注入參考圖 | **本次新增**：`lowres_cond: true` 的同骨幹模型（`configs/theama_magi_upscaler_xs.yaml`）。低解析 latent 三線性放大後經零初始化的 `lowres_in` 加到影像 token（初始化時與 base 模型輸出完全相同）；參考圖照樣在同一序列裡；音訊當乾淨條件不算 loss。訓練時以 `upscale_factor`（預設時間 2、空間 2）把乾淨 latent 降採樣並加 `lowres_noise` 當條件；`sample_euler(..., lowres=, audio_cond=)` 可把 base 的結果接著放大 |
| 30 秒影片、約 4T token 預訓練、AA Elo 1150.3 | 未做：需要真資料訓練（目前封鎖）與 M3 延伸 |

部落格**沒寫**的：層數、維度、attention／位置編碼／正規化細節、VAE、文字編碼器、chunk 自回歸設計（官方說技術報告之後發），以及超解析器的倍率與條件注入方式。上表「本次新增」的做法都是我們的假設，技術報告出來後再對齊。

## 程式位置

- `src/theama/model/magi_moe.py`：`MultiHeadMoE`（含 dense oracle 供測試）、`SwiGLUFFN`。
- `src/theama/model/theama_magi.py`：`TheamaMagi`、`TheamaMagiConfig`、`build_coords`、`rope_3axis`。
- `src/theama/train/muon.py`：`MuonAdamW`、`newton_schulz`、`split_param_groups`。
- `src/theama/train/train_theama_magi.py`：`TheamaMagiTrainer`（多任務、CFG dropout、遮罩 loss、
  MoE bias 更新、bf16 autocast）、`sample_euler`（分模態 CFG）。
- `scripts/train_theama_magi.py`：`--smoke`（印 `THEAMA_MAGI_SMOKE_OK`）、`--synthetic`（真實尺寸的
  記憶體/速度探針）、真資料模式（吃既有 `--av-cache`／`--text-cache`）。
- `tests/test_theama_magi.py`：45 項（2026-12-17 新增 8 項：參考圖座標、遮罩、上限、訓練、超解析器零初始化等價、超解析器訓練、串接取樣、設定檔）。
- `configs/theama_magi_upscaler_xs.yaml`：XS 尺寸的 latent 時空超解析器。
- **真資料訓練目前封鎖**：`--av-cache`／`--text-cache` 模式一律拒絕，在讀 cache 與建模型之前就退出（PR #18 審查）。曾試過「核可檔＋SHA-256」的完整性閘門，但審查指出它會接受空檔、否決或未綁定素材的核可，所以移除。完整 training-rights verifier（獨立核可、逐素材 hash／用途比對、immutable cache；PR #12 留言中的 v2 候選）進 main 後，再接到 `_real()` 並加上合格授權的正向測試。

## 已驗證（CPU）

- MoE 稀疏路徑與 dense oracle 數值一致；梯度到得了 router 與專家。
- aux-free bias 往平衡方向移動；訓練時會記錄負載。
- 文字 padding 不影響輸出；**打亂影像幀順序會改變音訊輸出**（舊 bridge 在 PR #9 之前做不到）。
- v2a 任務不對影像算 loss、a2v 不對音訊算 loss；同一 batch 可過擬合；checkpoint 可續跑。
- XS 設定在 CPU 跑完 3 步合成資料（約 80 秒）。

## GPU 探針（2026-12-10，A40，約 $0.12）

Tony 同意後在 trinity 透過 RunPod 跑（pod `0pl4lkc66j8jtq`，A40 46GB，CA-MTL-1，已刪除）。程式版本 `8877822`。
結果在 trinity `C:\Users\chien\aios\theama\results\runpod\magi-s-probe\`。

| 項目 | 值 |
|---|---|
| 標記 | `THEAMA_MAGI_SMOKE_OK`、`THEAMA_MAGI_SYNTHETIC_OK`，exit 0，無 OOM |
| 設定 | S（1.80B／啟用 287M），bf16 autocast，batch 1，9×30×52 latent（3,510 影像 token）＋172 音訊＋64 文字 |
| 顯存峰值 | **41.64 GiB**（A40 可用約 44.9，只剩約 3 GiB） |
| 速度 | 20 步 643 秒，**約 32 秒/步**（含暖機） |
| MoE 負載 | max/mean 1.51，無死專家 |

判讀：記憶體塞得下，但速度太慢。原因是 MoE 用 Python 迴圈逐一跑 8×64=512 個專家，每層每步數百次小 matmul 與 `index_put`。
**之後的修正（本 PR）**：專家計算改成補零到最大群組後一次 batched matmul；CPU 上同尺寸 MoE 單層（2,000 token，前向＋反向）從 44.7 秒降到 1.46 秒。
補零緩衝會增加 activation 記憶體，所以 XS／S 設定預設開 `grad_checkpoint`（反向時重算每個 block）。

### 第二次探針（2026-12-10 21:33 UTC，A40，約 $0.03）

pod `mvu4ampgf1i8qz`（已刪除），commit `e182b7b`，同樣的指令與 seed。結果在 trinity `...\results\runpod\magi-s-probe2\`。

| 項目 | 第一次（迴圈 MoE） | 第二次（向量化＋grad checkpoint） |
|---|---|---|
| 顯存峰值 | 41.64 GiB | **22.60 GiB** |
| 每步 | 約 32.1 秒 | **2.20 秒**（穩定，2–20 步；第一步含暖機約 21 秒） |
| 第 20 步 loss／grad norm | 1.888／0.246 | 1.888／0.246（一致） |
| MoE max/mean | 1.51 | 1.51，無死專家 |

對照組（關 `grad_checkpoint`）第 2 步 OOM（已佔 43.61 GiB，出錯在 MoE 補零 buffer），所以這個尺寸在 A40 上必須開 checkpointing。
換算：約 3.7k token/步、2.2 秒，單卡一天約 39k 步（batch 1）。

品質與同步仍沒有任何數據（只跑過隨機 latent）。

## CC0／公有領域訓練通道（2026-12-18）

Tony 2026-12-18：「先拿免費的來用，來 training 一下」，並在決策卡上選了「開 CC0／公有領域專用通道」。

- 其他真資料**照樣封鎖**，要等 PR #20 的完整 training-rights verifier 合進 main。唯一的例外是這條通道。
- 來源只收 Wikimedia Commons 和 Internet Archive。授權必須是來源 metadata 自己寫的 CC0-1.0、PDM-1.0，或 Commons 的 `pd`。只要 Commons 有任何 `Restrictions`（肖像權、商標等）、標了 `NonFree`、或授權代碼和 URL 互相矛盾，一律跳過。Pexels／Pixabay 的條款禁止 AI 訓練，不收（見 PR #23）。
- 下載時，每個檔案的 SHA-1 和大小都要跟來源公布的值一致。manifest 每列記錄 `rights_lane: public-domain-v1`、`license`、`license_evidence`（原始 metadata）、`sha1`、來源頁面與作者。
- 訓練前（`scripts/train_theama_magi.py --public-domain-manifest`）會重新做三件事，任一列不合格就整份拒絕，而且在讀 cache、建模型之前就退出：從原始 evidence 重算授權、重新 hash 每個檔案、確認 AV cache 裡每一筆已編碼的列都指向驗證過的檔案。通過後會寫出 `rights_audit.json`。
- 還沒涵蓋：來源本身標錯授權的情況；cache 只綁到原始檔，沒有證明 latent 張量就是從那些檔案編出來的（還沒有 immutable cache 簽章）。
- 字幕目前是用標題和描述當暫代，正式訓練前建議先跑標註器。

流程（下載需要能連 commons.wikimedia.org／archive.org 的機器，例如 pod 或 trinity；這個雲端環境連不到）：

```bash
python scripts/build_public_domain_manifest.py search --source commons --query "nature" --limit 200 --out data/pd/candidates.jsonl
python scripts/build_public_domain_manifest.py search --source ia --limit 200 --out data/pd/candidates.jsonl --append
python scripts/build_public_domain_manifest.py download --candidates data/pd/candidates.jsonl --media data/pd/media --manifest data/pd/manifest.jsonl
python scripts/encode_av_latents.py --manifest data/pd/manifest.jsonl --out data/pd/av --model ti2v-5b --codec dac_44k   # GPU
python scripts/encode_texts.py ...  # 文字 cache，參數同 P1b
python scripts/train_theama_magi.py --config configs/theama_magi_xs.yaml --av-cache data/pd/av --text-cache data/pd/text \
    --public-domain-manifest data/pd/manifest.jsonl --dtype bf16 --steps 2000 --out runs/magi_xs_pd
```

### 第一次實跑（2026-12-19，A40 ×2，約 $0.68，pod `evj2m3kmla1m7l`／`be8q7hij42hcqd` 皆已刪除）

- 候選 185 段，下載 31 段，全部通過授權和 hash 驗證（CC0 14、PDM 17；Commons 2、IA 29）。
- 實際只訓練到 2 段：22 段太長（解碼會整部讀進記憶體，第一台 pod 因此 OOM），1 段沒有音軌，另外 6 段是因為編碼和訓練用了不同的清單（列是按位置對齊的）。
- XS 2,000 步：每步 0.66 秒、6.53 GiB，loss 1.62 → 0.89。只有 2 段，等於背答案，只能證明管線跑得通。
- IA 有兩段明顯標錯授權（EA 的 Madden NFL 遊戲畫面、MTV 節目），都沒被訓練到。
- 結果存在 trinity 的 `theama\results\runpod\magi-xs-pd\`。checkpoint 和片段留在 volume 上（`/workspace/runs/magi_xs_pd`、`/workspace/pd_data`）。

### 之後的修正（Tony 選「先修程式，再用更多片段重跑」）

- `decode_video`／`decode_audio` 加了 `start`，搭配 `clip_window()` 只解碼置中的那幾秒，記憶體有上限。同時修掉一個舊 bug：以前長片的影像取中段、音訊取開頭，A/V 對不上。
- `encode_texts.py`：離線模式下 AutoTokenizer 失敗時，改用 `T5TokenizerFast`。
- 遇到 HTTP 429／5xx 和 MediaWiki `ratelimited`／`maxlag` 會退避重試（有 Retry-After 就照它的秒數）。重試用完後直接報錯，不會再把錯誤當成「0 筆結果」。401／403 不重試。
- IA 收緊：排除社群上傳區（`opensource_movies` 等，上傳者自填授權）和沒有 collection 的項目。標題、作者、主題命中商業關鍵字（MTV、NFL、遊戲、預告片、影集集數等）的，兩個來源都排除。這是啟發式規則，只能擋掉明顯的錯誤。verify 也會重新檢查這些條件。
- 訓練端：如果 cache 和 `--public-domain-manifest` 的字幕對不上，就直接拒絕，避免只訓練到一小部分。

很多 Commons 影片沒有音軌，編碼時會失敗並被跳過；資料量也偏小、多為標清。這條通道是用來驗證管線，不是用來做出好畫質。

### 第二次實跑（2026-12-30，A40，約 $1.33，pod `1dtoxg2jg0okil`／`lohh6ymvjdxdx3` 皆已刪除）

commit `b4cedd6`。結果在 trinity `theama\results\runpod\magi-xs-pd2\`（run-summary.md、manifest、log、rights audit；沒有存媒體、latent 和 checkpoint）。checkpoint 在 volume `/workspace/runs/magi_xs_pd2/ckpt_latest.pt`。

- 候選：Commons 540（PD-commons 332、CC0 208），IA 300（PDM 208、CC0 92）。IA 有 416 筆因為是社群上傳區被擋。
- Commons 搜尋從 RunPod 一直回 `cirrussearch-too-busy-error`，改由 trinity 用同一個 commit 的工具重試後再送上 pod。`upload.wikimedia.org` 對 RunPod IP 每個請求都回 429，所以只下載到 10 支 Commons 片段（6 支在 trinity 下載，同樣有 SHA-1 檢查）。
- IA 下載到 22 支，人工看標題後剔除 14 支：Fox Business、Ruptly、Infowars 的新聞，YouTube／社群鏡像，別人的講道或節目，一支疑似仇恨內容，以及兩支來源不明的演講。
- 最後清單 18 支，verify 通過（Commons 10、IA 8；CC0 4、PD-commons 7、PDM 7）。5 支沒有音軌，AV 編碼失敗，實際訓練 13 支。
- XS 3,000 步：每步 0.69 秒、峰值 6.44 GiB，loss 1.609（第 20 步）→ 0.768（第 3,000 步）。最後 500 步平均 video 0.523、audio 1.117；`moe_max_over_mean` 2.69、`moe_dead_frac` 0。
- 剩下的風險：幾支美國地方議會的錄影是上傳者自己標的 PDM，但美國地方政府的作品不一定自動屬於公有領域。
- 13 支片段仍然只夠證明管線可以走通，不能代表畫質。

跑完後的修正（2026-12-30）：

- `cirrussearch-too-busy-error` 加進可重試的 MediaWiki 錯誤碼。
- `download` 每驗證完一支就寫進 manifest，中途被中斷或超時也會留下可用的清單。新增 `--time-budget`（秒數，時間用完後剩下的列記成失敗）和 `--source-order`（例如先下載 IA）。
- 下載時預設擋掉沒有音軌的檔案（用 ffprobe 檢查），需要時用 `--allow-silent` 放行。
- IA 再排除 `mirrortube`、`social-media-video`、`offcenter`、`fringe` 這幾個 collection。商業關鍵字加入 youtube、Fox News／Business、Ruptly、Infowars、CNN、MSNBC、BBC News、RT News、Sky News、Al Jazeera。
- 讀寫檔案一律用 UTF-8，避免在 Windows 上出錯。

## 1080P 超解析器探針（2026-12-17，A40，約 $0.03）

Pod `cdtdnapzmwh685`（A40 48 GB，已刪除），commit `b3a82f8`，torch 2.8.0.dev／CUDA 12.8。
設定 `configs/theama_magi_upscaler_xs.yaml`（237.7M 總參數、48.9M 啟用），bf16 autocast、2 張參考圖、grad checkpoint。
1080P latent 為 68×120（Wan2.2 VAE 16 倍），合成資料。

| 探針 | 形狀 | 峰值顯存 | 速度 |
|---|---|---|---|
| P1 訓練，1080P 裁切 | 8 latent 幀 | 6.47 GiB | 首步 4.9 s，之後 2.22–2.28 s/步 |
| P2 訓練，5 秒 1080P 全長 | 32 latent 幀 | 16.84 GiB | 首步 19.0 s，之後 16.45–16.99 s/步 |
| P3 推論，5 秒 1080P | 32 latent 幀 | 10.10 GiB | 1.739 s／forward |

推論換算：30 步、文字 CFG（每步 2 次 forward）約 105 秒放大一段 5 秒 1080P（XS 尺寸）。
結果在 trinity `C:\Users\chien\aios\theama\results\runpod\magi-upscaler-1080p\`。

## 未實作（與原因）

- **mHC、attention sink、gating 參數**：部落格只在優化器段落提到名稱，沒有定義，等官方說明再補。
- **Hierarchical Head Parallel、fused grouped-GEMM kernel**：多節點用；單卡規模用逐專家迴圈的參考路徑就夠，之後若吞吐不足再換 kernel。
- **MAGI-1 式 chunk 自回歸**（block-causal、逐 chunk 遞增噪聲）：MAGI-2 部落格沒提；我們的 30 秒延伸走 M3 SVI。
  per-token 時間已經支援，之後要加只需要 block-causal mask 與 chunk 噪聲排程。
- **蒸餾 turbo VAE decoder**：屬於推論端，先不做。（1080p latent 超解析器已在 2026-12-17 加入，見上方對照。）
- **Stable Audio VAE、Qwen3.5 文字編碼器**：授權未核，改用 DAC 與 umT5。

## 下一步（給 Kimi／下個 session）

1. ~~GPU 探針~~：2026-12-10 完成兩次，S 在單張 A40 為 22.6 GiB、2.2 秒/步（見上）。
2. **真資料小跑**：CC0／公有領域通道已經可以用（見上），先建約 200 段的清單、在 GPU 上編碼，再跑 XS 2k 步（計費需要 Tony 打字核准）。看 loss 曲線、`moe_max_over_mean` 是否收斂到 1.5 以下、`moe_dead_frac` 是否歸零。其他來源仍要等 training-rights verifier 進 main。
3. **同步評估**：接 improvement-plan A1 的 Desync 公制，比較 Theama-MAGI 與 Wan+bridge 路線的 AV-sync。
4. **吞吐**：若補零 batched matmul 仍是瓶頸（專家負載很不平均時補零浪費大），換成 grouped GEMM kernel；attention 可確認 SDPA 有走 flash kernel。
5. ~~超解析器 GPU 探針~~：2026-12-17 完成（見「1080P 超解析器探針」）。S 尺寸的超解析器與 S 的多參考圖記憶體還沒量。
6. **決策點**：上述數據回來後，再由 Tony 決定是否擴到更大尺寸或持續當研究線。
