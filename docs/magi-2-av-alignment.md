# MAGI-2 音訊／影像時間對齊：讀碼結果與移植（2026-11-30）

請求：Tony 2026-11-30「can we reference magic-2 paper to build our own model」→
同意把 MAGI-2 的 A/V 對齊設計移植進 Theama。前一份評估見 PR #8
（`docs/magi-2-evaluation.md`，結論：骨幹維持 Wan 2.2，MAGI-2 只當設計參考）。

本次只讀 **推論碼**（`SandAI-org/MAGI-2-preview`，commit `f68a0f9`，
2026-08-06，Apache-2.0），**未下載權重、未開 pod、未花 GPU 費用**。Theama 的
實作為 clean-room 重寫，只借設計思路，沒有複製 MAGI-2 程式碼；Stable Audio
Open 衍生的 audio VAE（`sa_audio_vae.py`）完全未使用。

## 讀碼發現（MAGI-2 Preview 怎麼做）

| 項目 | MAGI-2 Preview 做法 | 出處（推論碼） |
|---|---|---|
| 共享時間軸 | 每個 token 帶 9 維座標 `(t,h,w,T,H,W,refT,refH,refW)`；位置編碼用 `t*(refT-1)/(T-1)`。影像 `refT=T`，所以第 `j` 個 latent 就在 `t=j` | `model/magi2_preview.py` `get_coords`、`ElementWiseFourierEmbed` |
| 音訊對齊 | 音訊 `La` 個 token 的 `refT=(La-1)//8+1`，等於影像 latent 數；第 `i` 個音訊 token 落在 `i*(Tv-1)/(La-1)`，頭尾與影像對齊 | `pipeline/preview_data_proxy.py` `coords_to_cat` |
| 取樣率配合 | 音訊重採樣成 25 Hz latent（Stable Audio 44.1k 經 `441/512` 重採樣），影像 25 fps、時間 stride 8 → 10 秒＝250 音訊 token 對 32 影像 latent，每個 latent 剛好 8 個音訊 token | `configs/magi2_preview.json`、`inference_engine._resolve_lengths` |
| 時間不置中 | h/w 座標減中心，t 不減，讓時間從 0 開始 | `ElementWiseFourierEmbed.forward` |
| 文字位置 | 文字 token 放在負時間 `[-L_txt, -1]`，排在影片之前 | `coords_to_cat` |
| QK-norm | q、k 在 RoPE 之前做 RMSNorm，**每個模態各自一組權重**（video/audio/text） | `magi2_preview.py` `q_norm`/`k_norm`（`MultiModalityRMSNorm`） |
| 分模態 CFG | video text-CFG 5.0、audio text-CFG 7.0，兩個 scale 分開 | `configs/magi2_preview.json` |
| 每 token 擴散時間 | 每個 token 可帶自己的 diffusion t（sinusoidal 64 維），影像參考圖 t=0 | `time_token_sequence` |

## Theama 原本的缺口

讀碼對照後發現一個比 loss scale 更根本的問題：**Theama 的 audio DiT 跟
bridge 完全沒有時間位置資訊。**

- `AudioDiTBlock` 的 self-attention 與 `CrossModalBridge` 的 v2a／a2v
  cross-attention 都是裸 `nn.MultiheadAttention`，沒有 RoPE。
- 所以 bridge 對影像 token 的時間順序是 permutation-invariant：把影像畫格
  打亂，音訊收到的更新完全一樣（測試 `test_default_bridge_is_unchanged_and_time_blind`
  鎖住了這個現象）。在這種架構下 AV-sync < 40 ms 的目標學不起來。
- `model/rope3d.py` 早就有 `audio_time_map`（與 MAGI-2 的頭尾對齊映射完全相同），
  但從未被任何模型程式呼叫。

## 這次移植的內容

全部是 **opt-in 旗標，預設關閉**，關閉時模型與 state_dict 與先前 bit-identical。

| 旗標 | 作用 | 對應 MAGI-2 設計 |
|---|---|---|
| `time_rope` | audio self-attention 與每個 bridge 的 cross-attention 都用共享時間軸做 1-D RoPE；影像 token 在 `t=j`（latent／patch 格的第 j 幀），音訊在 `i*(F-1)/(La-1)` | 共享時間軸＋頭尾對齊 |
| `qk_norm` | bridge 的 q/k 做 per-head RMSNorm，v2a／a2v 的 q、k 各一組（依模態分開） | 分模態 QK-norm |

程式位置：

- `model/rope3d.py`：`causal_vae_latent_frames`、`video_token_time_positions`、
  `audio_token_time_positions`、`rope_1d`。
- `model/audio_dit.py`：`mha_attend`（重用 `nn.MultiheadAttention` 原本的權重，
  所以舊 checkpoint 與 `out_proj` 上的 LoRA 都相容；不開旗標時數值等同原生 MHA）、
  `HeadRMSNorm`、bridge／block 的新參數。head dim 為奇數時（latent-grid 路徑的
  a2v，48 或 16 通道 ÷ 16 heads）只旋轉偶數部分。
- `model/wan_adapter.py`：`shared_av_time_positions`；`WanVideoAdapter.token_grid`
  從 `patch_embedding.kernel_size` 算 patchify 後的格子（TI2V-5B 為 `(1,2,2)`），
  `wan_blocks` hook 會檢查 token 數與格子一致，不一致就報錯。
- `train/train_joint_av.py`：latent-grid 路徑自動建立位置。
- YAML：`model.audio.time_rope` / `model.audio.qk_norm`（`joint_av_runner.audio_dit_kwargs`）。
- GPU smoke CLI：`smoke_m2_real_weights.py wan --bridge-time-rope --bridge-qk-norm`。
- 測試：`tests/test_m2_av_time_alignment.py`（15 項）；CPU 全套 **693 passed**。

## 跟 issue #4（loss 異常）的關係

- `time_rope` **不會**修 loss scale；它修的是「學不到同步」的結構問題。
- `qk_norm` 跟 loss scale 有關：q/k 正規化後 attention logits 有上界，
  測試證明 key 輸入放大 40 倍時 attention 權重不變。它是 `norm_video_kv`
  之外的第二道保險，但 value 路徑仍要靠 `norm_video_kv`。
- 兩者都還沒上過 GPU，效果要靠下面的 A/B 確認。

## 沒有移植的部分（與原因）

- **單流架構**：MAGI-2 把 text/video/audio 串成一條序列。我們維持雙流＋bridge，
  才能凍結 Wan、單卡訓練（見 PR #8）。
- **音訊重採樣到 25 Hz**：MAGI-2 為了整數比例重採樣音訊。我們用 DAC 86.13 Hz，
  頭尾對齊的映射不需要整數比例；若之後發現對齊誤差，再考慮依秒數計算位置。
- **分模態 CFG（5.0／7.0）**：訓練端已有 audio CFG dropout；推論端還沒有
  joint A/V sampler，等 sampler 寫好時再加分開的 video／audio guidance scale。
- **文字放在負時間**：我們的文字走 Wan cross-attention 與 adaLN，不進 bridge。
- **Stable Audio Open VAE、Qwen3.5 text encoder**：授權未核對，不使用。

## GPU A/B 結果（2026-11-30，A40，約 $0.05）

issue #4 的 `wan_blocks` + LoRA smoke（`--latent-frames 3`）跑三組，全部通過，
pod 已刪除。詳見 `docs/status.md`「RunPod run 2026-11-30」。

| 組別 | audio loss | grad norm | peak GiB |
|---|---|---|---|
| A 原樣（只有 `norm_video_kv`） | 2.516 | 0.551 | 9.544 |
| B `qk_norm` | 2.406 | 0.500 | 9.534 |
| C `time_rope` + `qk_norm` | 2.656 | 0.754 | 9.534 |

- issue #4 的 loss 異常已解除：audio loss 從 79 降到 2.5，grad norm 從 94 降到 0.55。
- 兩個新選項都穩定，沒有增加記憶體。LoRA 階段不增加可訓練參數。
- 三組之間的 loss 差異**不能比較**：smoke 沒固定全域亂數，各組抽到的擴散時間不同。
  已在 PR #9 修正（`run_wan_smoke` 會 seed 全域 RNG），並加回歸測試。

## 下一步（給 Kimi／下個 session）

1. ~~GPU A/B~~：2026-11-30 完成（見上）。
2. 真資料 bridge-warmup 時用 `time_rope=True`（必要，否則 bridge 不知道時間），
   `qk_norm` 可一起開；`qk_norm` 的 scale 要在 full phase 才會被訓練。
3. AV-sync < 40 ms 要在真資料訓練後量測。
4. 寫 joint A/V sampler 時加入分模態 CFG。
