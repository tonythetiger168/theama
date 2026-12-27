# V-JEPA 2.1 評估：Theama 該怎麼用（2026-12-27）

起因：Tony 決定「影片方面直接接 Meta 公開的 V-JEPA 2.1，不從頭訓練」。
本文只有研究與建議，沒有整合程式碼，也沒有跑過任何權重。

## 結論

V-JEPA 2.1 是**看影片的編碼器加預測器，不會產生像素**，所以不能取代 Wan 2.2。
它適合當凍結的輔助模型。建議順序：

1. **先當離線評分器**，用人工標註驗證分數可信後，才准影響 P1a 的偏好對。
2. 有授權影片資料後，再試**訓練時的特徵對齊**。
3. **推論時引導**先列 watchlist，等 OMR 釋出程式碼與授權。

## 模型與授權

| 型號 | 參數量 | 解析度 |
|---|---|---|
| ViT-B/16（蒸餾） | 80M | 384 |
| ViT-L/16（蒸餾） | 300M | 384 |
| ViT-g/16 | 1B | 384 |
| ViT-G/16 | 2B | 384 |

- 官方 repo `facebookresearch/vjepa2`（查核 commit `204698b4`）為 MIT；
  `src/datasets/utils/` 下有三個檔案標示 Apache-2.0。兩者都在白名單內。
- 第三方 Hugging Face 移植（`apiantonio/vjepa2.1-*`）標示 MIT，但需
  `trust_remote_code`，優先用官方權重。
- 訓練資料含 YT-1B、HowTo100M、Kinetics、LVD-142M。權重授權是 MIT，
  資料來源的風險不會因此消失，與其他公開視覺編碼器相同。
- **官方載入有坑**：該 commit 的 `src/hub/backbones.py` 把下載網址設成
  `http://localhost:8300`，`torch.hub.load(..., pretrained=True)` 依程式碼會失敗。
  要從 README 的連結下載 checkpoint 再自行載入。

## 證據

| 用法 | 結果 | 對 Theama 的限制 |
|---|---|---|
| 推論時引導：[OMR](https://arxiv.org/html/2608.29904v1)，V-JEPA 2.1 + Wan2.2-T2V-A14B | VideoPhy-2 joint 47.0% → 52.0%；50 題子集耗時 1.71 倍、峰值 74.1 GB | 程式碼與 adapter 未釋出；未測 TI2V-5B，換 VAE latent 要重訓 adapter；adapter 用約 64k 支 OpenVid 訓練 |
| 多選一：[WMReward](https://arxiv.org/html/2601.10553v2)，V-JEPA 2 | vLDM 在 PhysicsIQ I2V 27.76 → 32.90；只用引導僅 27.88 | 程式碼為 **CC BY-NC 4.0，不得引入**；論文用 16 個候選 |
| 訓練對齊：[VideoREPA](https://arxiv.org/html/2505.23656v1) | 採 VideoMAEv2，PC 23.2 → 29.7；同一消融中初代 V-JEPA 只到 24.7 | 沒有 2.1 的數據；需要影片訓練資料 |

反面證據，兩篇測的都是 V-JEPA 2，不是 2.1：

- [PhyProbe](https://arxiv.org/html/2609.38377v1)：V-JEPA 2 surprise 與人工評分的平均
  相關只有 0.093，兩兩比較準確率 46.6%，低於亂猜。
- [2611.01815](https://arxiv.org/html/2611.01815v1)：預測誤差會被停格、色彩等變化帶動；
  固定門檻的平衡準確率 53.9%，約 69% 正常片段被誤報。

兩邊不完全矛盾：WMReward 是在**同一個 prompt 的候選之間**排序，PhyProbe 是與跨影片的
人工評分比較。但足以說明**不能未經驗證就把 surprise 當 reward**。另外 surprise 偏好
容易預測的畫面，可能獎勵動作少的影片（推論，未驗證）。

## 對應到現有程式

- `src/theama/reward/config.py` 的 `RewardSpec` 假設 VLM 型 reward（有 prompt、
  Hugging Face repo）。V-JEPA 不看 prompt，應另立評分器，不塞進 `VideoRewardScorer`。
- `scores.jsonl` 每列已有 `reward` 標籤，可分開存 VideoReward 與 V-JEPA 的分數。
- 真實影片資料仍待授權，所以訓練對齊目前無法開始；評分用自己生成的片段即可。
- M1 在 A40 上平均 842 秒一支，4 選 1 約 56 分鐘，16 選 1 約 3.7 小時。
  多選一的成本在生成，不在 V-JEPA。

## 建議的第一步（待 Tony 同意）

1. CPU：依論文公式自行實作 surprise（1 − cosine，越低越好），用 ViT-L，
   同時輸出動作量，並加契約測試。不使用 WMReward 程式碼。
2. GPU（花費另行核准）：P1a 本來就要生成同 prompt 的多個候選，直接拿來評分。
   現有 50 支 M1 片段每題只有一支，只能檢查分數範圍，不能驗證排序。
3. 驗證：人工標至少 100 組「哪支比較合理」。準確率達 65%，且控制動作量後仍成立，
   才讓它參與 DPO 選對；否則只留作診斷。65% 與 100 組是本文提議的門檻。

不做：從頭訓練 JEPA、用 V-JEPA 取代 Wan 2.2、引入 WMReward 程式碼。
