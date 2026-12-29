# V-JEPA 2.1 評估：Theama 該怎麼用（2026-12-27）

起因：Tony 決定「影片方面直接接 Meta 公開的 V-JEPA 2.1，不從頭訓練」。
評分器與驗證工具已實作（2026-12-27，Tony 同意，只用 CPU）；**還沒跑過真實權重**，
用法見文末。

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

## 已實作：離線評分器與人工驗證

| 檔案 | 作用 |
|---|---|
| `src/theama/reward/vjepa.py` | surprise（1 − cosine，越低越好）與動作量；`overall` = −surprise |
| `scripts/score_vjepa.py` | 批次評分，可續跑，輸出 `scores.vjepa.jsonl` |
| `scripts/make_compare_sheet.py` | 產生離線 A/B 比較頁，不顯示分數；同時複製影片並凍結比較清單 |
| `src/theama/reward/media.py` | 影片內容的 SHA-256 |
| `scripts/validate_scorer.py` | 對照人工選擇，通過才 exit 0 |
| `scripts/make_pref_pairs.py` | 用原始分數與標註自行重算驗證，不通過就拒收 V-JEPA 分數 |

**更正：原本建議用 ViT-L，不可行。** 蒸餾版 ViT-B／ViT-L 的預測器輸出的是 ViT-G 老師的
1664 維特徵，沒有自己的編碼器可以對照。改用 ViT-g（1B，預測器 55M），另支援 ViT-G。

預設每秒取 4 張（與訓練相同），看 8 張猜後 4 張，每次移動 2 張。`reward` 標籤包含全部設定，
加上權重、官方程式版本、評分與解碼程式的指紋。任何一項變動，標籤就不同，必須重新驗證。取樣間隔、視窗都是我們選的，未經調校。

**通過門檻**（本專案自訂）：至少 100 組分得出高下的比較，來自至少 20 個不同 prompt；一致率與
「動作平衡一致率」都達 65%；勝方動作較多、較少兩邊各至少 20 組；動作平衡一致率的 95%
信賴區間下限高於 50%。同一 prompt 的比較不算獨立，所以區間以整個 prompt 為單位重抽。
動作平衡一致率是這兩邊的平均，只偏好靜止畫面
的評分器在這裡只會拿 50%。

```bash
# pod 上（花費需 Tony 核准）
VID=/workspace/dpo_out/candidates
pip install timm
git clone https://github.com/facebookresearch/vjepa2 /workspace/vjepa2
git -C /workspace/vjepa2 checkout 204698b45b3712590f06245fbfba32d3be539812
wget -P /workspace https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt
python scripts/score_vjepa.py --videos $VID --vjepa-repo /workspace/vjepa2 \
    --checkpoint /workspace/vjepa2_1_vitg_384.pt
python scripts/make_compare_sheet.py --videos $VID     # 記下印出的 manifest SHA-256

# 把 compare.html、compare_media/、compare.manifest.json 帶回電腦，全部比較完再下載 labels.jsonl
python scripts/validate_scorer.py --scores scores.vjepa.jsonl --labels labels.jsonl \
    --manifest compare.manifest.json --out vjepa_validation.json

# 通過後才能用於配對；這一步會重新計算，不看上面的報告，並核對影片檔內容，需在有影片的機器上跑
python scripts/make_pref_pairs.py --scores scores.vjepa.jsonl --margin <依分佈設定> \
    --validation-scores scores.vjepa.jsonl --validation-labels labels.jsonl \
    --validation-manifest compare.manifest.json --out pairs.jsonl
```

比較頁最後會重複 10 組並對調左右，用來量標註者前後是否一致；只列入報告，不算新證據。
報告記錄分數檔、標註檔與比較清單的 SHA-256。

**綁定影片內容，不靠檔名。** 分數與標註以「prompt + 影片 SHA-256」對應：

- 同名檔案換了內容：重新評分，舊分數移到 `scores.vjepa.stale.jsonl`，舊標註不會套到新影片。
- 檔案搬家但內容不變：分數與標註照樣有效。
- 內容相同的影片只算一支，不管路徑或 prompt id。
- 比較頁只播放 `compare_media/` 內以雜湊命名的副本；答案存在該清單版本底下。
- 清單產生後不會被覆寫；標註必須來自同一版清單，而且每一組都要有答案。
- 配對與 `encode_pairs.py` 編碼前都會重算影片雜湊，不符就停止。

**標註只能用一次來驗收。** 預設設定在看到任何標註前就已固定，所以不需要另一組校準資料。
若看過結果後才改設定，要換一批 prompt 重新標註，不能用同一批再驗收。這點靠紀律，程式不強制。

限制：

- CPU 測試用假模型；另以官方程式碼加**隨機權重**跑過一次 ViT-g，確認張量形狀相符。
  真實 checkpoint 的載入、顯存與速度都未驗證。
- 只看畫面中央正方形，16:9 影片的左右兩側看不到。
- 需要同 prompt 的多支候選。現有 50 支 M1 片段每題一支，不能用來驗證。以 A40 每支
  842 秒估計，20 題各 4 支（可組 120 對）約需 19 小時生成；P1a 本來也要生成候選。
- 清單檔與標註檔都在操作者手上，程式無法證明清單早於標註產生。開始比較前，先把
  manifest 的 SHA-256 貼到 PR 或 commit 留底。
- 影片的 seed、模型與來源沒有寫進分數；要等生成端提供可靠的收據（見 PR #28）。
- `make_pref_pairs.py` 的 `--margin` 預設 0.5 是給 VideoReward 的；surprise 的差距小得多，
  驗證通過後要依實際分佈另設。

不做：從頭訓練 JEPA、用 V-JEPA 取代 Wan 2.2、引入 WMReward 程式碼。
