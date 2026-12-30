# 第一版 Theama 模型（v0）：怎麼訓練、怎麼放進 Aevum

2026-12-30。分工（Tony 同日決定）：**Aevum 是出片平台，Theama 只做模型**，訓練好再接進
Aevum。Theama 不另做出片網頁。

## v0 是什麼

Wan 2.2 TI2V-5B（Apache-2.0）加上我們自己訓練的偏好 LoRA。做法是讓 Wan 2.2 自己出很多片，
由 VideoReward（Apache-2.0）挑出同一題裡較好和較差的，再教模型偏向較好的那種（LoRA-DPO）。

選這條路是因為**不需要外部影片**：訓練片段全是自己生成的，不必等授權素材。音畫同步（M2）
要有授權的影音資料才能訓練，不在 v0。

v0 是小規模的第一版（最多 40 題、160 支候選片、150 步）。它要證明整條路走得通，
**不保證明顯變好**；有沒有變好看訓練前後對照。

## 一鍵執行

```bash
THEAMA_TRAIN_APPROVED=1 bash scripts/runpod_train_v0.sh /workspace   # 要 Tony 先核准費用
```

| 階段 | 內容 |
|---|---|
| smoke | 1 題、2 支片、訓練 2 步、匯出、再用匯出的檔案出一支片。整條路先走一次 |
| plan | 用 smoke 量到的速度，算剩下的時間能做幾題；少於 16 題就停 |
| candidates、train | 每題 4 支（832x480、81 幀、30 步），評分、配對、LoRA-DPO |
| compare | 12 題沒訓練過的題目，同 seed，訓練前後各一支，再評分 |

結果在 `/workspace/theama_v0/run-<commit>/`，打包在
`/workspace/theama_v0_pub/theama_v0-<commit>.tgz`，旁邊附 SHA-256。模型檔是
`export/theama_wan22_5b_v0.safetensors`。同一版程式重跑會跳過做完的階段；程式、設定、題目或
權重版本一改，就會另開目錄重做，不會混用舊片段，也不會蓋掉舊結果。權重都鎖定版本。

前後對照的 12 題事先固定，每題兩邊都要有同 seed 的片段和完整分數，缺一項就記為
`inconclusive`，整次執行算失敗。

費用（2026-12-30 查價）：CA-MTL-1 的 A40 每小時 $0.59。估計 8–13 小時，約 $5–8；腳本最多跑
13 小時（$7.67）就刪掉自己的 pod。時間是由 1280x704 的實測（842 秒一支）按 token 數推估，
**還沒在這個尺寸量過**，smoke 會先量。開 pod 時另外設 `terminateAfter`，當作腳本以外的第二道上限。

## 這次修掉的問題

| 問題 | 若沒修的後果 |
|---|---|
| `VideoRewardScorer` 用 `AutoModel` 載入，但 KlingTeam/VideoReward 只有一個 `model.pth`，沒有模型類別 | 出完候選片才在評分這步失敗 |
| 勝、負兩支片用不同的噪聲和時間步 | 訓練訊號被隨機差異蓋過 |
| 訓練時載入兩份 5B 主幹加 umT5 | 多佔約 20 GB 顯存 |
| 完整設定（720p、500 步 x 8 對） | 按推估在 A40 上要好幾天；v0 用 `configs/dpo_theama_v0.yaml` |
| 只認 Hugging Face 名稱，不用 volume 上的權重 | 重新下載約 30 GB |

VideoReward 需要很舊的 transformers，所以評分用獨立環境（`requirements/videoreward.txt`），
模型程式碼用官方 KwaiVGI/VideoAlign（MIT）的固定版本，不複製進本倉。

## 驗證到哪裡

- VideoReward **真實權重**已在 CPU 上對兩支 M1 片段評分。文字對齊分數，配對的題目
  +2.36、+0.91，對調題目後 −1.86、−2.05，方向正確。
- 整個腳本用縮小的隨機權重 Wan 在 CPU 上從 smoke 跑到 compare（評分用假分數，
  RunPod 刪機指令用替身）。
- 匯出檔照 ComfyUI 的合併公式算，輸出與訓練中的模型一致；Diffusers 也讀得回來。
- **還沒驗證**：真實 5B 權重的訓練、顯存、速度，以及 ComfyUI 實際載入。

## 放進 Aevum

Aevum 用 ComfyUI 出片，`LoraLoaderModelOnly` 讀得到這個格式。檔案放進 `models/loras/` 後，
Aevum 端還差一個小改動：`app/backends/comfyui.py` 的 `AEVUM_VIDEO_LORA` 目前只掛 Wan 2.2
**14B** 的高噪、低噪模型，5B 的工作流程（`wan_5b`、`wan_5b_i2v`、`wan_5b_turbo*`）不會掛。
要加一個 5B 專用的設定，掛在 `wan2.2_ti2v_5B` 的模型載入節點後面。

另外要知道：

- Aevum 在 48GB 以上的機器會自動改用 14B，v0 只對 5B 有效。要影響那一級，得用同一套流程
  再訓練 14B，費用高很多，等 v0 有結果再說。
- 5B Turbo 是 4 步蒸餾，v0 是在正常步數下訓練的，兩個 LoRA 疊起來的效果要另外測。

## 驗收

`eval/compare.json` 的分數是「評分模型替自己教出來的學生打分」，贏了只是必要條件。真正的
標準沿用 `docs/training-plan.md` P1a：人眼盲測對原版 Wan 2.2 勝率 65% 以上。

## 接手的人要注意

PR #20 會把 `scripts/train_dpo.py` 整個擋下，直到訓練權利驗證器接上。v0 只用自己生成的片段，
但那個 PR 若先合併，這個腳本會在 smoke 就停止，要先決定兩者怎麼並存。
