# Theama 智能體（repo agent）

一個以 Claude API 驅動的開發助手：讀懂這個 repo 的文件與程式、跑 CPU 測試與
`scripts/*.py` 資料／評測腳本，然後回報結果。適合 Tony、Kimi 或其他 agent 用來
問狀態、做資料前置檢查、整理結果。

程式碼：`src/theama/agent/`（`tools.py` 權限與工具、`loop.py` 對話迴圈、
`cli.py` 命令列）。測試：`tests/test_agent.py`（全部 CPU、假 client、不連網）。

## 安裝與登入

```bash
pip install -e .[agent]          # 只多裝 anthropic SDK
ant auth login                   # 或設定 ANTHROPIC_API_KEY
```

金鑰只放在自己電腦的環境或 `ant` 設定檔，不要貼進聊天或 commit 進 repo。
若 Claude Code 提示它自己的 `/login` 快到期或已失效，先跑 `/login` 再繼續，
否則 Claude Code 可能改用這個 Console 登入並計費到該 Console 組織。

## 使用

```bash
python scripts/theama_agent.py                                  # 互動模式
python scripts/theama_agent.py --ask "M2 現在卡在哪？下一步是什麼？"
python scripts/theama_agent.py --data-root D:/theama_clips \
    --ask "對 D:/theama_clips/manifest.jsonl 跑 manifest 檢查與統計"
```

| 參數 | 說明 |
|---|---|
| `--ask` | 問一題就結束（適合排程或給 Kimi 呼叫） |
| `--data-root` | 額外開放「唯讀」的資料夾，例如授權片段資料夾，可重複 |
| `--model` | 預設 `claude-opus-5-5` |
| `--effort` | `low`～`max`，預設 `high` |
| `--auto-approve` | `none`（預設，每次問）／`confirm`（CPU 寫檔腳本自動准，GPU 仍問）／`all` |
| `--no-fallbacks` | 關閉伺服器端拒答備援（預設開啟，被拒時自動改由備援模型接手） |

## 權限設計

| 等級 | 內容 | 行為 |
|---|---|---|
| 唯讀工具 | 讀檔、列目錄、regex 搜尋、`git status/log/diff --stat`、pytest | 直接執行 |
| `auto` 腳本 | `check_*`、`*_stats`、`compare_m7a_summaries` | 直接執行 |
| `confirm` 腳本 | `build_av_manifest`、`annotate_av_manifest`、`make_review_sheet`、`calibrate_annotations`、`make_pref_pairs`、`score_cjk_text`、`package_hls/dash` | 先問你 |
| `gpu` 腳本 | `encode_*`、`gen_*`、`score_eval_set`、`run_vbench`、`smoke_*`、`train_*` | 先問你 |
| 拒絕 | 所有 `scripts/*.sh`（RunPod、下載權重）、不在名單的腳本 | 一律拒絕 |

其他保護：

- 讀檔限於 repo 與 `--data-root`；不讀 `.git/` 內部、`.env`、金鑰類檔案。
- 腳本參數若出現授權紅線模型（MiniMax H3、LTX-2.x、Qwen-Image 2.1、
  FLUX 3 Klein、Krea 2）直接拒絕。
- 子程序一律 `shell=False`；輸出過長時保留頭尾並註明截掉多少。
- `write_report` 只寫到 `results/agent/`（已在 `.gitignore`，不會被 commit）。
- 智能體不能開、停、刪 RunPod pod；需要 GPU 驗收時它會給出 runbook 指令，
  RunPod 花費仍需 Tony 書面同意。

新增 `scripts/*.py` 時，必須在 `theama.agent.tools.SCRIPT_TIERS` 指定等級，
否則 `tests/test_agent.py::test_every_python_script_is_classified` 會失敗。

## 設計說明

- 採 Messages API 手寫工具迴圈（非 Managed Agents），因為資料（授權片段）
  與 GPU 都在 Tony 的機器上，且寫檔／GPU 動作需要在呼叫前插入人工核准。
- 工具 schema 皆為 `strict`；adaptive thinking；system prompt（含 AGENTS.md
  與腳本白名單）做 prompt caching。
- 每輪把 assistant 完整 content（含 thinking／fallback 區塊）原封不動接回，
  多個工具結果放在同一則 user 訊息。
