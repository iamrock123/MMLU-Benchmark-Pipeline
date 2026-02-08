# MMLU Benchmark Pipeline (Electronics Manufacturing Edition)

這是一個專為評估 **小型語言模型 (SLM)** 設計的 MMLU Benchmark Pipeline。
本專案針對 **電子製造業 (Electronics Manufacturing)** 的邊緣運算 (Edge Computing) 與完全離線 (Air-gapped) 場景進行了客製化優化。我們專注於驗證 2B~8B 參數級別的輕量化模型，在資源受限的消費級硬體上，是否仍具備足夠的專業知識與指令遵循能力。

## 🌟 為什麼選擇 SLM？ (Why SLM for Manufacturing)

### 1. 邊緣運算與離線能力 (Edge Computing & Reliability)
*   **場景難點**: 高科技廠房為求資安，內網 (Intranet) 常與外網隔離 (Air-gapped)，或產線 WiFi 訊號不穩。依賴雲端 API 的模型一旦斷網即癱瘓。
*   **SLM 優勢**: 可完全「離線部署」。它就像裝在晶片裡的老師傅，不需連網即可隨時查詢 SOP、解釋錯誤代碼，對於 24/7 的產線運作至關重要。

### 2. 硬體成本與部署彈性 (Cost-Efficiency)
*   **場景難點**: 如果工廠成千上萬個站點都要配備 H100 伺服器，成本將無法負荷。
*   **SLM 優勢**: 經過量化的 SLM (如 Qwen 2.5B, Phi-3) 可流暢運行於消費級顯卡 (如 RTX 4060) 甚至工控機 CPU 上。這實現了「分散式部署」，讓每一台機台都能擁有獨立的 AI 輔助能力。

## 🌟 核心功能 (Key Features)

### 1. 自動化數據加載與產業客製化 (Automated Data Loading & Industry Focus)
本 Pipeline 直接整合 Hugging Face `datasets`，支援自動下載與加載 MMLU 所有 57 個子類別。
同時，針對 **電子製造業** 應用場景，我們預設挑選了以下最具代表性的測試集，直接評估模型在實際業務中的潛力：

*   **核心技術**: `electrical_engineering`, `college_computer_science`, `college_physics`
*   **製程基礎**: `college_chemistry`
*   **營運管理**: `management`

### 2. 多維度評估指標 (Comprehensive Metrics)
除了基本的準確率，還提供深度的模型分析：
*   **Core Accuracy**: 核心知識準確率。
*   **Format Consistency (指令遵循)**: 檢測模型是否能乖乖輸出 A/B/C/D 選項，而非無關廢話 (Instruction Following)。
*   **Efficiency**: 推理速度 (samples/sec)。
*   **Positional Bias**: 分析模型是否有偏好特定選項 (如瘋狂猜 C) 的傾向。

### 3. 自動化報告與版本控管 (Reporting & Versioning)
每次執行皆會自動生成包含 **時間戳記** 與 **模型名稱** 的獨立資料夾 (e.g., `results/20260202_2240_gpt2/`)，內含：
*   **`benchmark.log`**: 完整執行紀錄與硬體規格 (Hardware Specs)。
*   **`bar_chart.png`**: 視覺化的橫向長條圖，按領域 (STEM/Other) 顏色區分。
*   **`error_analysis.csv`**: 詳細記錄每一題答錯的 Prompt、預測值與正確答案，利於後續 Prompt Engineering。

### 4. 技術亮點
*   **Batch Inference**: 支援動態 Batch Processing，大幅提升測試速度。
*   **Robustness**: 針對 Hugging Face 連線不穩與不同 Model 架構做了完整錯誤處理。

---

## 🚀 快速開始 (Quick Start)

### 1. 安裝環境
本專案支援多種安裝方式，請擇一使用：

**方式 A: 使用 uv (推薦)**
這也是最快的方式，會自動處理 Python 版本與虛擬環境。
```bash
uv sync
```

**方式 B: 使用 Conda + pip**
如果您習慣使用 Conda，請建立 Python 3.13 環境 (依據 `pyproject.toml` 需求) 並安裝依賴：
```bash
# 1. 建立環境
conda create -n mmlu_env python=3.13 -y

# 2. 啟用環境
conda activate mmlu_env

# 3. 安裝依賴
pip install -r requirements.txt
```

### 2. 執行 Benchmark (預設模式)
直接運行即可測試上述 5 個電子製造業相關領域：
```bash
uv run python mmlu_pipeline.py --model "Qwen/Qwen2.5-1.5B-Instruct"
```

### 3. 自定義測試
如果您想測試其他模型或特定領域：
```bash
# 測試特定 Subsets
uv run python mmlu_pipeline.py --model "meta/llama_Llama-3.2-3B-Instruct" --subsets abstract_algebra machine_learning

# 限制測試題數 (適合快速驗證)
uv run python mmlu_pipeline.py --limit 10
```

### 4. 參數說明 (Parameters)
| 參數 (Argument) | 預設值 (Default) | 說明 (Description) |
| :--- | :--- | :--- |
| `--model` | `gpt2` | Hugging Face 模型名稱 (支援 auto-download) |
| `--subsets` | (電子製造業組合) | 指定要測試的子類別，可多選 (e.g., `abstract_algebra`) |
| `--limit` | `None` (全部) | 限制每個子類別測試的題數，用於快速驗證 |
| `--k_shot` | `5` | Few-shot 的範例數量 (0 代表 Zero-shot) |
| `--batch_size` | `4` | 批次推理大小，依顯存大小調整 |

---

## 📊 輸出範例 (Output Example)

執行完成後，Terminal 與 Log 檔尾端將顯示：

```text
=== MMLU Benchmark Report: Qwen/Qwen3-4B ===
Hardware         : Apple M4 (16 GB Unified Memory)
Core Accuracy    : 39.47%
Efficiency       : 0.11 samples/sec
Format Consistency: 29.45%
Positional Bias  : A=39.1%, B15.1%, C=32.5%, D=13.3%
=============================================
```

---

## 🛠️ 開發與測試 (Development)

運行單元測試以確保 Pipeline 邏輯正確。目前測試覆蓋率包含：
*   **Prompt Manager**: Zero-shot/Few-shot 格式。
*   **Data Ingestion**: 異常與網路錯誤處理。
*   **Batch Inference**: 邊界條件 (Edge Cases)。
*   **Hardware Detection**: 針對 CUDA/MPS/CPU 的模擬測試。

```bash
uv run python -m pytest tests/test_pipeline.py
```
