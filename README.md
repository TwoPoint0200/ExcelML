# 🧠 Pure-Excel Neural Network (MNIST)

A real, trainable Multi-Layer Perceptron (MLP) built **100% inside Microsoft Excel formulas**—no VBA, no macros, and zero Python running during training or inference.

> **Note:** Python (`xlwings Lite` + `openpyxl`) is used **strictly at setup time** to downsample MNIST images and generate the standalone `.xlsx` file. Once exported as `mnist_nn_iterative.xlsx`, Python is completely gone—every forward pass, backpropagation step, momentum update, confusion matrix, and handwriting normalization runs natively in Excel cells.

---

## ✨ Highlights

- **Zero VBA / Zero Macros / Zero Runtime Python:** Every neuron, weight, activation, gradient, and momentum velocity lives openly in spreadsheet cells.
- **Live-Resizable Architecture (No Code):** Pre-allocated capacity up to **Batch 16 × Depth 6 × Width 64** (`42,058` max parameters). Change batch size, hidden depth, hidden width, or residual skip connections directly in `Config`—unused layers become identity pass-throughs and unused neurons are masked to `0`.
- **Full Training Loop via Iterative Calculation:** Uses Excel's native circular iterative calculation (`iterate=True`, `50` steps per `F9` keypress) with clipped gradients, Momentum, and L2 weight decay.
- **Interactive 28×28 Handwriting Classifier (`Draw_Pad`):** Draw digits anywhere on a 28×28 grid with pure-formula **3×3 stroke thickening**, `SUMPRODUCT` **Center-of-Mass alignment**, and **bilinear `INDEX` resampling** into a centered 16×16 normalized input.
- **Live Training Dashboard (`Dashboard`):** Watch training/test loss, unseen test accuracy (~94% on 16×16 MNIST), a 10×10 Confusion Matrix (`COUNTIFS`), and six 16×16 first-layer neuron weight heatmaps update live.

---

## 🚀 Quick Start (Using the Standalone `.xlsx`)

If you already have the exported `mnist_nn_iterative.xlsx` (from Releases or `/data/mnist_nn_iterative.xlsx`), **you do not need Python**:

1. Open `mnist_nn_iterative.xlsx` in **Microsoft Excel** (desktop Excel recommended for `MMULT` array formulas and `F9` manual calculation).
   - Ensure **Iterative Calculation** is enabled (**File → Options → Formulas → Enable iterative calculation**, Maximum Iterations = `50`) and **Calculation Options** is set to **Manual** (the exporter bakes these settings into the workbook automatically).
2. **Initialize / Reset Weights:**
   - Go to `Config` and set `B12` (`Mode`) to `RESET`.
   - Optionally adjust `B4` (Batch Size `1–16`), `B5` (Hidden Depth `0–6`), `B6` (Hidden Width `1–64`), `B7` (Residuals `TRUE`/`FALSE`), `B10` (Learning Rate), `B19` (Momentum), and `B20` (L2 Weight Decay).
   - Press **`F9`** once.
3. **Train the Network:**
   - Set `Config!B12` (`Mode`) to `TRAIN`.
   - Switch to the `Dashboard` tab and press **`F9`**—each press runs **50 SGD+Momentum training steps** and updates the heatmaps and confusion matrix live.
   - *(Tip: After initial training at LR `0.05`, lowering `Config!B10` to `0.01` helps lock in ~94% unseen test accuracy.)*
4. **Test Your Own Handwriting:**
   - Set `Config!B12` (`Mode`) to `PAUSE`.
   - Set **Formulas → Calculation Options → Automatic**.
   - Go to the `Draw_Pad` tab and draw on `B4:AC31` (Ctrl+drag cells, type `1` or `TRUE` and press `Ctrl+Enter`, or insert Excel checkboxes; press `Delete` to clear).

---

## 🗂️ Workbook Tabs (13 Sheets)

| Sheet | Purpose |
| :--- | :--- |
| `Viewer` | Dataset Studio—configure grid size `N`, inspect `Train_Data` / `Test_Data` images with `INDEX` + color scales. |
| `Config` | Live hyperparameters (`B4:B20`), `Mode` (`RESET`/`TRAIN`/`PAUSE` in `B12`), and dynamic layer status map (`D1:N9`). |
| `Dashboard` | Single-screen monitor: KPIs, live 10×10 Confusion Matrix, Sample #1 probabilities, and 6 live `L0` weight heatmaps. |
| `Train_Data` | Flattened training images (`Sample_Idx`, `Filename`, `Label`, one-hot `y_0..y_9`, pixels `p_0..p_{N^2-1}`). |
| `Test_Data` | Strictly separated unseen test split evaluated by `Validation`. |
| `Init_Weights` | Fixed base random weights used when `Mode = RESET` (auto-scaled to active width/residuals in `Weights`). |
| `Weights` | Circular self-updating weights (`w = w - lr * Velocity`) governed by `Config!B12`. |
| `Forward` | Mini-batch indexing (`INDEX` + `MOD`), `MMULT` + residual skips, ReLU/bypass masking, overflow-safe Softmax, Cross-Entropy loss. |
| `Backprop` | Masked output error, transposed `MMULT` + residual skip & bypass gradients, ReLU derivative masking, raw `dW`/`db`. |
| `Gradients` | Clipped gradients (`MAX(-clip, MIN(+clip, raw))`) mirroring `Weights` 1-to-1. |
| `Velocity` | Circular momentum velocity (`v = beta * v + grad + lambda * w`) mirroring `Weights` 1-to-1. |
| `Validation` | Full forward pass over `Test_Data` + `COUNTIFS` 10×10 Confusion Matrix, Test Loss, and Test Accuracy. |
| `Draw_Pad` | 28×28 drawing canvas → 3×3 thickening → `SUMPRODUCT` CoM & bilinear `INDEX` scaling → live prediction & confidence bars. |

---

## 🛠️ Building from Scratch (`main.py` + xlwings Lite)

### 1. Repository Files
- `main.py` — xlwings Lite scripts (`1.` through `10.`) for loading MNIST, constructing all sheets, and exporting the standalone iterative workbook.
- `requirements.txt` — Python dependencies (`xlwings>=0.37.5`, `numpy`, `pillow`, `openpyxl`).

### 2. Prepare the Dataset
Place your MNIST images in `/data` (via **xlwings Lite → Menu → Files → Import/Export**) as either:
- A single `.zip` file containing `train/` and `test/` subfolders, **or**
- Uncompressed `/data/train/` and `/data/test/` folders.

Image filenames must begin with the digit label followed by an underscore (e.g., `7_000142.png`, `0_000048.png`). Supported formats: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.gif`, `.webp`, `.tif`, `.tiff`.

### 3. Run the Build Scripts in Order
Inside **xlwings Lite**, run the scripts from `main.py`:
1. **`1. Setup Dataset Studio (Full Reset)`** — Resets the workbook and creates `Viewer`, `Train_Data`, and `Test_Data` (default `N=16`).
2. *(Optional)* Adjust `Grid Size (N)` (`Viewer!B2`, `1–127`), `Train per Digit` (`Viewer!B4`, `0` = all), `Test per Digit` (`Viewer!B5`), and `Shuffle Seed` (`Viewer!B6`).
3. **`2. Load Train & Test Dataset`** — Downsamples images via Pillow (`LANCZOS`), normalizes pixels to `[0.0, 1.0]`, populates `Train_Data` / `Test_Data`, and locks `N`.
4. Run **`4.` → `9.`** to inspect/build individual sheets interactively, or jump straight to:
5. **`10. Export Iterative .xlsx (Option 2)`** — Generates `/data/mnist_nn_iterative.xlsx` with all 13 sheets, `ArrayFormula` dynamic spills, Momentum, L2 Weight Decay, 28×28 `Draw_Pad`, `Dashboard`, and Iterative Calculation properties baked in.

Download `mnist_nn_iterative.xlsx` from `/data` and open it directly in Excel.

---

## ⚙️ Default Hyperparameters (`main.py`)

| Parameter | Default | Live Range in `Config` |
| :--- | :--- | :--- |
| Grid Size (`N`) | `16` (256 inputs) | `1–127` (locked after data load) |
| Batch Size | `8` | `1–16` |
| Hidden Depth | `2` | `0–6` |
| Hidden Width | `32` | `1–64` |
| Residual Skip Connections | `TRUE` | `TRUE` / `FALSE` |
| Steps per `F9` | `50` | `1–1000` (baked on export) |
| Learning Rate | `0.0500` | Any positive float |
| Gradient Clip | `1.0000` | `> 0` |
| Momentum (`Beta`) | `0.9000` | `0.00–0.99` |
| Weight Decay (`L2 Lambda`) | `0.0005` | `0.00–0.10` |

---

## 📄 License

MIT License
