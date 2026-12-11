import io
import math
import random
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import openpyxl
from openpyxl.formatting.rule import ColorScaleRule, FormulaRule
from openpyxl.styles import Font, PatternFill
from openpyxl.workbook.properties import CalcProperties
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.formula import ArrayFormula
from PIL import Image, ImageOps
import xlwings as xw
from xlwings import script

VIEWER_SHEET = "Viewer"
CONFIG_SHEET = "Config"
TRAIN_SHEET = "Train_Data"
TEST_SHEET = "Test_Data"
INIT_WEIGHTS_SHEET = "Init_Weights"
WEIGHTS_SHEET = "Weights"
FORWARD_SHEET = "Forward"
BACKPROP_SHEET = "Backprop"
GRADIENTS_SHEET = "Gradients"
VELOCITY_SHEET = "Velocity"
VALIDATION_SHEET = "Validation"
DRAWPAD_SHEET = "Draw_Pad"
DASHBOARD_SHEET = "Dashboard"
TMP_RESET_SHEET = "__reset_tmp__"

DATA_DIR = Path("/data")
EXPORT_XLSX_PATH = DATA_DIR / "mnist_nn_iterative.xlsx"
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}

# Step 1 defaults
DEFAULT_N = 16
MAX_N = 127  # 13 metadata cols + 127^2 = 16,142 <= 16,384 Excel column limit
DEFAULT_TRAIN_PER_DIGIT = 100
DEFAULT_TEST_PER_DIGIT = 20
DEFAULT_SEED = 42
VIEWER_CELL_PTS = 18
PAD_CELL_PTS = 20
DASH_CELL_PTS = 15
PAD_CANVAS_SIZE = 28
BATCH_SIZE = 200
FORMULA_CHUNK_ROWS = 50

# Pre-allocated max capacities (live-configurable in Config without Python)
MAX_BATCH = 16
MAX_DEPTH = 6
MAX_WIDTH = 64

DEFAULT_BATCH_SIZE = 8
DEFAULT_HIDDEN_DEPTH = 2
DEFAULT_HIDDEN_WIDTH = 32
DEFAULT_USE_RESIDUALS = True
DEFAULT_STEPS_PER_F9 = 50
DEFAULT_INIT_SEED = 42
DEFAULT_LR = 0.05
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_MOMENTUM = 0.90
DEFAULT_WEIGHT_DECAY = 0.0005


# ---------------------------------------------------------------------------
# Helpers (Common & Step 1)
# ---------------------------------------------------------------------------

def _col_letter(col_idx: int) -> str:
    """Convert 1-based column index to Excel column letters (1 -> A, 14 -> N)."""
    letters = []
    while col_idx > 0:
        col_idx, rem = divmod(col_idx - 1, 26)
        letters.append(chr(65 + rem))
    return "".join(reversed(letters))


async def _write_formula_chunks(
    sheet: xw.Sheet,
    start_row: int,
    start_col: int,
    rows_2d: list[list],
    book: xw.BookAsync,
    number_format: str | None = None,
    chunk_rows: int = FORMULA_CHUNK_ROWS,
) -> None:
    if not rows_2d:
        return
    num_cols = len(rows_2d[0])
    start_col_l = _col_letter(start_col)
    end_col_l = _col_letter(start_col + num_cols - 1)

    for offset in range(0, len(rows_2d), chunk_rows):
        chunk = rows_2d[offset : offset + chunk_rows]
        r1 = start_row + offset
        r2 = r1 + len(chunk) - 1
        rng = sheet[f"{start_col_l}{r1}:{end_col_l}{r2}"]
        rng.formula2 = chunk
        if number_format:
            rng.number_format = number_format
        await book.flush()


async def _write_value_chunks(
    sheet: xw.Sheet,
    start_row: int,
    start_col: int,
    rows_2d: list[list],
    book: xw.BookAsync,
    number_format: str | None = None,
    chunk_rows: int = FORMULA_CHUNK_ROWS,
) -> None:
    if not rows_2d:
        return
    num_cols = len(rows_2d[0])
    start_col_l = _col_letter(start_col)
    end_col_l = _col_letter(start_col + num_cols - 1)

    for offset in range(0, len(rows_2d), chunk_rows):
        chunk = rows_2d[offset : offset + chunk_rows]
        r1 = start_row + offset
        r2 = r1 + len(chunk) - 1
        rng = sheet[f"{start_col_l}{r1}:{end_col_l}{r2}"]
        rng.value = chunk
        if number_format:
            rng.number_format = number_format
        await book.flush()


def _parse_label_from_filename(filename: str) -> int | None:
    stem = PurePosixPath(filename).stem
    if "_" not in stem:
        return None
    prefix = stem.split("_", 1)[0].strip()
    if prefix.isdigit():
        val = int(prefix)
        if 0 <= val <= 9:
            return val
    return None


def _classify_split_from_parts(dir_parts: tuple[str, ...]) -> str | None:
    for part in reversed(dir_parts):
        low = part.lower()
        if low in ("train", "training"):
            return "train"
        if low in ("test", "testing"):
            return "test"
    return None


def _image_bytes_to_pixels(raw_bytes: bytes, n: int) -> list[float]:
    with Image.open(io.BytesIO(raw_bytes)) as raw:
        img = ImageOps.exif_transpose(raw)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            img = Image.alpha_composite(bg, rgba).convert("L")
        else:
            img = img.convert("L")

        resized = img.resize((n, n), Image.Resampling.LANCZOS)
        arr = np.asarray(resized, dtype=np.float64) / 255.0
        return np.round(arr, 6).ravel().tolist()


def _one_hot(label: int) -> list[int]:
    vec = [0] * 10
    vec[label] = 1
    return vec


async def _ensure_sheets(book: xw.BookAsync) -> tuple[xw.Sheet, xw.Sheet, xw.Sheet]:
    existing = {s.name for s in book.sheets}
    created = False

    if VIEWER_SHEET not in existing:
        viewer = book.sheets.add(VIEWER_SHEET, before=book.sheets[0])
        _init_viewer_layout(viewer, DEFAULT_N)
        created = True
    else:
        viewer = book.sheets[VIEWER_SHEET]

    if TRAIN_SHEET not in existing:
        train_sh = book.sheets.add(TRAIN_SHEET, after=viewer)
        _init_data_sheet_headers(train_sh, DEFAULT_N)
        created = True
    else:
        train_sh = book.sheets[TRAIN_SHEET]

    if TEST_SHEET not in existing:
        test_sh = book.sheets.add(TEST_SHEET, after=train_sh)
        _init_data_sheet_headers(test_sh, DEFAULT_N)
        created = True
    else:
        test_sh = book.sheets[TEST_SHEET]

    if created:
        await book.flush()

    return viewer, train_sh, test_sh


def _init_viewer_layout(viewer: xw.Sheet, n: int) -> None:
    viewer["A1"].value = "MNIST Dataset Studio"
    viewer["A1"].font.bold = True
    viewer["A1"].font.size = 13

    labels = [
        ["Grid Size (N)"],
        ["N Lock Status"],
        ["Train per Digit (0=All)"],
        ["Test per Digit (0=All)"],
        ["Shuffle Seed"],
        ["View Split"],
        ["Sample Index"],
        ["Train Samples"],
        ["Test Samples"],
        ["Filename"],
        ["True Label (0–9)"],
        ["One-Hot Target"],
    ]
    viewer["A2:A13"].value = labels
    viewer["A2:A13"].font.bold = True
    viewer["A:A"].column_width = 145
    viewer["B:B"].column_width = 190
    viewer["C:C"].column_width = 20

    viewer["B2"].value = n
    viewer["B2"].number_format = "0"
    _set_n_unlocked_state(viewer)

    viewer["B4"].value = DEFAULT_TRAIN_PER_DIGIT
    viewer["B5"].value = DEFAULT_TEST_PER_DIGIT
    viewer["B6"].value = DEFAULT_SEED
    viewer["B4:B6"].number_format = "0"
    viewer["B4:B6"].color = "#ffffff"

    viewer["B7"].value = "Train"
    viewer["B7"].color = "#ffffff"
    viewer["B7"].data_validation.set_list(["Train", "Test"], in_cell_dropdown=True)

    viewer["B8"].value = 1
    viewer["B8"].number_format = "0"
    viewer["B8"].color = "#ffffff"

    viewer["B9"].value = 0
    viewer["B10"].value = 0
    viewer["B9:B10"].number_format = "0"

    viewer["B11:B13"].value = [[""], [""], [""]]
    viewer["B2:B13"].font.size = 10

    _format_viewer_grid(viewer, n)


def _init_data_sheet_headers(sheet: xw.Sheet, n: int) -> None:
    meta_headers = ["Sample_Idx", "Filename", "Label", *[f"y_{d}" for d in range(10)]]
    pixel_headers = [f"p_{i}" for i in range(n * n)]
    all_headers = meta_headers + pixel_headers

    last_col = _col_letter(len(all_headers))
    hdr_rng = sheet[f"A1:{last_col}1"]
    hdr_rng.value = [all_headers]
    hdr_rng.font.bold = True
    hdr_rng.color = "#1e293b"
    hdr_rng.font.color = "#ffffff"

    sheet["A:A"].column_width = 70
    sheet["B:B"].column_width = 120
    sheet["C:C"].column_width = 50


def _set_n_unlocked_state(viewer: xw.Sheet) -> None:
    n_cell = viewer["B2"]
    n_cell.color = "#ffffff"
    n_cell.font.color = "#111827"
    n_cell.font.bold = True
    n_cell.data_validation.set_whole_number("between", 1, MAX_N)

    status = viewer["B3"]
    status.value = f"UNLOCKED (Set 1–{MAX_N})"
    status.color = "#dcfce7"
    status.font.color = "#166534"
    status.font.bold = True


def _set_n_locked_state(viewer: xw.Sheet, locked_n: int) -> None:
    n_cell = viewer["B2"]
    n_cell.value = locked_n
    n_cell.color = "#e5e7eb"
    n_cell.font.color = "#4b5563"
    n_cell.font.bold = True
    n_cell.data_validation.set_whole_number("equal_to", locked_n)

    status = viewer["B3"]
    status.value = f"LOCKED at N={locked_n} (Clear dataset to change)"
    status.color = "#fef3c7"
    status.font.color = "#92400e"
    status.font.bold = True


def _format_viewer_grid(viewer: xw.Sheet, n: int, clear_prev_n: int | None = None) -> None:
    if clear_prev_n and clear_prev_n > 0:
        old_rng = viewer.range((2, 4), (1 + clear_prev_n, 3 + clear_prev_n))
        old_rng.clear()

    grid_rng = viewer.range((2, 4), (1 + n, 3 + n))
    grid_rng.conditional_formats.clear()
    grid_rng.row_height = VIEWER_CELL_PTS
    grid_rng.column_width = VIEWER_CELL_PTS
    grid_rng.number_format = "0.00"
    grid_rng.font.size = 7
    grid_rng.font.color = "#3b82f6"
    grid_rng.conditional_formats.add_color_scale(
        ["#000000", "#ffffff"],
        thresholds=[0, 1],
        threshold_type="number",
    )


def _apply_viewer_formulas(viewer: xw.Sheet, n: int, train_count: int, test_count: int) -> None:
    last_px_col = _col_letter(13 + n * n)

    if train_count == 0 and test_count == 0:
        viewer["B11:B13"].value = [[""], [""], [""]]
        viewer["D2"].value = ""
        return

    def _pick_expr(train_expr: str | None, test_expr: str | None) -> str:
        if train_expr and test_expr:
            return f'=IFERROR(IF($B$7="Train", {train_expr}, {test_expr}), "")'
        if train_expr:
            return f'=IFERROR(IF($B$7="Train", {train_expr}, ""), "")'
        return f'=IFERROR(IF($B$7="Test", {test_expr}, ""), "")'

    tr_end = 1 + train_count
    te_end = 1 + test_count

    viewer["B11"].formula2 = _pick_expr(
        f"INDEX(Train_Data!$B$2:$B${tr_end}, $B$8)" if train_count > 0 else None,
        f"INDEX(Test_Data!$B$2:$B${te_end}, $B$8)" if test_count > 0 else None,
    )
    viewer["B12"].formula2 = _pick_expr(
        f"INDEX(Train_Data!$C$2:$C${tr_end}, $B$8)" if train_count > 0 else None,
        f"INDEX(Test_Data!$C$2:$C${te_end}, $B$8)" if test_count > 0 else None,
    )
    viewer["B13"].formula2 = _pick_expr(
        f'TEXTJOIN(" ", FALSE, INDEX(Train_Data!$D$2:$M${tr_end}, $B$8, 0))' if train_count > 0 else None,
        f'TEXTJOIN(" ", FALSE, INDEX(Test_Data!$D$2:$M${te_end}, $B$8, 0))' if test_count > 0 else None,
    )
    viewer["D2"].formula2 = _pick_expr(
        f"WRAPROWS(INDEX(Train_Data!$N$2:${last_px_col}${tr_end}, $B$8, 0), $B$2)" if train_count > 0 else None,
        f"WRAPROWS(INDEX(Test_Data!$N$2:${last_px_col}${te_end}, $B$8, 0), $B$2)" if test_count > 0 else None,
    )


async def _get_data_counts_and_n(train_sh: xw.Sheet, test_sh: xw.Sheet) -> tuple[int, int, int | None]:
    tr_col = await train_sh["A1"].get_expanded_range("down")
    te_col = await test_sh["A1"].get_expanded_range("down")
    tr_count = max(0, tr_col.last_cell.row - 1)
    te_count = max(0, te_col.last_cell.row - 1)

    locked_n = None
    ref_sh = train_sh if tr_count > 0 else (test_sh if te_count > 0 else None)
    if ref_sh is not None:
        hdr_px = await ref_sh["N1"].get_expanded_range("right")
        px_count = hdr_px.columns.count
        if px_count > 0:
            locked_n = int(round(math.sqrt(px_count)))

    return tr_count, te_count, locked_n


def _discover_sources() -> tuple[str, dict[str, dict[int, list]]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, dict[int, list]] = {
        "train": {d: [] for d in range(10)},
        "test": {d: [] for d in range(10)},
    }

    zips = sorted(p for p in DATA_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".zip")
    if zips:
        zip_path = zips[0]
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                p = PurePosixPath(info.filename)
                if "__MACOSX" in p.parts or p.name.startswith("."):
                    continue
                if p.suffix.lower() not in VALID_EXTS:
                    continue
                split = _classify_split_from_parts(p.parts[:-1])
                label = _parse_label_from_filename(p.name)
                if split and label is not None:
                    grouped[split][label].append(("zip", zip_path, info.filename, p.name, label))
        return f"ZIP ({zip_path.name})", grouped

    for p in DATA_DIR.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(DATA_DIR)
        if rel.parts and rel.parts[0] == "personal":
            continue
        if "__MACOSX" in rel.parts or p.name.startswith("."):
            continue
        if p.suffix.lower() not in VALID_EXTS:
            continue
        split = _classify_split_from_parts(rel.parts[:-1])
        label = _parse_label_from_filename(p.name)
        if split and label is not None:
            grouped[split][label].append(("fs", p, None, p.name, label))

    return "Folders (/data/train & /data/test)", grouped


def _sample_split(buckets: dict[int, list], per_digit: int, rng: random.Random, shuffle_all: bool) -> list[tuple]:
    chosen = []
    for d in range(10):
        items = sorted(buckets[d], key=lambda item: item[3])
        if per_digit > 0 and len(items) > per_digit:
            items = rng.sample(items, per_digit)
        chosen.extend(items)

    if shuffle_all:
        rng.shuffle(chosen)
    else:
        chosen.sort(key=lambda item: (item[4], item[3]))
    return chosen


async def _write_split_rows(sheet: xw.Sheet, items: list[tuple], n: int, book: xw.BookAsync) -> None:
    if not items:
        return

    zf = zipfile.ZipFile(items[0][1], "r") if items[0][0] == "zip" else None
    try:
        for start in range(0, len(items), BATCH_SIZE):
            batch = items[start : start + BATCH_SIZE]
            rows = []
            for offset, item in enumerate(batch):
                src_type, src_path, zip_member, fname, label = item
                idx = start + offset + 1
                raw_bytes = zf.read(zip_member) if src_type == "zip" else src_path.read_bytes()
                pixels = _image_bytes_to_pixels(raw_bytes, n)
                rows.append([idx, fname, label, *_one_hot(label), *pixels])

            row_start = 2 + start
            row_end = row_start + len(rows) - 1
            last_col = _col_letter(13 + n * n)
            sheet[f"A{row_start}:{last_col}{row_end}"].value = rows
            await book.flush()
    finally:
        if zf is not None:
            zf.close()


# ---------------------------------------------------------------------------
# Helpers (Config, Max-Capacity Layers, Momentum, Draw_Pad 28x28 -> NxN)
# ---------------------------------------------------------------------------

def _init_config_sheet(config_sh: xw.Sheet) -> None:
    config_sh["A1"].value = "Neural Network Config (Live Configurable in Excel!)"
    config_sh["A1"].font.bold = True
    config_sh["A1"].font.size = 13

    labels = [
        ["Grid Size (N)"],
        ["Input Features (N^2)"],
        [f"Active Batch Size (1–{MAX_BATCH})"],
        [f"Active Hidden Depth (0–{MAX_DEPTH})"],
        [f"Active Hidden Width (1–{MAX_WIDTH})"],
        ["Hidden Residuals Enabled"],
        ["Steps per F9 (Baked on Export)"],
        ["Weight Init Seed"],
        ["Learning Rate"],
        ["Gradient Clip"],
        ["Mode"],
        ["Active Parameters"],
        ["Step"],
        ["Train Batch Loss"],
        ["Train Batch Accuracy"],
        ["Test Loss"],
        ["Test Accuracy"],
        ["Momentum (Beta, 0–0.99)"],
        ["Weight Decay (L2 Lambda)"],
    ]
    config_sh["A2:A20"].value = labels
    config_sh["A2:A20"].font.bold = True
    config_sh["A:A"].column_width = 195
    config_sh["B:B"].column_width = 120
    config_sh["C:C"].column_width = 20

    config_sh["B2"].formula2 = f"={VIEWER_SHEET}!B2"
    config_sh["B3"].formula2 = "=B2*B2"
    config_sh["B4"].value = DEFAULT_BATCH_SIZE
    config_sh["B5"].value = DEFAULT_HIDDEN_DEPTH
    config_sh["B6"].value = DEFAULT_HIDDEN_WIDTH
    config_sh["B7"].value = DEFAULT_USE_RESIDUALS
    config_sh["B8"].value = DEFAULT_STEPS_PER_F9
    config_sh["B9"].value = DEFAULT_INIT_SEED
    config_sh["B10"].value = DEFAULT_LR
    config_sh["B11"].value = DEFAULT_GRAD_CLIP
    config_sh["B12"].value = "RESET"
    config_sh["B13"].formula2 = "=B3*B6+B6+B5*(B6*B6+B6)+B6*10+10"
    config_sh["B14"].value = 0
    config_sh["B15:B18"].value = [[""], [""], [""], [""]]
    config_sh["B19"].value = DEFAULT_MOMENTUM
    config_sh["B20"].value = DEFAULT_WEIGHT_DECAY

    config_sh["B2:B9"].number_format = "0"
    config_sh["B10:B11"].number_format = "0.0000"
    config_sh["B13:B14"].number_format = "#,##0"
    config_sh["B15"].number_format = "0.0000"
    config_sh["B16"].number_format = "0.0%"
    config_sh["B17"].number_format = "0.0000"
    config_sh["B18"].number_format = "0.0%"
    config_sh["B19:B20"].number_format = "0.0000"

    config_sh["B4:B12"].color = "#ffffff"
    config_sh["B14"].color = "#ffffff"
    config_sh["B19:B20"].color = "#ffffff"
    config_sh["B2:B3"].color = "#f1f5f9"
    config_sh["B13"].color = "#f1f5f9"
    config_sh["B15:B18"].color = "#f1f5f9"

    _apply_config_validations_and_headers(config_sh)


def _apply_config_validations_and_headers(config_sh: xw.Sheet) -> None:
    config_sh["A4:A7"].value = [
        [f"Active Batch Size (1–{MAX_BATCH})"],
        [f"Active Hidden Depth (0–{MAX_DEPTH})"],
        [f"Active Hidden Width (1–{MAX_WIDTH})"],
        ["Hidden Residuals Enabled"],
    ]
    config_sh["A13:A20"].value = [
        ["Active Parameters"],
        ["Step"],
        ["Train Batch Loss"],
        ["Train Batch Accuracy"],
        ["Test Loss"],
        ["Test Accuracy"],
        ["Momentum (Beta, 0–0.99)"],
        ["Weight Decay (L2 Lambda)"],
    ]
    config_sh["A4:A20"].font.bold = True

    config_sh["B4"].data_validation.set_whole_number("between", 1, MAX_BATCH)
    config_sh["B5"].data_validation.set_whole_number("between", 0, MAX_DEPTH)
    config_sh["B6"].data_validation.set_whole_number("between", 1, MAX_WIDTH)
    config_sh["B7"].data_validation.set_list(["TRUE", "FALSE"], in_cell_dropdown=True)
    config_sh["B8"].data_validation.set_whole_number("between", 1, 1000)
    config_sh["B12"].data_validation.set_list(["RESET", "TRAIN", "PAUSE"], in_cell_dropdown=True)
    config_sh["B19"].data_validation.set_decimal("between", 0.0, 0.99)
    config_sh["B20"].data_validation.set_decimal("between", 0.0, 0.1)

    config_sh["B13"].formula2 = "=B3*B6+B6+B5*(B6*B6+B6)+B6*10+10"
    config_sh["B13:B14"].number_format = "#,##0"
    config_sh["B15"].number_format = "0.0000"
    config_sh["B16"].number_format = "0.0%"
    config_sh["B17"].number_format = "0.0000"
    config_sh["B18"].number_format = "0.0%"
    config_sh["B19:B20"].number_format = "0.0000"
    config_sh["B15:B18"].color = "#f1f5f9"
    config_sh["B19:B20"].color = "#ffffff"

    map_headers = [[
        "Layer_Idx", "Layer_Name", "Role", "Status",
        "Max_In", "Max_Out", "Max_Params", "W_Range", "b_Range", "Z_Range", "A_Range",
    ]]
    config_sh["D1:N1"].value = map_headers
    config_sh["D1:N1"].font.bold = True
    config_sh["D1:N1"].color = "#1e293b"
    config_sh["D1:N1"].font.color = "#ffffff"
    config_sh["D:D"].column_width = 60
    config_sh["E:E"].column_width = 115
    config_sh["F:F"].column_width = 95
    config_sh["G:G"].column_width = 85
    config_sh["H:J"].column_width = 70
    config_sh["K:N"].column_width = 100


def _parse_bool(val, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    return str(val).strip().lower() in ("true", "1", "yes")


def _build_max_layer_specs(n_in: int) -> list[dict]:
    specs = [
        {
            "idx": 0,
            "name": "L0_InputResize",
            "role": "Input Resize",
            "kind": "input",
            "in_dim": n_in,
            "out_dim": MAX_WIDTH,
            "init_std": math.sqrt(2.0 / n_in),
        }
    ]
    for i in range(1, MAX_DEPTH + 1):
        specs.append(
            {
                "idx": i,
                "name": f"L{i}_ResHidden",
                "role": "Hidden Block",
                "kind": "hidden",
                "in_dim": MAX_WIDTH,
                "out_dim": MAX_WIDTH,
                "init_std": math.sqrt(1.0 / MAX_WIDTH),
            }
        )
    specs.append(
        {
            "idx": MAX_DEPTH + 1,
            "name": f"L{MAX_DEPTH + 1}_OutputResize",
            "role": "Output Resize",
            "kind": "output",
            "in_dim": MAX_WIDTH,
            "out_dim": 10,
            "init_std": math.sqrt(1.0 / MAX_WIDTH),
        }
    )

    cur_row = 2
    for spec in specs:
        in_dim = spec["in_dim"]
        out_dim = spec["out_dim"]
        last_col = _col_letter(1 + out_dim)
        spec["hdr_row"] = cur_row
        spec["col_hdr_row"] = cur_row + 1
        spec["w_start"] = cur_row + 2
        spec["w_end"] = spec["w_start"] + in_dim - 1
        spec["b_row"] = spec["w_end"] + 1
        spec["last_col"] = last_col
        spec["w_range"] = f"B{spec['w_start']}:{last_col}{spec['w_end']}"
        spec["b_range"] = f"B{spec['b_row']}:{last_col}{spec['b_row']}"
        spec["params"] = in_dim * out_dim + out_dim
        cur_row = spec["b_row"] + 2

    return specs


def _weight_reset_expr(spec: dict, addr: str) -> str:
    if spec["kind"] == "hidden":
        return f"{INIT_WEIGHTS_SHEET}!{addr}*SQRT(IF({CONFIG_SHEET}!$B$7, 1, 2)*{MAX_WIDTH}/{CONFIG_SHEET}!$B$6)"
    if spec["kind"] == "output":
        return f"{INIT_WEIGHTS_SHEET}!{addr}*SQRT({MAX_WIDTH}/{CONFIG_SHEET}!$B$6)"
    return f"{INIT_WEIGHTS_SHEET}!{addr}"


def _compute_forward_layout(n_in: int, specs: list[dict]) -> dict:
    last_px_col = _col_letter(13 + n_in)
    in_start = 7
    in_end = in_start + MAX_BATCH - 1
    x_rng = f"N{in_start}:{last_px_col}{in_end}"
    y_rng = f"D{in_start}:M{in_end}"

    cur_row = in_end + 2
    hidden_blocks = []
    prev_act_rng = x_rng

    for spec in specs[:-1]:
        out_dim = spec["out_dim"]
        last_w_col = _col_letter(1 + out_dim)

        z_hdr = cur_row
        z_col_hdr = z_hdr + 1
        z_start = z_hdr + 2
        z_end = z_start + MAX_BATCH - 1

        a_hdr = z_end + 2
        a_col_hdr = a_hdr + 1
        a_start = a_hdr + 2
        a_end = a_start + MAX_BATCH - 1

        z_rng = f"B{z_start}:{last_w_col}{z_end}"
        a_rng = f"B{a_start}:{last_w_col}{a_end}"

        hidden_blocks.append({
            "spec": spec,
            "prev_act_rng": prev_act_rng,
            "z_hdr": z_hdr,
            "z_col_hdr": z_col_hdr,
            "z_start": z_start,
            "z_end": z_end,
            "z_rng": z_rng,
            "a_hdr": a_hdr,
            "a_col_hdr": a_col_hdr,
            "a_start": a_start,
            "a_end": a_end,
            "a_rng": a_rng,
            "last_w_col": last_w_col,
        })
        prev_act_rng = a_rng
        cur_row = a_end + 2

    l_hdr = cur_row
    l_col_hdr = l_hdr + 1
    l_start = l_hdr + 2
    l_end = l_start + MAX_BATCH - 1

    e_hdr = l_end + 2
    e_col_hdr = e_hdr + 1
    e_start = e_hdr + 2
    e_end = e_start + MAX_BATCH - 1

    p_hdr = e_end + 2
    p_col_hdr = p_hdr + 1
    p_start = p_hdr + 2
    p_end = p_start + MAX_BATCH - 1

    return {
        "in_start": in_start,
        "in_end": in_end,
        "last_px_col": last_px_col,
        "x_rng": x_rng,
        "y_rng": y_rng,
        "hidden_blocks": hidden_blocks,
        "last_hidden_act_rng": prev_act_rng,
        "l_hdr": l_hdr,
        "l_col_hdr": l_col_hdr,
        "l_start": l_start,
        "l_end": l_end,
        "logits_rng": f"B{l_start}:K{l_end}",
        "e_hdr": e_hdr,
        "e_col_hdr": e_col_hdr,
        "e_start": e_start,
        "e_end": e_end,
        "p_hdr": p_hdr,
        "p_col_hdr": p_col_hdr,
        "p_start": p_start,
        "p_end": p_end,
        "probs_rng": f"B{p_start}:K{p_end}",
    }


def _compute_backprop_layout(specs: list[dict]) -> dict:
    cur_row = 3
    dz_out_hdr = cur_row
    dz_out_col = cur_row + 1
    dz_out_start = cur_row + 2
    dz_out_end = dz_out_start + MAX_BATCH - 1
    dz_out_rng = f"B{dz_out_start}:K{dz_out_end}"
    cur_row = dz_out_end + 2

    rev_blocks = []
    for idx in range(len(specs) - 2, -1, -1):
        spec = specs[idx]
        out_dim = spec["out_dim"]
        last_w_col = _col_letter(1 + out_dim)

        da_hdr = cur_row
        da_col = cur_row + 1
        da_start = cur_row + 2
        da_end = da_start + MAX_BATCH - 1
        da_rng = f"B{da_start}:{last_w_col}{da_end}"

        dz_hdr = da_end + 2
        dz_col = dz_hdr + 1
        dz_start = dz_hdr + 2
        dz_end = dz_start + MAX_BATCH - 1
        dz_rng = f"B{dz_start}:{last_w_col}{dz_end}"

        rev_blocks.append({
            "idx": idx,
            "spec": spec,
            "last_w_col": last_w_col,
            "da_hdr": da_hdr,
            "da_col": da_col,
            "da_start": da_start,
            "da_end": da_end,
            "da_rng": da_rng,
            "dz_hdr": dz_hdr,
            "dz_col": dz_col,
            "dz_start": dz_start,
            "dz_end": dz_end,
            "dz_rng": dz_rng,
        })
        cur_row = dz_end + 2

    da_by_idx = {b["idx"]: b["da_rng"] for b in rev_blocks}
    dz_by_idx = {b["idx"]: b["dz_rng"] for b in rev_blocks}
    dz_by_idx[len(specs) - 1] = dz_out_rng

    raw_grad_blocks = []
    for spec in specs:
        in_dim = spec["in_dim"]
        last_col = spec["last_col"]

        hdr_row = cur_row
        col_hdr_row = cur_row + 1
        dw_start = cur_row + 2
        dw_end = dw_start + in_dim - 1
        db_row = dw_end + 1

        raw_grad_blocks.append({
            "spec": spec,
            "hdr_row": hdr_row,
            "col_hdr_row": col_hdr_row,
            "dw_start": dw_start,
            "dw_end": dw_end,
            "db_row": db_row,
            "last_col": last_col,
            "dw_range": f"B{dw_start}:{last_col}{dw_end}",
            "db_range": f"B{db_row}:{last_col}{db_row}",
        })
        cur_row = db_row + 2

    return {
        "dz_out_hdr": dz_out_hdr,
        "dz_out_col": dz_out_col,
        "dz_out_start": dz_out_start,
        "dz_out_end": dz_out_end,
        "dz_out_rng": dz_out_rng,
        "rev_blocks": rev_blocks,
        "da_by_idx": da_by_idx,
        "dz_by_idx": dz_by_idx,
        "raw_grad_blocks": raw_grad_blocks,
    }


def _compute_validation_layout(n_in: int, te_count: int, specs: list[dict]) -> dict:
    last_px_col = _col_letter(13 + n_in)
    te_end = 1 + te_count
    test_x_rng = f"{TEST_SHEET}!$N$2:${last_px_col}${te_end}"

    cur_row = 17
    hidden_blocks = []
    prev_act_rng = test_x_rng

    for spec in specs[:-1]:
        out_dim = spec["out_dim"]
        last_w_col = _col_letter(1 + out_dim)

        z_hdr = cur_row
        z_col_hdr = z_hdr + 1
        z_start = z_hdr + 2
        z_end = z_start + te_count - 1

        a_hdr = z_end + 2
        a_col_hdr = a_hdr + 1
        a_start = a_hdr + 2
        a_end = a_start + te_count - 1

        z_rng = f"B{z_start}:{last_w_col}{z_end}"
        a_rng = f"B{a_start}:{last_w_col}{a_end}"

        hidden_blocks.append({
            "spec": spec,
            "prev_act_rng": prev_act_rng,
            "z_hdr": z_hdr,
            "z_col_hdr": z_col_hdr,
            "z_start": z_start,
            "z_end": z_end,
            "z_rng": z_rng,
            "a_hdr": a_hdr,
            "a_col_hdr": a_col_hdr,
            "a_start": a_start,
            "a_end": a_end,
            "a_rng": a_rng,
            "last_w_col": last_w_col,
        })
        prev_act_rng = a_rng
        cur_row = a_end + 2

    l_hdr = cur_row
    l_col_hdr = l_hdr + 1
    l_start = l_hdr + 2
    l_end = l_start + te_count - 1

    return {
        "te_count": te_count,
        "te_end": te_end,
        "test_x_rng": test_x_rng,
        "hidden_blocks": hidden_blocks,
        "last_hidden_act_rng": prev_act_rng,
        "l_hdr": l_hdr,
        "l_col_hdr": l_col_hdr,
        "l_start": l_start,
        "l_end": l_end,
        "logits_rng": f"B{l_start}:K{l_end}",
    }


def _compute_drawpad_layout(n: int, specs: list[dict]) -> dict:
    """28x28 Drawing Canvas -> Thickened 28x28 -> Auto-Center & Scale -> NxN Preview -> MLP."""
    m = PAD_CANVAS_SIZE  # 28
    n_in = n * n

    canvas_start_row = 4
    canvas_start_col = 2  # B
    canvas_end_row = canvas_start_row + m - 1  # 31
    canvas_end_col = canvas_start_col + m - 1  # 29 (AC)

    preview_start_col = canvas_end_col + 2     # 31 (AE)
    preview_end_col = preview_start_col + n - 1
    preview_end_row = canvas_start_row + n - 1

    pred_col = preview_end_col + 2
    smooth_cell_ref = f"${_col_letter(pred_col + 1)}$2"
    autoscale_cell_ref = f"${_col_letter(pred_col + 1)}$3"

    # Metrics block tucked cleanly under Preview (cols AE:AF, below preview_end_row)
    metrics_col_lbl = _col_letter(preview_start_col)
    metrics_col_val = _col_letter(preview_start_col + 1)
    metrics_start_row = preview_end_row + 2

    # Below 28x28 Canvas (Row 33+)
    raw_hdr = canvas_end_row + 2               # 33
    raw_start = raw_hdr + 1                    # 34
    raw_end = raw_start + m - 1                # 61
    # Row profile beside Raw_28x28 in AE..AH (cols 31..34): row_sum, min_r_h, max_r_h, r_idx
    row_sum_col = _col_letter(preview_start_col)
    min_r_col = _col_letter(preview_start_col + 1)
    max_r_col = _col_letter(preview_start_col + 2)
    r_idx_col = _col_letter(preview_start_col + 3)

    # Col profile right below Raw_28x28 (Rows 62..65, cols B..AC)
    col_sum_row = raw_end + 1
    min_col_row = raw_end + 2
    max_col_row = raw_end + 3
    c_idx_row = raw_end + 4

    # Thickened 28x28
    thick_hdr = c_idx_row + 2
    thick_start = thick_hdr + 1
    thick_end = thick_start + m - 1

    # Resampling coordinate tables (Src_R, Src_C) below Thickened 28x28
    src_r_hdr = thick_end + 2
    src_r_start = src_r_hdr + 1
    src_r_end = src_r_start + n - 1

    src_c_hdr = src_r_end + 2
    src_c_start = src_c_hdr + 1
    src_c_end = src_c_start + n - 1

    # Flattened 1 x N^2 Input Vector
    flat_hdr = src_c_end + 2
    flat_row = flat_hdr + 1
    flat_last_col = _col_letter(1 + n_in)
    flat_rng = f"B{flat_row}:{flat_last_col}{flat_row}"

    cur_row = flat_row + 2
    hidden_blocks = []
    prev_act_rng = flat_rng
    for spec in specs[:-1]:
        out_dim = spec["out_dim"]
        last_w_col = _col_letter(1 + out_dim)
        z_hdr = cur_row
        z_row = cur_row + 1
        a_hdr = z_row + 2
        a_row = a_hdr + 1
        z_rng = f"B{z_row}:{last_w_col}{z_row}"
        a_rng = f"B{a_row}:{last_w_col}{a_row}"
        hidden_blocks.append({
            "spec": spec,
            "prev_act_rng": prev_act_rng,
            "z_hdr": z_hdr,
            "z_row": z_row,
            "z_rng": z_rng,
            "a_hdr": a_hdr,
            "a_row": a_row,
            "a_rng": a_rng,
            "last_w_col": last_w_col,
        })
        prev_act_rng = a_rng
        cur_row = a_row + 2

    l_hdr = cur_row
    l_row = l_hdr + 1
    e_hdr = l_row + 2
    e_row = e_hdr + 1
    p_hdr = e_row + 2
    p_row = p_hdr + 1

    return {
        "m": m,
        "n": n,
        "n_in": n_in,
        "canvas_start_row": canvas_start_row,
        "canvas_start_col": canvas_start_col,
        "canvas_end_row": canvas_end_row,
        "canvas_end_col": canvas_end_col,
        "canvas_end_col_l": _col_letter(canvas_end_col),
        "canvas_rng": f"B{canvas_start_row}:{_col_letter(canvas_end_col)}{canvas_end_row}",
        "preview_start_col": preview_start_col,
        "preview_end_col": preview_end_col,
        "preview_end_row": preview_end_row,
        "preview_rng": f"{_col_letter(preview_start_col)}{canvas_start_row}:{_col_letter(preview_end_col)}{preview_end_row}",
        "pred_col": pred_col,
        "smooth_cell_ref": smooth_cell_ref,
        "autoscale_cell_ref": autoscale_cell_ref,
        "metrics_col_lbl": metrics_col_lbl,
        "metrics_col_val": metrics_col_val,
        "metrics_start_row": metrics_start_row,
        "raw_hdr": raw_hdr,
        "raw_start": raw_start,
        "raw_end": raw_end,
        "row_sum_col": row_sum_col,
        "min_r_col": min_r_col,
        "max_r_col": max_r_col,
        "r_idx_col": r_idx_col,
        "col_sum_row": col_sum_row,
        "min_col_row": min_col_row,
        "max_col_row": max_col_row,
        "c_idx_row": c_idx_row,
        "thick_hdr": thick_hdr,
        "thick_start": thick_start,
        "thick_end": thick_end,
        "src_r_hdr": src_r_hdr,
        "src_r_start": src_r_start,
        "src_r_end": src_r_end,
        "src_c_hdr": src_c_hdr,
        "src_c_start": src_c_start,
        "src_c_end": src_c_end,
        "flat_hdr": flat_hdr,
        "flat_row": flat_row,
        "flat_last_col": flat_last_col,
        "flat_rng": flat_rng,
        "hidden_blocks": hidden_blocks,
        "last_hidden_act_rng": prev_act_rng,
        "l_hdr": l_hdr,
        "l_row": l_row,
        "logits_rng": f"B{l_row}:K{l_row}",
        "e_hdr": e_hdr,
        "e_row": e_row,
        "p_hdr": p_hdr,
        "p_row": p_row,
        "probs_rng": f"B{p_row}:K{p_row}",
    }


def _drawpad_thicken_formula(r_off: int, c_off: int, m: int, raw_start: int, smooth_cell_ref: str) -> str:
    """28x28 stroke thickening formula: keeps solid 1.0 stroke core and adds soft ~0.45-0.81 shoulders."""
    center = f"{_col_letter(2 + c_off)}{raw_start + r_off}"
    cardinals = []
    diags = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r_off + dr, c_off + dc
            if 0 <= nr < m and 0 <= nc < m:
                addr = f"{_col_letter(2 + nc)}{raw_start + nr}"
                if dr == 0 or dc == 0:
                    cardinals.append(addr)
                else:
                    diags.append(addr)

    card_sum = "+".join(cardinals) if cardinals else "0"
    diag_sum = "+".join(diags) if diags else "0"
    thickened = f"MIN(1, {center}+0.45*({card_sum})+0.18*({diag_sum}))"
    return f"=IF({smooth_cell_ref}, {thickened}, {center})"


def _drawpad_bilinear_formula(r_off: int, c_off: int, dp: dict) -> str:
    """Bilinear resample from Thickened_28x28 into (r_off, c_off) of Preview N x N."""
    m = dp["m"]
    ts, te = dp["thick_start"], dp["thick_end"]
    end_c = dp["canvas_end_col_l"]
    sr = dp["src_r_start"] + r_off
    sc = dp["src_c_start"] + c_off
    ink_cell = f"${dp['metrics_col_val']}${dp['metrics_start_row']}"
    tbl = f"$B${ts}:${end_c}${te}"

    p00 = f"IF(AND($D{sr}>=0,$D{sr}<{m},$D{sc}>=0,$D{sc}<{m}),INDEX({tbl},$D{sr}+1,$D{sc}+1),0)"
    p01 = f"IF(AND($D{sr}>=0,$D{sr}<{m},$E{sc}>=0,$E{sc}<{m}),INDEX({tbl},$D{sr}+1,$E{sc}+1),0)"
    p10 = f"IF(AND($E{sr}>=0,$E{sr}<{m},$D{sc}>=0,$D{sc}<{m}),INDEX({tbl},$E{sr}+1,$D{sc}+1),0)"
    p11 = f"IF(AND($E{sr}>=0,$E{sr}<{m},$E{sc}>=0,$E{sc}<{m}),INDEX({tbl},$E{sr}+1,$E{sc}+1),0)"

    return (
        f"=IF({ink_cell}=0, 0, "
        f"(1-$F{sr})*(1-$F{sc})*{p00}+(1-$F{sr})*$F{sc}*{p01}+"
        f"$F{sr}*(1-$F{sc})*{p10}+$F{sr}*$F{sc}*{p11})"
    )


async def _ensure_step2_sheets(book: xw.BookAsync, viewer: xw.Sheet, test_sh: xw.Sheet) -> tuple[xw.Sheet, xw.Sheet, xw.Sheet]:
    existing = {s.name for s in book.sheets}
    created = False

    if CONFIG_SHEET not in existing:
        config_sh = book.sheets.add(CONFIG_SHEET, after=viewer)
        _init_config_sheet(config_sh)
        created = True
    else:
        config_sh = book.sheets[CONFIG_SHEET]
        _apply_config_validations_and_headers(config_sh)
        if await config_sh["B14"].get_value() is None:
            config_sh["B14"].value = 0
            config_sh["B14"].color = "#ffffff"
        if await config_sh["B19"].get_value() is None:
            config_sh["B19"].value = DEFAULT_MOMENTUM
        if await config_sh["B20"].get_value() is None:
            config_sh["B20"].value = DEFAULT_WEIGHT_DECAY

    if INIT_WEIGHTS_SHEET not in existing:
        init_w_sh = book.sheets.add(INIT_WEIGHTS_SHEET, after=test_sh)
        created = True
    else:
        init_w_sh = book.sheets[INIT_WEIGHTS_SHEET]

    if WEIGHTS_SHEET not in existing:
        weights_sh = book.sheets.add(WEIGHTS_SHEET, after=init_w_sh)
        created = True
    else:
        weights_sh = book.sheets[WEIGHTS_SHEET]

    if created:
        await book.flush()

    return config_sh, init_w_sh, weights_sh


async def _ensure_sheet_after(book: xw.BookAsync, name: str, after_sh: xw.Sheet) -> xw.Sheet:
    existing = {s.name for s in book.sheets}
    if name not in existing:
        sh = book.sheets.add(name, after=after_sh)
        await book.flush()
        return sh
    return book.sheets[name]


async def _read_config_params(config_sh: xw.Sheet) -> tuple[int, int, int, bool, int, int, float, float, float, float]:
    cfg1 = await config_sh["B4:B11"].options(ndim=1).get_value()
    cfg2 = await config_sh["B19:B20"].options(ndim=1).get_value()
    raw_batch, raw_depth, raw_width, raw_res, raw_steps, raw_seed, raw_lr, raw_clip = cfg1
    raw_mom, raw_wd = cfg2

    batch_size = max(1, min(MAX_BATCH, int(raw_batch if raw_batch is not None else DEFAULT_BATCH_SIZE)))
    depth = max(0, min(MAX_DEPTH, int(raw_depth if raw_depth is not None else DEFAULT_HIDDEN_DEPTH)))
    width = max(1, min(MAX_WIDTH, int(raw_width if raw_width is not None else DEFAULT_HIDDEN_WIDTH)))
    use_res = _parse_bool(raw_res, DEFAULT_USE_RESIDUALS)
    steps_f9 = max(1, min(1000, int(raw_steps if raw_steps is not None else DEFAULT_STEPS_PER_F9)))
    init_seed = int(raw_seed if raw_seed is not None else DEFAULT_INIT_SEED)
    lr = float(raw_lr if raw_lr is not None else DEFAULT_LR)
    grad_clip = max(1e-6, float(raw_clip if raw_clip is not None else DEFAULT_GRAD_CLIP))
    momentum = max(0.0, min(0.99, float(raw_mom if raw_mom is not None else DEFAULT_MOMENTUM)))
    weight_decay = max(0.0, min(0.1, float(raw_wd if raw_wd is not None else DEFAULT_WEIGHT_DECAY)))
    return batch_size, depth, width, use_res, steps_f9, init_seed, lr, grad_clip, momentum, weight_decay


async def _build_weights_core(
    book: xw.BookAsync,
    config_sh: xw.Sheet,
    init_w_sh: xw.Sheet,
    weights_sh: xw.Sheet,
    n_in: int,
    init_seed: int,
) -> tuple[list[dict], int]:
    init_w_sh.clear()
    weights_sh.clear()
    old_map = await config_sh["D1"].get_expanded_range("down")
    if old_map.last_cell.row >= 2:
        config_sh[f"D2:N{old_map.last_cell.row}"].clear()

    init_w_sh["A1"].value = f"Initial Base Weights (Max {MAX_DEPTH}x{MAX_WIDTH} — Auto-Scales to Config)"
    init_w_sh["A1"].font.bold = True
    init_w_sh["A1"].font.size = 12
    init_w_sh["A:A"].column_width = 120

    weights_sh["A1"].value = "Live Weights (Scales to Active Width & Residuals on RESET)"
    weights_sh["A1"].font.bold = True
    weights_sh["A1"].font.size = 12
    weights_sh["A:A"].column_width = 120
    await book.flush()

    specs = _build_max_layer_specs(n_in)
    np_rng = np.random.default_rng(init_seed)

    map_rows = []
    total_params = 0

    for idx_pos, spec in enumerate(specs):
        in_dim = spec["in_dim"]
        out_dim = spec["out_dim"]
        std = spec["init_std"]
        last_col = spec["last_col"]
        hdr_row = spec["hdr_row"]
        col_hdr_row = spec["col_hdr_row"]
        w_start = spec["w_start"]
        b_row = spec["b_row"]

        hdr_vals = [[f"{spec['name']} ({spec['role']})", f"Max W: {in_dim}x{out_dim}", f"Max b: 1x{out_dim}"]]
        col_hdrs = [["in \\ out", *[f"u_{j}" for j in range(out_dim)]]]
        row_labels = [[f"in_{i}"] for i in range(in_dim)] + [["bias"]]

        w_vals = np.round(np_rng.normal(0.0, std, size=(in_dim, out_dim)), 6).tolist()
        b_vals = [[0.0] * out_dim]
        spec["w_vals"] = w_vals
        spec["b_vals"] = b_vals

        init_w_sh[f"A{hdr_row}:C{hdr_row}"].value = hdr_vals
        init_w_sh[f"A{hdr_row}:C{hdr_row}"].font.bold = True
        init_w_sh[f"A{hdr_row}:C{hdr_row}"].color = "#e2e8f0"
        init_w_sh[f"A{col_hdr_row}:{last_col}{col_hdr_row}"].value = col_hdrs
        init_w_sh[f"A{col_hdr_row}:{last_col}{col_hdr_row}"].font.bold = True
        init_w_sh[f"A{w_start}:A{b_row}"].value = row_labels
        await book.flush()

        await _write_value_chunks(init_w_sh, w_start, 2, w_vals + b_vals, book, number_format="0.0000")

        weights_sh[f"A{hdr_row}:C{hdr_row}"].value = hdr_vals
        weights_sh[f"A{hdr_row}:C{hdr_row}"].font.bold = True
        weights_sh[f"A{hdr_row}:C{hdr_row}"].color = "#dbeafe"
        weights_sh[f"A{col_hdr_row}:{last_col}{col_hdr_row}"].value = col_hdrs
        weights_sh[f"A{col_hdr_row}:{last_col}{col_hdr_row}"].font.bold = True
        weights_sh[f"A{w_start}:A{b_row}"].value = row_labels
        await book.flush()

        formula_block = [
            [f"={_weight_reset_expr(spec, f'{_col_letter(c)}{r}')}" for c in range(2, 2 + out_dim)]
            for r in range(w_start, b_row + 1)
        ]
        await _write_formula_chunks(weights_sh, w_start, 2, formula_block, book, number_format="0.0000")

        map_r = 2 + idx_pos
        if spec["kind"] == "hidden":
            status_formula = f'=IF(D{map_r}<=$B$5, IF($B$7, "ACTIVE (Res)", "ACTIVE"), "BYPASSED")'
        else:
            status_formula = "ACTIVE"

        total_params += spec["params"]
        map_rows.append([
            spec["idx"],
            spec["name"],
            spec["role"],
            status_formula,
            in_dim,
            out_dim,
            spec["params"],
            spec["w_range"],
            spec["b_range"],
            "",
            "",
        ])

    config_sh[f"D2:N{1 + len(map_rows)}"].formula2 = map_rows
    config_sh[f"J2:J{1 + len(map_rows)}"].number_format = "#,##0"
    await book.flush()
    return specs, total_params


async def _ensure_synced_weights(
    book: xw.BookAsync,
    config_sh: xw.Sheet,
    init_w_sh: xw.Sheet,
    weights_sh: xw.Sheet,
    n_in: int,
    init_seed: int,
) -> list[dict]:
    map_rng = await config_sh["D1"].get_expanded_range("down")
    specs = _build_max_layer_specs(n_in)
    needs_rebuild = True
    if map_rng.last_cell.row == 1 + len(specs):
        rows = await config_sh[f"D2:I{map_rng.last_cell.row}"].options(ndim=2).get_value()
        if (
            len(rows) == len(specs)
            and int(rows[0][4]) == n_in
            and int(rows[0][5]) == MAX_WIDTH
        ):
            needs_rebuild = False

    if needs_rebuild:
        await _build_weights_core(book, config_sh, init_w_sh, weights_sh, n_in, init_seed)
    return specs


async def _build_forward_core(
    book: xw.BookAsync,
    config_sh: xw.Sheet,
    fwd_sh: xw.Sheet,
    tr_count: int,
    n_in: int,
    specs: list[dict],
) -> dict:
    fwd_sh.clear()
    layout = _compute_forward_layout(n_in, specs)

    fwd_sh["A1"].value = f"Forward Pass (Max Capacity: Batch {MAX_BATCH}, Depth {MAX_DEPTH}, Width {MAX_WIDTH})"
    fwd_sh["A1"].font.bold = True
    fwd_sh["A1"].font.size = 13
    fwd_sh["A:A"].column_width = 75

    fwd_sh["A2:E2"].value = [["Step", "Active_Batch", "Train_Samples", "Batch_Loss", "Batch_Accuracy"]]
    fwd_sh["A2:E2"].font.bold = True
    fwd_sh["A2:E2"].color = "#1e293b"
    fwd_sh["A2:E2"].font.color = "#ffffff"
    fwd_sh["A3"].formula2 = f"={CONFIG_SHEET}!B14"
    fwd_sh["B3"].formula2 = f"={CONFIG_SHEET}!B4"
    fwd_sh["C3"].formula2 = f"={VIEWER_SHEET}!B9"
    fwd_sh["A3:C3"].number_format = "0"
    fwd_sh["D3"].number_format = "0.0000"
    fwd_sh["E3"].number_format = "0.0%"

    tr_end_row = 1 + tr_count
    in_start = layout["in_start"]
    in_end = layout["in_end"]
    last_px_col = layout["last_px_col"]

    fwd_sh["A5"].value = f"Batch Input (X: {MAX_BATCH}x{n_in}) & One-Hot Targets (Y: {MAX_BATCH}x10)"
    fwd_sh["A5"].font.bold = True
    fwd_sh["A5"].color = "#e2e8f0"

    in_headers = ["Batch_#", "Train_Idx", "Label", *[f"y_{d}" for d in range(10)], *[f"p_{i}" for i in range(n_in)]]
    fwd_sh[f"A6:{last_px_col}6"].value = [in_headers]
    fwd_sh[f"A6:{last_px_col}6"].font.bold = True

    batch_rows_meta = []
    for k in range(MAX_BATCH):
        r = in_start + k
        batch_rows_meta.append([
            k + 1,
            f"=1+MOD({CONFIG_SHEET}!$B$14*{CONFIG_SHEET}!$B$4+{k}, MAX(1, {VIEWER_SHEET}!$B$9))",
            f"=INDEX({TRAIN_SHEET}!$C$2:$C${tr_end_row}, B{r})",
            f"=INDEX({TRAIN_SHEET}!$D$2:$M${tr_end_row}, B{r}, 0)",
        ])
    fwd_sh[f"A{in_start}:D{in_end}"].formula2 = batch_rows_meta

    x_formulas = [[f"=INDEX({TRAIN_SHEET}!$N$2:${last_px_col}${tr_end_row}, B{in_start + k}, 0)"] for k in range(MAX_BATCH)]
    fwd_sh[f"N{in_start}:N{in_end}"].formula2 = x_formulas
    fwd_sh[f"N{in_start}:{last_px_col}{in_end}"].number_format = "0.00"
    await book.flush()

    layer_fwd_ranges = []
    for b_pos, blk in enumerate(layout["hidden_blocks"]):
        spec = blk["spec"]
        idx = spec["idx"]
        out_dim = spec["out_dim"]
        last_w_col = blk["last_w_col"]
        w_rng = f"{WEIGHTS_SHEET}!{spec['w_range']}"
        b_rng = f"{WEIGHTS_SHEET}!{spec['b_range']}"
        col_hdrs = [["Batch_#", *[f"u_{j}" for j in range(out_dim)]]]
        batch_nums = [[k + 1] for k in range(MAX_BATCH)]

        if spec["kind"] == "hidden":
            fwd_sh[f"A{blk['z_hdr']}"].value = f"{spec['name']} Pre-Activation Z{idx} = MMULT(prev, W) + b + Res*prev"
            z_formula = f"=MMULT({blk['prev_act_rng']}, {w_rng})+{b_rng}+({CONFIG_SHEET}!$B$7*1)*{blk['prev_act_rng']}"
        else:
            fwd_sh[f"A{blk['z_hdr']}"].value = f"{spec['name']} Pre-Activation Z{idx} = MMULT(X, W0) + b0"
            z_formula = f"=MMULT({blk['prev_act_rng']}, {w_rng})+{b_rng}"

        fwd_sh[f"A{blk['z_hdr']}"].font.bold = True
        fwd_sh[f"A{blk['z_hdr']}"].color = "#dbeafe"
        fwd_sh[f"A{blk['z_col_hdr']}:{last_w_col}{blk['z_col_hdr']}"].value = col_hdrs
        fwd_sh[f"A{blk['z_col_hdr']}:{last_w_col}{blk['z_col_hdr']}"].font.bold = True
        fwd_sh[f"A{blk['z_start']}:A{blk['z_end']}"].value = batch_nums

        fwd_sh[f"B{blk['z_start']}"].formula2 = z_formula
        fwd_sh[f"B{blk['z_start']}:{last_w_col}{blk['z_end']}"].number_format = "0.0000"

        if spec["kind"] == "hidden":
            fwd_sh[f"A{blk['a_hdr']}"].value = f"{spec['name']} ReLU/Bypass A{idx}"
            prev_a_start = layout["hidden_blocks"][b_pos - 1]["a_start"]
            act_formulas = [
                [
                    f"=IF({idx}<={CONFIG_SHEET}!$B$5, IF({j}<{CONFIG_SHEET}!$B$6, MAX(0, {_col_letter(2 + j)}{blk['z_start'] + k}), 0), {_col_letter(2 + j)}{prev_a_start + k})"
                    for j in range(out_dim)
                ]
                for k in range(MAX_BATCH)
            ]
        else:
            fwd_sh[f"A{blk['a_hdr']}"].value = f"{spec['name']} ReLU A{idx}"
            act_formulas = [
                [
                    f"=IF({j}<{CONFIG_SHEET}!$B$6, MAX(0, {_col_letter(2 + j)}{blk['z_start'] + k}), 0)"
                    for j in range(out_dim)
                ]
                for k in range(MAX_BATCH)
            ]

        fwd_sh[f"A{blk['a_hdr']}"].font.bold = True
        fwd_sh[f"A{blk['a_hdr']}"].color = "#dcfce7"
        fwd_sh[f"A{blk['a_col_hdr']}:{last_w_col}{blk['a_col_hdr']}"].value = col_hdrs
        fwd_sh[f"A{blk['a_col_hdr']}:{last_w_col}{blk['a_col_hdr']}"].font.bold = True
        fwd_sh[f"A{blk['a_start']}:A{blk['a_end']}"].value = batch_nums

        fwd_sh[f"B{blk['a_start']}:{last_w_col}{blk['a_end']}"].formula2 = act_formulas
        fwd_sh[f"B{blk['a_start']}:{last_w_col}{blk['a_end']}"].number_format = "0.0000"

        layer_fwd_ranges.append([blk["z_rng"], blk["a_rng"]])
        await book.flush()

    out_spec = specs[-1]
    w_out_rng = f"{WEIGHTS_SHEET}!{out_spec['w_range']}"
    b_out_rng = f"{WEIGHTS_SHEET}!{out_spec['b_range']}"
    batch_nums = [[k + 1] for k in range(MAX_BATCH)]
    digit_hdrs = [f"d_{d}" for d in range(10)]

    l_start, l_end = layout["l_start"], layout["l_end"]
    fwd_sh[f"A{layout['l_hdr']}"].value = f"{out_spec['name']} Logits ({MAX_BATCH}x10)"
    fwd_sh[f"A{layout['l_hdr']}"].font.bold = True
    fwd_sh[f"A{layout['l_hdr']}"].color = "#dbeafe"
    fwd_sh[f"A{layout['l_col_hdr']}:M{layout['l_col_hdr']}"].value = [["Batch_#", *digit_hdrs, "", "Max_Logit"]]
    fwd_sh[f"A{layout['l_col_hdr']}:M{layout['l_col_hdr']}"].font.bold = True
    fwd_sh[f"A{l_start}:A{l_end}"].value = batch_nums
    fwd_sh[f"B{l_start}"].formula2 = f"=MMULT({layout['last_hidden_act_rng']}, {w_out_rng})+{b_out_rng}"
    fwd_sh[f"M{l_start}:M{l_end}"].formula2 = [[f"=MAX(B{l_start + k}:K{l_start + k})"] for k in range(MAX_BATCH)]
    fwd_sh[f"B{l_start}:M{l_end}"].number_format = "0.0000"

    e_start, e_end = layout["e_start"], layout["e_end"]
    fwd_sh[f"A{layout['e_hdr']}"].value = "Numerically Stable EXP(Logit - Max_Logit)"
    fwd_sh[f"A{layout['e_hdr']}"].font.bold = True
    fwd_sh[f"A{layout['e_hdr']}"].color = "#e2e8f0"
    fwd_sh[f"A{layout['e_col_hdr']}:M{layout['e_col_hdr']}"].value = [["Batch_#", *digit_hdrs, "", "Sum_Exp"]]
    fwd_sh[f"A{layout['e_col_hdr']}:M{layout['e_col_hdr']}"].font.bold = True
    fwd_sh[f"A{e_start}:A{e_end}"].value = batch_nums
    exp_formulas = [[f"=EXP({_col_letter(c)}{l_start + k}-$M{l_start + k})" for c in range(2, 12)] for k in range(MAX_BATCH)]
    fwd_sh[f"B{e_start}:K{e_end}"].formula2 = exp_formulas
    fwd_sh[f"M{e_start}:M{e_end}"].formula2 = [[f"=SUM(B{e_start + k}:K{e_start + k})"] for k in range(MAX_BATCH)]
    fwd_sh[f"B{e_start}:M{e_end}"].number_format = "0.0000"

    p_start, p_end = layout["p_start"], layout["p_end"]
    fwd_sh[f"A{layout['p_hdr']}"].value = "Softmax Probabilities & Batch Loss / Accuracy"
    fwd_sh[f"A{layout['p_hdr']}"].font.bold = True
    fwd_sh[f"A{layout['p_hdr']}"].color = "#fef3c7"
    fwd_sh[f"A{layout['p_col_hdr']}:P{layout['p_col_hdr']}"].value = [[
        "Batch_#", *digit_hdrs, "", "Pred_Digit", "True_Label", "Correct", "CrossEntropy_Loss",
    ]]
    fwd_sh[f"A{layout['p_col_hdr']}:P{layout['p_col_hdr']}"].font.bold = True
    fwd_sh[f"A{p_start}:A{p_end}"].value = batch_nums

    prob_formulas = []
    metric_formulas = []
    for k in range(MAX_BATCH):
        er = e_start + k
        pr = p_start + k
        ir = in_start + k
        prob_formulas.append([f"={_col_letter(c)}{er}/$M{er}" for c in range(2, 12)])
        metric_formulas.append([
            f"=MATCH(MAX(B{pr}:K{pr}), B{pr}:K{pr}, 0)-1",
            f"=C{ir}",
            f"=IF(M{pr}=N{pr}, 1, 0)",
            f"=-LN(MAX(1E-12, SUMPRODUCT($D{ir}:$M{ir}, B{pr}:K{pr})))",
        ])

    fwd_sh[f"B{p_start}:K{p_end}"].formula2 = prob_formulas
    fwd_sh[f"B{p_start}:K{p_end}"].number_format = "0.000"
    fwd_sh[f"M{p_start}:P{p_end}"].formula2 = metric_formulas
    fwd_sh[f"M{p_start}:O{p_end}"].number_format = "0"
    fwd_sh[f"P{p_start}:P{p_end}"].number_format = "0.0000"

    fwd_sh["D3"].formula2 = f'=AVERAGEIFS(P{p_start}:P{p_end}, A{p_start}:A{p_end}, "<="&{CONFIG_SHEET}!$B$4)'
    fwd_sh["E3"].formula2 = f'=AVERAGEIFS(O{p_start}:O{p_end}, A{p_start}:A{p_end}, "<="&{CONFIG_SHEET}!$B$4)'
    config_sh["B15"].formula2 = f"={FORWARD_SHEET}!D3"
    config_sh["B16"].formula2 = f"={FORWARD_SHEET}!E3"

    layer_fwd_ranges.append([layout["logits_rng"], layout["probs_rng"]])
    config_sh[f"M2:N{1 + len(layer_fwd_ranges)}"].value = layer_fwd_ranges
    await book.flush()
    return layout


async def _build_backprop_gradients_velocity_core(
    book: xw.BookAsync,
    bp_sh: xw.Sheet,
    grad_sh: xw.Sheet,
    vel_sh: xw.Sheet,
    specs: list[dict],
    fwd_layout: dict,
) -> dict:
    bp_sh.clear()
    grad_sh.clear()
    vel_sh.clear()
    bp_layout = _compute_backprop_layout(specs)

    bp_sh["A1"].value = "Backpropagation & Raw Weight Gradients (Dynamic Batch/Depth/Width)"
    bp_sh["A1"].font.bold = True
    bp_sh["A1"].font.size = 13
    bp_sh["A:A"].column_width = 110

    grad_sh["A1"].value = "Clipped Gradients (Mirrors Weights 1-to-1)"
    grad_sh["A1"].font.bold = True
    grad_sh["A1"].font.size = 12
    grad_sh["A:A"].column_width = 120

    vel_sh["A1"].value = "Momentum Velocity (Mirrors Weights 1-to-1)"
    vel_sh["A1"].font.bold = True
    vel_sh["A1"].font.size = 12
    vel_sh["A:A"].column_width = 120
    await book.flush()

    batch_nums = [[k + 1] for k in range(MAX_BATCH)]
    digit_hdrs = [f"d_{d}" for d in range(10)]

    dz_s, dz_e = bp_layout["dz_out_start"], bp_layout["dz_out_end"]
    bp_sh[f"A{bp_layout['dz_out_hdr']}"].value = f"Output Gradient dZ{len(specs)-1} (Active Batch Masked)"
    bp_sh[f"A{bp_layout['dz_out_hdr']}"].font.bold = True
    bp_sh[f"A{bp_layout['dz_out_hdr']}"].color = "#fee2e2"
    bp_sh[f"A{bp_layout['dz_out_col']}:K{bp_layout['dz_out_col']}"].value = [["Batch_#", *digit_hdrs]]
    bp_sh[f"A{bp_layout['dz_out_col']}:K{bp_layout['dz_out_col']}"].font.bold = True
    bp_sh[f"A{dz_s}:A{dz_e}"].value = batch_nums

    dz_out_formulas = []
    for k in range(MAX_BATCH):
        r = dz_s + k
        p_row = fwd_layout["p_start"] + k
        y_row = fwd_layout["in_start"] + k
        dz_out_formulas.append([
            f"=IF($A{r}<={CONFIG_SHEET}!$B$4, ({FORWARD_SHEET}!{_col_letter(2 + c)}{p_row}-{FORWARD_SHEET}!{_col_letter(4 + c)}{y_row})/{CONFIG_SHEET}!$B$4, 0)"
            for c in range(10)
        ])
    bp_sh[f"B{dz_s}:K{dz_e}"].formula2 = dz_out_formulas
    bp_sh[f"B{dz_s}:K{dz_e}"].number_format = "0.0000"
    await book.flush()

    fwd_z_starts = {b["spec"]["idx"]: b["z_start"] for b in fwd_layout["hidden_blocks"]}
    for rblk in bp_layout["rev_blocks"]:
        idx = rblk["idx"]
        spec = rblk["spec"]
        out_dim = spec["out_dim"]
        next_w_col = rblk["last_w_col"]
        next_spec = specs[idx + 1]
        next_dz_rng = bp_layout["dz_by_idx"][idx + 1]
        next_w_rng = f"{WEIGHTS_SHEET}!{next_spec['w_range']}"
        col_hdrs = [["Batch_#", *[f"u_{j}" for j in range(out_dim)]]]

        if next_spec["kind"] == "output":
            da_label = f"{spec['name']} dA{idx} = MMULT(dZ{idx+1}, W{idx+1}^T)"
            da_formula = f"=MMULT({next_dz_rng}, TRANSPOSE({next_w_rng}))"
        else:
            next_da_rng = bp_layout["da_by_idx"][idx + 1]
            da_label = f"{spec['name']} dA{idx} (Active Backprop + Bypass Pass-Through)"
            da_formula = (
                f"=MMULT({next_dz_rng}, TRANSPOSE({next_w_rng}))"
                f"+({CONFIG_SHEET}!$B$7*1)*{next_dz_rng}"
                f"+((({idx + 1}>{CONFIG_SHEET}!$B$5)*1)*{next_da_rng})"
            )

        bp_sh[f"A{rblk['da_hdr']}"].value = da_label
        bp_sh[f"A{rblk['da_hdr']}"].font.bold = True
        bp_sh[f"A{rblk['da_hdr']}"].color = "#ffedd5"
        bp_sh[f"A{rblk['da_col']}:{next_w_col}{rblk['da_col']}"].value = col_hdrs
        bp_sh[f"A{rblk['da_col']}:{next_w_col}{rblk['da_col']}"].font.bold = True
        bp_sh[f"A{rblk['da_start']}:A{rblk['da_end']}"].value = batch_nums

        bp_sh[f"B{rblk['da_start']}"].formula2 = da_formula
        bp_sh[f"B{rblk['da_start']}:{next_w_col}{rblk['da_end']}"].number_format = "0.0000"

        bp_sh[f"A{rblk['dz_hdr']}"].value = f"{spec['name']} dZ{idx} (Masked by Depth & Width & ReLU)"
        bp_sh[f"A{rblk['dz_hdr']}"].font.bold = True
        bp_sh[f"A{rblk['dz_hdr']}"].color = "#fee2e2"
        bp_sh[f"A{rblk['dz_col']}:{next_w_col}{rblk['dz_col']}"].value = col_hdrs
        bp_sh[f"A{rblk['dz_col']}:{next_w_col}{rblk['dz_col']}"].font.bold = True
        bp_sh[f"A{rblk['dz_start']}:A{rblk['dz_end']}"].value = batch_nums

        fz_start = fwd_z_starts[idx]
        if spec["kind"] == "hidden":
            dz_formulas = [
                [
                    f"=IF(AND({idx}<={CONFIG_SHEET}!$B$5, {j}<{CONFIG_SHEET}!$B$6, {FORWARD_SHEET}!{_col_letter(2 + j)}{fz_start + k}>0), {_col_letter(2 + j)}{rblk['da_start'] + k}, 0)"
                    for j in range(out_dim)
                ]
                for k in range(MAX_BATCH)
            ]
        else:
            dz_formulas = [
                [
                    f"=IF(AND({j}<{CONFIG_SHEET}!$B$6, {FORWARD_SHEET}!{_col_letter(2 + j)}{fz_start + k}>0), {_col_letter(2 + j)}{rblk['da_start'] + k}, 0)"
                    for j in range(out_dim)
                ]
                for k in range(MAX_BATCH)
            ]

        bp_sh[f"B{rblk['dz_start']}:{next_w_col}{rblk['dz_end']}"].formula2 = dz_formulas
        bp_sh[f"B{rblk['dz_start']}:{next_w_col}{rblk['dz_end']}"].number_format = "0.0000"
        await book.flush()

    fwd_a_rng_by_idx = {b["spec"]["idx"]: b["a_rng"] for b in fwd_layout["hidden_blocks"]}
    dz_start_end_by_idx = {b["idx"]: (b["dz_start"], b["dz_end"]) for b in bp_layout["rev_blocks"]}
    dz_start_end_by_idx[len(specs) - 1] = (bp_layout["dz_out_start"], bp_layout["dz_out_end"])

    for rgrad in bp_layout["raw_grad_blocks"]:
        spec = rgrad["spec"]
        idx = spec["idx"]
        in_dim = spec["in_dim"]
        out_dim = spec["out_dim"]
        last_col = rgrad["last_col"]

        prev_act_rng = f"{FORWARD_SHEET}!{fwd_layout['x_rng']}" if idx == 0 else f"{FORWARD_SHEET}!{fwd_a_rng_by_idx[idx - 1]}"
        dz_rng = bp_layout["dz_by_idx"][idx]
        dz_s_row, dz_e_row = dz_start_end_by_idx[idx]

        col_hdrs = [["in \\ out", *[f"u_{j}" for j in range(out_dim)]]]
        row_labels = [[f"in_{i}"] for i in range(in_dim)] + [["bias"]]

        bp_sh[f"A{rgrad['hdr_row']}:C{rgrad['hdr_row']}"].value = [[
            f"Raw dW{idx}, db{idx} ({spec['name']})", f"dW: {in_dim}x{out_dim}", f"db: 1x{out_dim}",
        ]]
        bp_sh[f"A{rgrad['hdr_row']}:C{rgrad['hdr_row']}"].font.bold = True
        bp_sh[f"A{rgrad['hdr_row']}:C{rgrad['hdr_row']}"].color = "#e2e8f0"
        bp_sh[f"A{rgrad['col_hdr_row']}:{last_col}{rgrad['col_hdr_row']}"].value = col_hdrs
        bp_sh[f"A{rgrad['col_hdr_row']}:{last_col}{rgrad['col_hdr_row']}"].font.bold = True
        bp_sh[f"A{rgrad['dw_start']}:A{rgrad['db_row']}"].value = row_labels

        bp_sh[f"B{rgrad['dw_start']}"].formula2 = f"=MMULT(TRANSPOSE({prev_act_rng}), {dz_rng})"
        db_formulas = [[f"=SUM({_col_letter(c)}{dz_s_row}:{_col_letter(c)}{dz_e_row})" for c in range(2, 2 + out_dim)]]
        bp_sh[f"B{rgrad['db_row']}:{last_col}{rgrad['db_row']}"].formula2 = db_formulas
        bp_sh[f"B{rgrad['dw_start']}:{last_col}{rgrad['db_row']}"].number_format = "0.0000"
        await book.flush()

        # Gradients sheet
        grad_sh[f"A{spec['hdr_row']}:C{spec['hdr_row']}"].value = [[
            f"Clipped dW{idx}, db{idx} ({spec['name']})", f"dW: {in_dim}x{out_dim}", f"db: 1x{out_dim}",
        ]]
        grad_sh[f"A{spec['hdr_row']}:C{spec['hdr_row']}"].font.bold = True
        grad_sh[f"A{spec['hdr_row']}:C{spec['hdr_row']}"].color = "#fce7f3"
        grad_sh[f"A{spec['col_hdr_row']}:{last_col}{spec['col_hdr_row']}"].value = col_hdrs
        grad_sh[f"A{spec['col_hdr_row']}:{last_col}{spec['col_hdr_row']}"].font.bold = True
        grad_sh[f"A{spec['w_start']}:A{spec['b_row']}"].value = row_labels
        await book.flush()

        clipped_block = [
            [
                f"=MAX(-{CONFIG_SHEET}!$B$11, MIN({CONFIG_SHEET}!$B$11, {BACKPROP_SHEET}!{_col_letter(c)}{rgrad['dw_start'] + offset}))"
                for c in range(2, 2 + out_dim)
            ]
            for offset in range(in_dim + 1)
        ]
        await _write_formula_chunks(grad_sh, spec["w_start"], 2, clipped_block, book, number_format="0.0000")

        # Velocity sheet (0.0 initial values in live workbook; iterative on export)
        vel_sh[f"A{spec['hdr_row']}:C{spec['hdr_row']}"].value = [[
            f"Velocity vW{idx}, vb{idx} ({spec['name']})", f"vW: {in_dim}x{out_dim}", f"vb: 1x{out_dim}",
        ]]
        vel_sh[f"A{spec['hdr_row']}:C{spec['hdr_row']}"].font.bold = True
        vel_sh[f"A{spec['hdr_row']}:C{spec['hdr_row']}"].color = "#e0f2fe"
        vel_sh[f"A{spec['col_hdr_row']}:{last_col}{spec['col_hdr_row']}"].value = col_hdrs
        vel_sh[f"A{spec['col_hdr_row']}:{last_col}{spec['col_hdr_row']}"].font.bold = True
        vel_sh[f"A{spec['w_start']}:A{spec['b_row']}"].value = row_labels
        await book.flush()

        zero_block = [[0.0] * out_dim for _ in range(in_dim + 1)]
        await _write_value_chunks(vel_sh, spec["w_start"], 2, zero_block, book, number_format="0.0000")

    return bp_layout


async def _build_validation_core(
    book: xw.BookAsync,
    config_sh: xw.Sheet,
    val_sh: xw.Sheet,
    te_count: int,
    n_in: int,
    specs: list[dict],
) -> dict:
    val_sh.clear()
    v_layout = _compute_validation_layout(n_in, te_count, specs)
    l_start, l_end = v_layout["l_start"], v_layout["l_end"]

    val_sh["A1"].value = "Validation Suite (Test_Data — Live Config Width/Depth/Residuals)"
    val_sh["A1"].font.bold = True
    val_sh["A1"].font.size = 13
    val_sh["A:A"].column_width = 110
    val_sh["B:B"].column_width = 85
    val_sh["C:C"].column_width = 20

    val_sh["A2:A5"].value = [["Test Samples"], ["Test Loss"], ["Test Accuracy"], ["Correct / Total"]]
    val_sh["A2:A5"].font.bold = True
    val_sh["B2"].formula2 = f"={VIEWER_SHEET}!B10"
    val_sh["B3"].formula2 = f"=AVERAGE(Q{l_start}:Q{l_end})"
    val_sh["B4"].formula2 = f"=AVERAGE(P{l_start}:P{l_end})"
    val_sh["B5"].formula2 = f'=SUM(P{l_start}:P{l_end})&" / "&B2'
    val_sh["B2"].number_format = "#,##0"
    val_sh["B3"].number_format = "0.0000"
    val_sh["B4"].number_format = "0.0%"
    val_sh["B2:B5"].color = "#f1f5f9"

    val_sh["D2"].value = "Confusion Matrix (Rows = True Digit 0–9, Cols = Predicted Digit 0–9)"
    val_sh["D2"].font.bold = True
    val_sh["D3:P3"].value = [["True \\ Pred", *list(range(10)), "Total", "Digit Acc"]]
    val_sh["D3:P3"].font.bold = True
    val_sh["D3:P3"].color = "#1e293b"
    val_sh["D3:P3"].font.color = "#ffffff"
    val_sh["D:D"].column_width = 75
    val_sh["E:N"].column_width = 40
    val_sh["O:P"].column_width = 65

    cm_rows = []
    for d in range(10):
        r = 4 + d
        counts = [
            f"=COUNTIFS($O${l_start}:$O${l_end}, $D{r}, $N${l_start}:$N${l_end}, {_col_letter(5 + p)}$3)"
            for p in range(10)
        ]
        diag_col = _col_letter(5 + d)
        cm_rows.append([d, *counts, f"=SUM(E{r}:N{r})", f"=IF(O{r}>0, {diag_col}{r}/O{r}, 0)"])
    val_sh["D4:P13"].formula2 = cm_rows
    val_sh["D4:D13"].font.bold = True
    val_sh["D4:O13"].number_format = "0"
    val_sh["P4:P13"].number_format = "0.0%"

    totals_row = [[
        "Pred Total",
        *[f"=SUM({_col_letter(5 + p)}4:{_col_letter(5 + p)}13)" for p in range(10)],
        "=SUM(O4:O13)",
        "=B4",
    ]]
    val_sh["D14:P14"].formula2 = totals_row
    val_sh["D14:P14"].font.bold = True
    val_sh["D14:P14"].color = "#e2e8f0"
    val_sh["E14:O14"].number_format = "0"
    val_sh["P14"].number_format = "0.0%"

    val_sh["E4:N13"].conditional_formats.clear()
    val_sh["E4:N13"].conditional_formats.add_color_scale(
        ["#ffffff", "#3b82f6"],
        thresholds=[0, max(1, te_count // 10)],
        threshold_type="number",
    )
    await book.flush()

    sample_nums = [[k + 1] for k in range(te_count)]
    for b_pos, blk in enumerate(v_layout["hidden_blocks"]):
        spec = blk["spec"]
        idx = spec["idx"]
        out_dim = spec["out_dim"]
        last_w_col = blk["last_w_col"]
        w_rng = f"{WEIGHTS_SHEET}!{spec['w_range']}"
        b_rng = f"{WEIGHTS_SHEET}!{spec['b_range']}"
        col_hdrs = [["Test_#", *[f"u_{j}" for j in range(out_dim)]]]

        if spec["kind"] == "hidden":
            val_sh[f"A{blk['z_hdr']}"].value = f"{spec['name']} Pre-Activation Z{idx} = MMULT(prev, W) + b + Res*prev"
            z_expr = f"=MMULT({blk['prev_act_rng']}, {w_rng})+{b_rng}+({CONFIG_SHEET}!$B$7*1)*{blk['prev_act_rng']}"
        else:
            val_sh[f"A{blk['z_hdr']}"].value = f"{spec['name']} Pre-Activation Z{idx} = MMULT(Test, W0) + b0"
            z_expr = f"=MMULT({blk['prev_act_rng']}, {w_rng})+{b_rng}"

        val_sh[f"A{blk['z_hdr']}"].font.bold = True
        val_sh[f"A{blk['z_hdr']}"].color = "#dbeafe"
        val_sh[f"A{blk['z_col_hdr']}:{last_w_col}{blk['z_col_hdr']}"].value = col_hdrs
        val_sh[f"A{blk['z_col_hdr']}:{last_w_col}{blk['z_col_hdr']}"].font.bold = True
        val_sh[f"A{blk['z_start']}:A{blk['z_end']}"].value = sample_nums

        val_sh[f"B{blk['z_start']}"].formula2 = z_expr
        val_sh[f"B{blk['z_start']}:{last_w_col}{blk['z_end']}"].number_format = "0.0000"
        await book.flush()

        if spec["kind"] == "hidden":
            val_sh[f"A{blk['a_hdr']}"].value = f"{spec['name']} ReLU/Bypass A{idx}"
            prev_a_start = v_layout["hidden_blocks"][b_pos - 1]["a_start"]
            act_formulas = [
                [
                    f"=IF({idx}<={CONFIG_SHEET}!$B$5, IF({j}<{CONFIG_SHEET}!$B$6, MAX(0, {_col_letter(2 + j)}{blk['z_start'] + k}), 0), {_col_letter(2 + j)}{prev_a_start + k})"
                    for j in range(out_dim)
                ]
                for k in range(te_count)
            ]
        else:
            val_sh[f"A{blk['a_hdr']}"].value = f"{spec['name']} ReLU A{idx}"
            act_formulas = [
                [
                    f"=IF({j}<{CONFIG_SHEET}!$B$6, MAX(0, {_col_letter(2 + j)}{blk['z_start'] + k}), 0)"
                    for j in range(out_dim)
                ]
                for k in range(te_count)
            ]

        val_sh[f"A{blk['a_hdr']}"].font.bold = True
        val_sh[f"A{blk['a_hdr']}"].color = "#dcfce7"
        val_sh[f"A{blk['a_col_hdr']}:{last_w_col}{blk['a_col_hdr']}"].value = col_hdrs
        val_sh[f"A{blk['a_col_hdr']}:{last_w_col}{blk['a_col_hdr']}"].font.bold = True
        val_sh[f"A{blk['a_start']}:A{blk['a_end']}"].value = sample_nums
        await book.flush()

        await _write_formula_chunks(val_sh, blk["a_start"], 2, act_formulas, book, number_format="0.0000")

    out_spec = specs[-1]
    w_out_rng = f"{WEIGHTS_SHEET}!{out_spec['w_range']}"
    b_out_rng = f"{WEIGHTS_SHEET}!{out_spec['b_range']}"
    digit_hdrs = [f"d_{d}" for d in range(10)]

    val_sh[f"A{v_layout['l_hdr']}"].value = f"{out_spec['name']} Test Logits & Per-Sample Results ({te_count}x10)"
    val_sh[f"A{v_layout['l_hdr']}"].font.bold = True
    val_sh[f"A{v_layout['l_hdr']}"].color = "#fef3c7"
    val_sh[f"A{v_layout['l_col_hdr']}:Q{v_layout['l_col_hdr']}"].value = [[
        "Test_#", *digit_hdrs, "", "Max_Logit", "Pred_Digit", "True_Label", "Correct", "Test_Loss",
    ]]
    val_sh[f"A{v_layout['l_col_hdr']}:Q{v_layout['l_col_hdr']}"].font.bold = True
    val_sh[f"A{l_start}:A{l_end}"].value = sample_nums

    val_sh[f"B{l_start}"].formula2 = f"=MMULT({v_layout['last_hidden_act_rng']}, {w_out_rng})+{b_out_rng}"
    val_sh[f"B{l_start}:K{l_end}"].number_format = "0.0000"
    await book.flush()

    eval_formulas = []
    for k in range(te_count):
        r = l_start + k
        tr = 2 + k
        lse_terms = "+".join(f"EXP({_col_letter(c)}{r}-$M{r})" for c in range(2, 12))
        eval_formulas.append([
            f"=MAX(B{r}:K{r})",
            f"=MATCH(M{r}, B{r}:K{r}, 0)-1",
            f"={TEST_SHEET}!C{tr}",
            f"=IF(N{r}=O{r}, 1, 0)",
            f"=M{r}+LN({lse_terms})-SUMPRODUCT({TEST_SHEET}!$D{tr}:$M{tr}, B{r}:K{r})",
        ])
    await _write_formula_chunks(val_sh, l_start, 13, eval_formulas, book, chunk_rows=100)
    val_sh[f"M{l_start}:M{l_end}"].number_format = "0.0000"
    val_sh[f"N{l_start}:P{l_end}"].number_format = "0"
    val_sh[f"Q{l_start}:Q{l_end}"].number_format = "0.0000"

    config_sh["B17"].formula2 = f"={VALIDATION_SHEET}!B3"
    config_sh["B18"].formula2 = f"={VALIDATION_SHEET}!B4"
    await book.flush()
    return v_layout


async def _build_drawpad_core(
    book: xw.BookAsync,
    pad_sh: xw.Sheet,
    n: int,
    specs: list[dict],
) -> dict:
    pad_sh.clear()
    dp = _compute_drawpad_layout(n, specs)
    m = dp["m"]

    pc = dp["pred_col"]
    pc0, pc1, pc2 = _col_letter(pc), _col_letter(pc + 1), _col_letter(pc + 2)

    pad_sh["A1"].value = f"Interactive {m}x{m} Drawing Pad -> Auto-Centered {n}x{n} Classifier"
    pad_sh["A1"].font.bold = True
    pad_sh["A1"].font.size = 13

    pad_sh["B2"].value = f"Tip: Ctrl+drag cells on B4:{dp['canvas_end_col_l']}{dp['canvas_end_row']}, type 1 + Ctrl+Enter (or Insert > Checkbox). Delete clears."
    pad_sh["B2"].font.color = "#475569"

    pad_sh[f"{pc0}2"].value = "Smooth / Thicken?"
    pad_sh[f"{pc0}2"].font.bold = True
    pad_sh[f"{pc1}2"].value = True
    pad_sh[f"{pc1}2"].color = "#f1f5f9"
    pad_sh[f"{pc1}2"].data_validation.set_list(["TRUE", "FALSE"], in_cell_dropdown=True)

    pad_sh[f"{pc0}3"].value = "Auto-Center & Scale?"
    pad_sh[f"{pc0}3"].font.bold = True
    pad_sh[f"{pc1}3"].value = True
    pad_sh[f"{pc1}3"].color = "#f1f5f9"
    pad_sh[f"{pc1}3"].data_validation.set_list(["TRUE", "FALSE"], in_cell_dropdown=True)

    pad_sh["A:A"].column_width = 115
    for c in range(dp["canvas_start_col"], dp["preview_end_col"] + 2):
        col_l = _col_letter(c)
        pad_sh[f"{col_l}:{col_l}"].column_width = PAD_CELL_PTS

    pad_sh["B3"].value = f"Drawing Canvas ({m}x{m}: TRUE/1 = Ink, FALSE/0 = Empty)"
    pad_sh["B3"].font.bold = True
    p_start_col_l = _col_letter(dp["preview_start_col"])
    pad_sh[f"{p_start_col_l}3"].value = f"MNIST-Normalized Preview ({n}x{n})"
    pad_sh[f"{p_start_col_l}3"].font.bold = True

    for r in range(dp["canvas_start_row"], dp["canvas_end_row"] + 1):
        pad_sh[f"{r}:{r}"].row_height = PAD_CELL_PTS
    await book.flush()

    # Canvas 28x28
    pad_sh[dp["canvas_rng"]].value = [[False] * m for _ in range(m)]
    canvas_rng = pad_sh[dp["canvas_rng"]]
    canvas_rng.color = "#0f172a"
    canvas_rng.font.color = "#0f172a"
    canvas_rng.font.size = 7
    canvas_rng.conditional_formats.clear()
    canvas_rng.conditional_formats.add_custom(
        "=OR(B4=TRUE, N(B4)>0)",
        fill_color="#ffffff",
        font_color="#ffffff",
        stop_if_true=True,
    )
    await book.flush()

    # Raw Numeric 28x28 + Row/Col Profiles
    pad_sh[f"A{dp['raw_hdr']}"].value = f"Raw Numeric Canvas ({m}x{m})"
    pad_sh[f"A{dp['raw_hdr']}"].font.bold = True
    raw_formulas = [
        [
            f"=IF(ISLOGICAL({_col_letter(2 + c)}{4 + r}), IF({_col_letter(2 + c)}{4 + r}, 1, 0), "
            f"IF(ISNUMBER({_col_letter(2 + c)}{4 + r}), MIN(1, MAX(0, {_col_letter(2 + c)}{4 + r})), 0))"
            for c in range(m)
        ]
        for r in range(m)
    ]
    await _write_formula_chunks(pad_sh, dp["raw_start"], 2, raw_formulas, book, number_format="0.00", chunk_rows=14)
    pad_sh[f"B{dp['raw_start']}:{dp['canvas_end_col_l']}{dp['raw_end']}"].font.size = 7

    row_prof_formulas = []
    for r in range(m):
        rr = dp["raw_start"] + r
        row_prof_formulas.append([
            f"=SUM(B{rr}:{dp['canvas_end_col_l']}{rr})",
            f"=IF({dp['row_sum_col']}{rr}>0, {r}, {m})",
            f"=IF({dp['row_sum_col']}{rr}>0, {r}, -1)",
            r,
        ])
    pad_sh[f"{dp['row_sum_col']}{dp['raw_start']}:{dp['r_idx_col']}{dp['raw_end']}"].formula2 = row_prof_formulas
    pad_sh[f"{dp['row_sum_col']}{dp['raw_start']}:{dp['r_idx_col']}{dp['raw_end']}"].font.size = 7

    col_prof_formulas = [
        [f"=SUM({_col_letter(2 + c)}{dp['raw_start']}:{_col_letter(2 + c)}{dp['raw_end']})" for c in range(m)],
        [f"=IF({_col_letter(2 + c)}{dp['col_sum_row']}>0, {c}, {m})" for c in range(m)],
        [f"=IF({_col_letter(2 + c)}{dp['col_sum_row']}>0, {c}, -1)" for c in range(m)],
        list(range(m)),
    ]
    pad_sh[f"B{dp['col_sum_row']}:{dp['canvas_end_col_l']}{dp['c_idx_row']}"].formula2 = col_prof_formulas
    pad_sh[f"B{dp['col_sum_row']}:{dp['canvas_end_col_l']}{dp['c_idx_row']}"].font.size = 7
    await book.flush()

    # Thickened 28x28
    pad_sh[f"A{dp['thick_hdr']}"].value = f"Thickened Stroke Canvas ({m}x{m})"
    pad_sh[f"A{dp['thick_hdr']}"].font.bold = True
    thick_formulas = [
        [_drawpad_thicken_formula(r, c, m, dp["raw_start"], dp["smooth_cell_ref"]) for c in range(m)]
        for r in range(m)
    ]
    await _write_formula_chunks(pad_sh, dp["thick_start"], 2, thick_formulas, book, number_format="0.00", chunk_rows=14)
    pad_sh[f"B{dp['thick_start']}:{dp['canvas_end_col_l']}{dp['thick_end']}"].font.size = 7

    # Normalization Metrics block tucked cleanly under Preview (cols AE:AF)
    ml = dp["metrics_col_lbl"]
    mv = dp["metrics_col_val"]
    mr = dp["metrics_start_row"]
    rs_c, mr_c, xr_c, ri_c = dp["row_sum_col"], dp["min_r_col"], dp["max_r_col"], dp["r_idx_col"]
    rs, re = dp["raw_start"], dp["raw_end"]
    end_c = dp["canvas_end_col_l"]

    pad_sh[f"{ml}{mr}:{ml}{mr + 6}"].value = [
        ["Total Ink"],
        ["Center Y"],
        ["Center X"],
        ["Digit Span"],
        ["Scale Ratio"],
        ["Target Cy"],
        ["Target Cx"],
    ]
    pad_sh[f"{ml}{mr}:{ml}{mr + 6}"].font.bold = True
    pad_sh[f"{mv}{mr}:{mv}{mr + 6}"].formula2 = [
        [f"=SUM(B{rs}:{end_c}{re})"],
        [f"=IF({mv}{mr}>0, SUMPRODUCT({rs_c}{rs}:{rs_c}{re}, {ri_c}{rs}:{ri_c}{re})/{mv}{mr}, {(m - 1) / 2})"],
        [f"=IF({mv}{mr}>0, SUMPRODUCT(B{dp['col_sum_row']}:{end_c}{dp['col_sum_row']}, B{dp['c_idx_row']}:{end_c}{dp['c_idx_row']})/{mv}{mr}, {(m - 1) / 2})"],
        [f"=IF({mv}{mr}>0, MAX(1, MAX({xr_c}{rs}:{xr_c}{re})-MIN({mr_c}{rs}:{mr_c}{re})+1, MAX(B{dp['max_col_row']}:{end_c}{dp['max_col_row']})-MIN(B{dp['min_col_row']}:{end_c}{dp['min_col_row']})+1), 20)"],
        [f"=IF({dp['autoscale_cell_ref']}, {mv}{mr + 3}/({n}*20/28), {m}/{n})"],
        [f"=IF({dp['autoscale_cell_ref']}, {mv}{mr + 1}, {(m - 1) / 2})"],
        [f"=IF({dp['autoscale_cell_ref']}, {mv}{mr + 2}, {(m - 1) / 2})"],
    ]
    pad_sh[f"{mv}{mr}:{mv}{mr + 6}"].number_format = "0.00"
    pad_sh[f"{mv}{mr}:{mv}{mr + 6}"].color = "#f1f5f9"

    # Resampling coordinate tables Src_R & Src_C
    pad_sh[f"A{dp['src_r_hdr']}"].value = "Resample Row Coords (out_r, src_r, r0, r1, dr)"
    pad_sh[f"A{dp['src_r_hdr']}"].font.bold = True
    src_r_rows = []
    for r_off in range(n):
        sr = dp["src_r_start"] + r_off
        src_r_rows.append([
            r_off,
            f"=${mv}${mr + 5}+(B{sr}-{(n - 1) / 2})*${mv}${mr + 4}",
            f"=INT(C{sr})",
            f"=D{sr}+1",
            f"=C{sr}-D{sr}",
        ])
    pad_sh[f"B{dp['src_r_start']}:F{dp['src_r_end']}"].formula2 = src_r_rows
    pad_sh[f"B{dp['src_r_start']}:F{dp['src_r_end']}"].font.size = 7

    pad_sh[f"A{dp['src_c_hdr']}"].value = "Resample Col Coords (out_c, src_c, c0, c1, dc)"
    pad_sh[f"A{dp['src_c_hdr']}"].font.bold = True
    src_c_rows = []
    for c_off in range(n):
        sc = dp["src_c_start"] + c_off
        src_c_rows.append([
            c_off,
            f"=${mv}${mr + 6}+(B{sc}-{(n - 1) / 2})*${mv}${mr + 4}",
            f"=INT(C{sc})",
            f"=D{sc}+1",
            f"=C{sc}-D{sc}",
        ])
    pad_sh[f"B{dp['src_c_start']}:F{dp['src_c_end']}"].formula2 = src_c_rows
    pad_sh[f"B{dp['src_c_start']}:F{dp['src_c_end']}"].font.size = 7
    await book.flush()

    # Normalized N x N Preview (Bilinear Resample)
    prev_formulas = [
        [_drawpad_bilinear_formula(r_off, c_off, dp) for c_off in range(n)]
        for r_off in range(n)
    ]
    prev_rng = pad_sh[dp["preview_rng"]]
    prev_rng.formula2 = prev_formulas
    prev_rng.number_format = "0.00"
    prev_rng.font.size = 7
    prev_rng.font.color = "#3b82f6"
    prev_rng.conditional_formats.clear()
    prev_rng.conditional_formats.add_color_scale(["#000000", "#ffffff"], thresholds=[0, 1], threshold_type="number")
    await book.flush()

    # Flattened 1 x N^2 Input Vector
    pad_sh[f"A{dp['flat_hdr']}"].value = f"Flattened Network Input (1x{dp['n_in']})"
    pad_sh[f"A{dp['flat_hdr']}"].font.bold = True
    flat_formulas = [[
        f"={_col_letter(dp['preview_start_col'] + c)}{dp['canvas_start_row'] + r}"
        for r in range(n)
        for c in range(n)
    ]]
    flat_rng_obj = pad_sh[dp["flat_rng"]]
    flat_rng_obj.formula2 = flat_formulas
    flat_rng_obj.number_format = "0.00"
    flat_rng_obj.font.size = 7

    # Single-Sample MLP Forward Pass
    for b_pos, blk in enumerate(dp["hidden_blocks"]):
        spec = blk["spec"]
        idx = spec["idx"]
        out_dim = spec["out_dim"]
        w_rng = f"{WEIGHTS_SHEET}!{spec['w_range']}"
        b_rng = f"{WEIGHTS_SHEET}!{spec['b_range']}"

        if spec["kind"] == "hidden":
            pad_sh[f"A{blk['z_hdr']}"].value = f"{spec['name']} Z{idx} (+Res)"
            z_expr = f"=MMULT({blk['prev_act_rng']}, {w_rng})+{b_rng}+({CONFIG_SHEET}!$B$7*1)*{blk['prev_act_rng']}"
            prev_a_row = dp["hidden_blocks"][b_pos - 1]["a_row"]
            act_formulas = [[
                f"=IF({idx}<={CONFIG_SHEET}!$B$5, IF({j}<{CONFIG_SHEET}!$B$6, MAX(0, {_col_letter(2 + j)}{blk['z_row']}), 0), {_col_letter(2 + j)}{prev_a_row})"
                for j in range(out_dim)
            ]]
        else:
            pad_sh[f"A{blk['z_hdr']}"].value = f"{spec['name']} Z{idx}"
            z_expr = f"=MMULT({blk['prev_act_rng']}, {w_rng})+{b_rng}"
            act_formulas = [[
                f"=IF({j}<{CONFIG_SHEET}!$B$6, MAX(0, {_col_letter(2 + j)}{blk['z_row']}), 0)"
                for j in range(out_dim)
            ]]

        pad_sh[f"A{blk['z_hdr']}"].font.bold = True
        pad_sh[f"B{blk['z_row']}"].formula2 = z_expr
        pad_sh[blk["z_rng"]].number_format = "0.00"
        pad_sh[blk["z_rng"]].font.size = 7

        pad_sh[f"A{blk['a_hdr']}"].value = f"{spec['name']} A{idx}"
        pad_sh[f"A{blk['a_hdr']}"].font.bold = True
        pad_sh[blk["a_rng"]].formula2 = act_formulas
        pad_sh[blk["a_rng"]].number_format = "0.00"
        pad_sh[blk["a_rng"]].font.size = 7

    out_spec = specs[-1]
    w_out_rng = f"{WEIGHTS_SHEET}!{out_spec['w_range']}"
    b_out_rng = f"{WEIGHTS_SHEET}!{out_spec['b_range']}"

    pad_sh[f"A{dp['l_hdr']}"].value = "Output Logits (1x10)"
    pad_sh[f"A{dp['l_hdr']}"].font.bold = True
    pad_sh[f"B{dp['l_row']}"].formula2 = f"=MMULT({dp['last_hidden_act_rng']}, {w_out_rng})+{b_out_rng}"
    pad_sh[f"M{dp['l_row']}"].formula2 = f"=MAX(B{dp['l_row']}:K{dp['l_row']})"
    pad_sh[f"B{dp['l_row']}:M{dp['l_row']}"].number_format = "0.00"
    pad_sh[f"B{dp['l_row']}:M{dp['l_row']}"].font.size = 7

    pad_sh[f"A{dp['e_hdr']}"].value = "Exp Shifted (1x10)"
    pad_sh[f"A{dp['e_hdr']}"].font.bold = True
    pad_sh[f"B{dp['e_row']}:K{dp['e_row']}"].formula2 = [[f"=EXP({_col_letter(c)}{dp['l_row']}-$M{dp['l_row']})" for c in range(2, 12)]]
    pad_sh[f"M{dp['e_row']}"].formula2 = f"=SUM(B{dp['e_row']}:K{dp['e_row']})"
    pad_sh[f"B{dp['e_row']}:M{dp['e_row']}"].number_format = "0.00"
    pad_sh[f"B{dp['e_row']}:M{dp['e_row']}"].font.size = 7

    pad_sh[f"A{dp['p_hdr']}"].value = "Softmax Probabilities (0–9)"
    pad_sh[f"A{dp['p_hdr']}"].font.bold = True
    pad_sh[dp["probs_rng"]].formula2 = [[f"={_col_letter(c)}{dp['e_row']}/$M{dp['e_row']}" for c in range(2, 12)]]
    pad_sh[dp["probs_rng"]].number_format = "0%"
    pad_sh[dp["probs_rng"]].font.size = 7

    # Live Prediction Panel
    pad_sh[f"{pc0}:{pc0}"].column_width = 105
    pad_sh[f"{pc1}:{pc1}"].column_width = 80
    pad_sh[f"{pc2}:{pc2}"].column_width = 140

    pad_sh[f"{pc0}5"].value = "Predicted Digit"
    pad_sh[f"{pc0}5"].font.bold = True
    pad_sh[f"{pc1}5"].formula2 = f"=MATCH(MAX({dp['probs_rng']}), {dp['probs_rng']}, 0)-1"
    pad_sh[f"{pc1}5"].number_format = "0"
    pad_sh[f"{pc1}5"].font.bold = True
    pad_sh[f"{pc1}5"].font.size = 20
    pad_sh[f"{pc1}5"].color = "#dcfce7"

    pad_sh[f"{pc0}6"].value = "Confidence"
    pad_sh[f"{pc0}6"].font.bold = True
    pad_sh[f"{pc1}6"].formula2 = f"=MAX({dp['probs_rng']})"
    pad_sh[f"{pc1}6"].number_format = "0.0%"
    pad_sh[f"{pc1}6"].font.bold = True

    pad_sh[f"{pc0}8:{pc2}8"].value = [["Digit", "Prob", "Confidence Bar"]]
    pad_sh[f"{pc0}8:{pc2}8"].font.bold = True
    pad_sh[f"{pc0}8:{pc2}8"].color = "#1e293b"
    pad_sh[f"{pc0}8:{pc2}8"].font.color = "#ffffff"

    prob_table = []
    for d in range(10):
        prob_cell = f"{_col_letter(2 + d)}${dp['p_row']}"
        prob_table.append([
            d,
            f"={prob_cell}",
            f'=REPT("█", ROUND({prob_cell}*20, 0))',
        ])
    pad_sh[f"{pc0}9:{pc2}18"].formula2 = prob_table
    pad_sh[f"{pc0}9:{pc0}18"].number_format = "0"
    pad_sh[f"{pc1}9:{pc1}18"].number_format = "0.0%"
    pad_sh[f"{pc2}9:{pc2}18"].font.color = "#2563eb"
    await book.flush()
    return dp


def _compute_dashboard_layout(n: int) -> dict:
    """Single-screen Dashboard: KPIs + Confusion Matrix + Sample Probs (left), 6 L0 Heatmaps (right)."""
    hm_start_col = 18  # R
    heatmaps = []
    for n_idx in range(6):
        grid_r = n_idx // 3
        grid_c = n_idx % 3
        top_hdr_row = 2 if grid_r == 0 else (4 + n)
        data_start_row = top_hdr_row + 1
        data_start_col = hm_start_col + grid_c * (n + 1)
        data_end_col = data_start_col + n - 1
        data_end_row = data_start_row + n - 1
        heatmaps.append({
            "neuron_idx": n_idx,
            "hdr_row": top_hdr_row,
            "start_row": data_start_row,
            "end_row": data_end_row,
            "start_col": data_start_col,
            "end_col": data_end_col,
            "range": f"{_col_letter(data_start_col)}{data_start_row}:{_col_letter(data_end_col)}{data_end_row}",
        })
    return {
        "n": n,
        "hm_start_col": hm_start_col,
        "hm_end_col": hm_start_col + 3 * n + 1,
        "last_row": 4 + 2 * n,
        "heatmaps": heatmaps,
    }


async def _build_dashboard_core(
    book: xw.BookAsync,
    dash_sh: xw.Sheet,
    n: int,
    te_count: int,
    specs: list[dict],
    fwd_layout: dict,
) -> dict:
    """Build single-screen visual Dashboard tab for live F9 monitoring."""
    dash_sh.clear()
    dl = _compute_dashboard_layout(n)
    p_start = fwd_layout["p_start"]
    w0_start = specs[0]["w_start"]

    dash_sh["A1"].value = "Excel Neural Network — Live Training Dashboard"
    dash_sh["A1"].font.bold = True
    dash_sh["A1"].font.size = 14
    dash_sh["1:1"].row_height = 24
    dash_sh["2:2"].row_height = 18

    dash_sh["A:A"].column_width = 105
    dash_sh["B:B"].column_width = 115
    dash_sh["C:C"].column_width = 16
    dash_sh["D:D"].column_width = 62
    dash_sh["E:N"].column_width = 30
    dash_sh["O:P"].column_width = 46
    dash_sh["Q:Q"].column_width = 18

    for c in range(dl["hm_start_col"], dl["hm_end_col"] + 1):
        col_l = _col_letter(c)
        dash_sh[f"{col_l}:{col_l}"].column_width = DASH_CELL_PTS
    for r in range(3, dl["last_row"] + 1):
        dash_sh[f"{r}:{r}"].row_height = DASH_CELL_PTS

    # Left: Controls & Live KPIs
    dash_sh["A2"].value = "Training Status & Metrics"
    dash_sh["A2"].font.bold = True
    dash_sh["A3:A11"].value = [
        ["Mode (Config!B12)"],
        ["Step"],
        ["Learning Rate"],
        ["Architecture"],
        ["Active Params"],
        ["Train Batch Loss"],
        ["Train Batch Acc"],
        ["Test Loss"],
        ["Test Accuracy"],
    ]
    dash_sh["A3:A11"].font.bold = True
    dash_sh["A3:B11"].font.size = 9

    dash_sh["B3:B11"].formula2 = [
        [f"={CONFIG_SHEET}!B12"],
        [f"={CONFIG_SHEET}!B14"],
        [f"={CONFIG_SHEET}!B10"],
        [f'="B"&{CONFIG_SHEET}!B4&" • D"&{CONFIG_SHEET}!B5&" • W"&{CONFIG_SHEET}!B6&IF({CONFIG_SHEET}!B7," (Res)","")'],
        [f"={CONFIG_SHEET}!B13"],
        [f"={CONFIG_SHEET}!B15"],
        [f"={CONFIG_SHEET}!B16"],
        [f"={CONFIG_SHEET}!B17" if te_count > 0 else ""],
        [f"={CONFIG_SHEET}!B18" if te_count > 0 else ""],
    ]
    dash_sh["B4"].number_format = "#,##0"
    dash_sh["B5"].number_format = "0.0000"
    dash_sh["B7"].number_format = "#,##0"
    dash_sh["B8"].number_format = "0.0000"
    dash_sh["B9"].number_format = "0.0%"
    dash_sh["B10"].number_format = "0.0000"
    dash_sh["B11"].number_format = "0.0%"
    dash_sh["B11"].font.bold = True
    dash_sh["B11"].font.size = 11
    dash_sh["B11"].color = "#dcfce7"

    dash_sh["A13"].value = "Set Mode on Config!B12, then press F9 here!"
    dash_sh["A13"].font.color = "#64748b"
    dash_sh["A13"].font.size = 8

    # Middle: Live 10x10 Confusion Matrix mirrored from Validation
    dash_sh["D2"].value = "Live 10×10 Confusion Matrix (Unseen Test_Data)"
    dash_sh["D2"].font.bold = True
    if te_count > 0:
        cm_links = [
            [f"={VALIDATION_SHEET}!{_col_letter(c)}{r}" for c in range(4, 17)]
            for r in range(3, 15)
        ]
        dash_sh["D3:P14"].formula2 = cm_links
        dash_sh["D3:P3"].font.bold = True
        dash_sh["D3:P3"].color = "#1e293b"
        dash_sh["D3:P3"].font.color = "#ffffff"
        dash_sh["D4:D14"].font.bold = True
        dash_sh["D4:O14"].number_format = "0"
        dash_sh["P4:P14"].number_format = "0.0%"
        dash_sh["D3:P14"].font.size = 9
        dash_sh["D14:P14"].color = "#e2e8f0"
        dash_sh["E4:N13"].conditional_formats.clear()
        dash_sh["E4:N13"].conditional_formats.add_color_scale(
            ["#ffffff", "#3b82f6"],
            thresholds=[0, max(1, te_count // 10)],
            threshold_type="number",
        )

    # Bottom-Left: Current Sample #1 Output Probabilities (0-9)
    dash_sh["D16"].value = "Sample #1 Live Output Probabilities (0–9)"
    dash_sh["D16"].font.bold = True
    dash_sh["D17:N17"].value = [["Digit", *list(range(10))]]
    dash_sh["D17:N17"].font.bold = True
    dash_sh["D17:N17"].color = "#1e293b"
    dash_sh["D17:N17"].font.color = "#ffffff"
    dash_sh["D17:N17"].font.size = 9

    dash_sh["D18"].value = "Prob"
    dash_sh["D18"].font.bold = True
    dash_sh["D18"].font.size = 9
    dash_sh["E18:N18"].formula2 = [[f"={FORWARD_SHEET}!{_col_letter(2 + d)}{p_start}" for d in range(10)]]
    dash_sh["E18:N18"].number_format = "0%"
    dash_sh["E18:N18"].font.size = 8
    dash_sh["E18:N18"].conditional_formats.clear()
    dash_sh["E18:N18"].conditional_formats.add_color_scale(
        ["#ffffff", "#22c55e"], thresholds=[0, 1], threshold_type="number"
    )

    dash_sh["D19"].value = "Pred:"
    dash_sh["D19"].font.bold = True
    dash_sh["E19"].formula2 = f"={FORWARD_SHEET}!M{p_start}"
    dash_sh["E19"].number_format = "0"
    dash_sh["E19"].font.bold = True
    dash_sh["E19"].color = "#dcfce7"
    dash_sh["G19"].value = "True:"
    dash_sh["G19"].font.bold = True
    dash_sh["H19"].formula2 = f"={FORWARD_SHEET}!N{p_start}"
    dash_sh["H19"].number_format = "0"
    dash_sh["H19"].font.bold = True
    await book.flush()

    # Right: 6 Live 16x16 Neuron Weight Heatmaps (L0 Neurons 0..5)
    for hm in dl["heatmaps"]:
        n_idx = hm["neuron_idx"]
        w_col_l = _col_letter(2 + n_idx)
        hdr_col_l = _col_letter(hm["start_col"])
        dash_sh[f"{hdr_col_l}{hm['hdr_row']}"].value = f"L0 Neuron {n_idx} Weights"
        dash_sh[f"{hdr_col_l}{hm['hdr_row']}"].font.bold = True
        dash_sh[f"{hdr_col_l}{hm['hdr_row']}"].font.size = 9

        hm_formulas = [
            [f"={WEIGHTS_SHEET}!{w_col_l}{w0_start + r_off * n + c_off}" for c_off in range(n)]
            for r_off in range(n)
        ]
        hm_rng = dash_sh[hm["range"]]
        hm_rng.formula2 = hm_formulas
        hm_rng.number_format = ";;;"
        hm_rng.conditional_formats.clear()
        hm_rng.conditional_formats.add_color_scale(
            ["#ef4444", "#111827", "#22c55e"],
            thresholds=[-0.25, 0, 0.25],
            threshold_type="number",
        )
        await book.flush()

    return dl


async def _read_sheet_matrix(sheet: xw.Sheet, row_count: int, col_count: int) -> list[list]:
    if row_count <= 0:
        return []
    last_col = _col_letter(col_count)
    all_rows = []
    for start in range(0, row_count, BATCH_SIZE):
        r1 = 2 + start
        r2 = min(1 + row_count, r1 + BATCH_SIZE - 1)
        chunk = await sheet[f"A{r1}:{last_col}{r2}"].options(ndim=2).get_value()
        all_rows.extend(chunk)
    return all_rows


def _style_header(ws, cell_range: str, fill_hex: str, text_hex: str = "FFFFFF", bold: bool = True):
    fill = PatternFill("solid", fgColor=fill_hex)
    font = Font(bold=bold, color=text_hex)
    for row in ws[cell_range]:
        for cell in row:
            cell.fill = fill
            cell.font = font


# ---------------------------------------------------------------------------
# User Scripts
# ---------------------------------------------------------------------------

@script(name="1. Setup Dataset Studio (Full Reset)")
async def setup_studio(book: xw.BookAsync):
    """Wipe ALL tabs in the workbook and rebuild fresh Viewer, Train_Data, and Test_Data."""
    existing = {s.name for s in book.sheets}
    tmp_sheet = book.sheets[TMP_RESET_SHEET] if TMP_RESET_SHEET in existing else book.sheets.add(TMP_RESET_SHEET)

    for s in list(book.sheets):
        if s.name != TMP_RESET_SHEET:
            s.delete()
    await book.flush()

    viewer = book.sheets.add(VIEWER_SHEET, before=tmp_sheet)
    train_sh = book.sheets.add(TRAIN_SHEET, after=viewer)
    test_sh = book.sheets.add(TEST_SHEET, after=train_sh)

    _init_viewer_layout(viewer, DEFAULT_N)
    _init_data_sheet_headers(train_sh, DEFAULT_N)
    _init_data_sheet_headers(test_sh, DEFAULT_N)

    tmp_sheet.delete()
    await book.flush()

    print(
        f"Workbook wiped and rebuilt cleanly (N={DEFAULT_N}). "
        "Adjust N/counts in Viewer if needed, upload .zip or train/test folders in Files, "
        "then run '2. Load Train & Test Dataset'."
    )


@script(name="2. Load Train & Test Dataset")
async def load_dataset(book: xw.BookAsync):
    """Load separated Train and Test MNIST images from a .zip or train/test folders in /data."""
    viewer, train_sh, test_sh = await _ensure_sheets(book)

    tr_existing, te_existing, locked_n = await _get_data_counts_and_n(train_sh, test_sh)
    if locked_n is not None:
        _set_n_locked_state(viewer, locked_n)
        await book.flush()
        print(
            f"Dataset already loaded (Train: {tr_existing}, Test: {te_existing}, N={locked_n}). "
            "Run '3. Clear Dataset (Unlock N)' before loading a new dataset or changing N."
        )
        return

    cfg = await viewer["B2:B6"].options(ndim=1).get_value()
    raw_n, _, raw_tr_pd, raw_te_pd, raw_seed = cfg

    try:
        n_float = float(raw_n)
        n = int(n_float)
        if n != n_float or not (1 <= n <= MAX_N):
            raise ValueError
    except (TypeError, ValueError):
        print(f"Invalid N in Viewer!B2 ({raw_n!r}). Must be an integer from 1 to {MAX_N}.")
        return

    try:
        train_per_digit = max(0, int(raw_tr_pd if raw_tr_pd is not None else DEFAULT_TRAIN_PER_DIGIT))
        test_per_digit = max(0, int(raw_te_pd if raw_te_pd is not None else DEFAULT_TEST_PER_DIGIT))
        seed = int(raw_seed if raw_seed is not None else DEFAULT_SEED)
    except (TypeError, ValueError):
        print("Train per Digit, Test per Digit, and Shuffle Seed must all be whole numbers.")
        return

    src_desc, grouped = _discover_sources()
    total_found_tr = sum(len(v) for v in grouped["train"].values())
    total_found_te = sum(len(v) for v in grouped["test"].values())

    if total_found_tr == 0 and total_found_te == 0:
        print(
            "No valid MNIST images found in /data. Upload either a .zip containing 'train/' and 'test/' "
            "folders, or drag separate 'train' and 'test' folders into Menu > Files > Import/Export."
        )
        return

    rng = random.Random(seed)
    train_items = _sample_split(grouped["train"], train_per_digit, rng, shuffle_all=True)
    test_items = _sample_split(grouped["test"], test_per_digit, rng, shuffle_all=False)

    _init_data_sheet_headers(train_sh, n)
    _init_data_sheet_headers(test_sh, n)
    _format_viewer_grid(viewer, n, clear_prev_n=MAX_N if n < DEFAULT_N else None)
    await book.flush()

    await _write_split_rows(train_sh, train_items, n, book)
    await _write_split_rows(test_sh, test_items, n, book)

    tr_count = len(train_items)
    te_count = len(test_items)

    _set_n_locked_state(viewer, n)
    viewer["B7"].value = "Train" if tr_count > 0 else "Test"
    viewer["B8"].value = 1
    viewer["B9"].value = tr_count
    viewer["B10"].value = te_count
    _apply_viewer_formulas(viewer, n, tr_count, te_count)
    await book.flush()

    print(
        f"Loaded from {src_desc} at N={n} -> Train: {tr_count} (found {total_found_tr}), "
        f"Test: {te_count} (found {total_found_te}). N is now locked at {n}."
    )


@script(name="3. Clear Dataset (Unlock N)")
async def clear_dataset(book: xw.BookAsync):
    """Clear Train_Data and Test_Data, reset Viewer, and unlock N."""
    viewer, train_sh, test_sh = await _ensure_sheets(book)
    tr_count, te_count, locked_n = await _get_data_counts_and_n(train_sh, test_sh)

    n_used = locked_n if locked_n is not None else DEFAULT_N
    last_col = _col_letter(13 + n_used * n_used)

    if tr_count > 0:
        train_sh[f"A2:{last_col}{1 + tr_count}"].clear()
    if te_count > 0:
        test_sh[f"A2:{last_col}{1 + te_count}"].clear()

    train_sh[f"N1:{last_col}1"].clear()
    test_sh[f"N1:{last_col}1"].clear()

    _format_viewer_grid(viewer, n_used, clear_prev_n=n_used)
    viewer["B9"].value = 0
    viewer["B10"].value = 0
    _apply_viewer_formulas(viewer, n_used, 0, 0)
    _set_n_unlocked_state(viewer)
    await book.flush()

    print("Cleared Train_Data and Test_Data. N is now unlocked in Viewer!B2.")


@script(name="4. Build / Rebuild Network (Step 2)")
async def build_network_weights(book: xw.BookAsync):
    """Build Max-Capacity Config, Init_Weights, and dynamic Weights (Batch<=16, Depth<=6, Width<=64)."""
    viewer, train_sh, test_sh = await _ensure_sheets(book)
    config_sh, init_w_sh, weights_sh = await _ensure_step2_sheets(book, viewer, test_sh)

    _, _, locked_n = await _get_data_counts_and_n(train_sh, test_sh)
    viewer_n = await viewer["B2"].get_value()
    n = locked_n if locked_n is not None else int(viewer_n or DEFAULT_N)
    n_in = n * n

    try:
        batch_size, depth, width, use_res, steps_f9, init_seed, _, _, mom, wd = await _read_config_params(config_sh)
    except (TypeError, ValueError):
        print("Config error: Check settings in Config!B4:B20.")
        return

    book.app.calculation = "manual"
    await book.flush()
    try:
        _, max_params = await _build_weights_core(book, config_sh, init_w_sh, weights_sh, n_in, init_seed)
    finally:
        book.app.calculation = "automatic"
        await book.flush()

    print(
        f"Built max-capacity weights ({MAX_DEPTH}x{MAX_WIDTH}, {max_params:,} max slots). "
        f"Active Config: Batch={batch_size}, Depth={depth}, Width={width}, Residuals={use_res}, "
        f"Momentum={mom}, WeightDecay={wd}, Steps/F9={steps_f9}."
    )


@script(name="5. Build Forward Pass (Step 3)")
async def build_forward_pass(book: xw.BookAsync):
    """Build pure-Excel dynamic Forward pass (Batch<=16, Depth<=6, Width<=64)."""
    viewer, train_sh, test_sh = await _ensure_sheets(book)
    tr_count, _, locked_n = await _get_data_counts_and_n(train_sh, test_sh)
    if tr_count == 0 or locked_n is None:
        print("Train_Data is empty. Run '2. Load Train & Test Dataset' first.")
        return

    n_in = locked_n * locked_n
    config_sh, init_w_sh, weights_sh = await _ensure_step2_sheets(book, viewer, test_sh)

    try:
        _, _, _, _, _, init_seed, _, _, _, _ = await _read_config_params(config_sh)
    except (TypeError, ValueError):
        print("Config error: Check Config!B4:B20.")
        return

    book.app.calculation = "manual"
    await book.flush()
    try:
        specs = await _ensure_synced_weights(book, config_sh, init_w_sh, weights_sh, n_in, init_seed)
        fwd_sh = await _ensure_sheet_after(book, FORWARD_SHEET, weights_sh)
        await _build_forward_core(book, config_sh, fwd_sh, tr_count, n_in, specs)
    finally:
        book.app.calculation = "automatic"
        await book.flush()

    print("Built dynamic pure-Excel Forward pass!")


@script(name="6. Build Backprop, Gradients & Velocity (Step 4)")
async def build_backprop_gradients(book: xw.BookAsync):
    """Build pure-Excel dynamic Backprop, Clipped Gradients, and Momentum Velocity tabs."""
    viewer, train_sh, test_sh = await _ensure_sheets(book)
    tr_count, _, locked_n = await _get_data_counts_and_n(train_sh, test_sh)
    if tr_count == 0 or locked_n is None:
        print("Train_Data is empty. Run '2. Load Train & Test Dataset' first.")
        return

    n_in = locked_n * locked_n
    config_sh, init_w_sh, weights_sh = await _ensure_step2_sheets(book, viewer, test_sh)

    try:
        _, _, _, _, _, init_seed, _, _, _, _ = await _read_config_params(config_sh)
    except (TypeError, ValueError):
        print("Config error: Check Config!B4:B20.")
        return

    book.app.calculation = "manual"
    await book.flush()
    try:
        specs = await _ensure_synced_weights(book, config_sh, init_w_sh, weights_sh, n_in, init_seed)
        fwd_sh = await _ensure_sheet_after(book, FORWARD_SHEET, weights_sh)
        fwd_layout = await _build_forward_core(book, config_sh, fwd_sh, tr_count, n_in, specs)

        bp_sh = await _ensure_sheet_after(book, BACKPROP_SHEET, fwd_sh)
        grad_sh = await _ensure_sheet_after(book, GRADIENTS_SHEET, bp_sh)
        vel_sh = await _ensure_sheet_after(book, VELOCITY_SHEET, grad_sh)
        await _build_backprop_gradients_velocity_core(book, bp_sh, grad_sh, vel_sh, specs, fwd_layout)
    finally:
        book.app.calculation = "automatic"
        await book.flush()

    print("Built dynamic pure-Excel Backprop, Gradients, and Velocity (Momentum) tabs!")


@script(name="7. Build Validation Tab (Step 5)")
async def build_validation_tab(book: xw.BookAsync):
    """Build pure-Excel Validation tab over Test_Data."""
    viewer, train_sh, test_sh = await _ensure_sheets(book)
    _, te_count, locked_n = await _get_data_counts_and_n(train_sh, test_sh)
    if te_count == 0 or locked_n is None:
        print("Test_Data is empty. Load Test images with '2. Load Train & Test Dataset' first.")
        return

    n_in = locked_n * locked_n
    config_sh, init_w_sh, weights_sh = await _ensure_step2_sheets(book, viewer, test_sh)

    try:
        _, _, _, _, _, init_seed, _, _, _, _ = await _read_config_params(config_sh)
    except (TypeError, ValueError):
        print("Config error: Check Config!B4:B20.")
        return

    book.app.calculation = "manual"
    await book.flush()
    try:
        specs = await _ensure_synced_weights(book, config_sh, init_w_sh, weights_sh, n_in, init_seed)

        existing = {s.name for s in book.sheets}
        anchor_sh = (
            book.sheets[VELOCITY_SHEET]
            if VELOCITY_SHEET in existing
            else (book.sheets[GRADIENTS_SHEET] if GRADIENTS_SHEET in existing else weights_sh)
        )
        val_sh = await _ensure_sheet_after(book, VALIDATION_SHEET, anchor_sh)

        await _build_validation_core(book, config_sh, val_sh, te_count, n_in, specs)
    finally:
        book.app.calculation = "automatic"
        await book.flush()

    print(f"Built dynamic pure-Excel Validation tab across {te_count} Test_Data images!")


@script(name="8. Build Drawing Pad Tab (Step 6)")
async def build_drawpad_tab(book: xw.BookAsync):
    """Build pure-Excel 28x28 Draw_Pad with thickening, auto-center/scale, and live classifier."""
    viewer, train_sh, test_sh = await _ensure_sheets(book)
    _, _, locked_n = await _get_data_counts_and_n(train_sh, test_sh)
    viewer_n = await viewer["B2"].get_value()
    n = locked_n if locked_n is not None else int(viewer_n or DEFAULT_N)
    n_in = n * n

    config_sh, init_w_sh, weights_sh = await _ensure_step2_sheets(book, viewer, test_sh)

    try:
        _, _, _, _, _, init_seed, _, _, _, _ = await _read_config_params(config_sh)
    except (TypeError, ValueError):
        print("Config error: Check Config!B4:B20.")
        return

    book.app.calculation = "manual"
    await book.flush()
    try:
        specs = await _ensure_synced_weights(book, config_sh, init_w_sh, weights_sh, n_in, init_seed)

        existing = {s.name for s in book.sheets}
        anchor_sh = (
            book.sheets[VALIDATION_SHEET]
            if VALIDATION_SHEET in existing
            else (
                book.sheets[VELOCITY_SHEET]
                if VELOCITY_SHEET in existing
                else (book.sheets[GRADIENTS_SHEET] if GRADIENTS_SHEET in existing else weights_sh)
            )
        )
        pad_sh = await _ensure_sheet_after(book, DRAWPAD_SHEET, anchor_sh)
        dp = await _build_drawpad_core(book, pad_sh, n, specs)
    finally:
        book.app.calculation = "automatic"
        await book.flush()

    print(
        f"Built 28x28 -> {n}x{n} Draw_Pad ({dp['canvas_rng']}) with stroke thickening + auto-center & scale!"
    )


@script(name="9. Build Dashboard Tab")
async def build_dashboard_tab(book: xw.BookAsync):
    """Build single-screen visual Dashboard tab (KPIs, Confusion Matrix & 6 Neuron Weight Heatmaps)."""
    viewer, train_sh, test_sh = await _ensure_sheets(book)
    tr_count, te_count, locked_n = await _get_data_counts_and_n(train_sh, test_sh)
    if tr_count == 0 or locked_n is None:
        print("Train_Data is empty. Run '2. Load Train & Test Dataset' first.")
        return

    n = locked_n
    n_in = n * n
    config_sh, init_w_sh, weights_sh = await _ensure_step2_sheets(book, viewer, test_sh)

    try:
        _, _, _, _, _, init_seed, _, _, _, _ = await _read_config_params(config_sh)
    except (TypeError, ValueError):
        print("Config error: Check Config!B4:B20.")
        return

    book.app.calculation = "manual"
    await book.flush()
    try:
        specs = await _ensure_synced_weights(book, config_sh, init_w_sh, weights_sh, n_in, init_seed)
        fwd_layout = _compute_forward_layout(n_in, specs)

        existing = {s.name for s in book.sheets}
        if FORWARD_SHEET not in existing:
            fwd_sh = await _ensure_sheet_after(book, FORWARD_SHEET, weights_sh)
            await _build_forward_core(book, config_sh, fwd_sh, tr_count, n_in, specs)
        if te_count > 0 and VALIDATION_SHEET not in existing:
            anchor_val = book.sheets[VELOCITY_SHEET] if VELOCITY_SHEET in existing else weights_sh
            val_sh = await _ensure_sheet_after(book, VALIDATION_SHEET, anchor_val)
            await _build_validation_core(book, config_sh, val_sh, te_count, n_in, specs)

        dash_sh = await _ensure_sheet_after(book, DASHBOARD_SHEET, config_sh)
        await _build_dashboard_core(book, dash_sh, n, te_count, specs, fwd_layout)
    finally:
        book.app.calculation = "automatic"
        await book.flush()

    print("Built single-screen visual Dashboard tab with 6 live 16x16 Neuron Weight Heatmaps!")


@script(name="10. Export Iterative .xlsx (Option 2)")
async def export_iterative_xlsx(book: xw.BookAsync):
    """Export standalone .xlsx with Momentum, Weight Decay, 28x28 Auto-Center Draw_Pad & Iterative Calc."""
    viewer, train_sh, test_sh = await _ensure_sheets(book)
    tr_count, te_count, locked_n = await _get_data_counts_and_n(train_sh, test_sh)
    if tr_count == 0 or locked_n is None:
        print("Train_Data is empty. Run '2. Load Train & Test Dataset' first.")
        return

    n = locked_n
    n_in = n * n
    config_sh, init_w_sh, weights_sh = await _ensure_step2_sheets(book, viewer, test_sh)

    try:
        batch_size, depth, width, use_res, steps_f9, init_seed, lr, grad_clip, momentum, weight_decay = await _read_config_params(config_sh)
    except (TypeError, ValueError):
        print("Config error: Check Config!B4:B20.")
        return

    v_cfg = await viewer["B4:B6"].options(ndim=1).get_value()
    tr_pd = int(v_cfg[0] if v_cfg[0] is not None else DEFAULT_TRAIN_PER_DIGIT)
    te_pd = int(v_cfg[1] if v_cfg[1] is not None else DEFAULT_TEST_PER_DIGIT)
    shuf_seed = int(v_cfg[2] if v_cfg[2] is not None else DEFAULT_SEED)

    specs = _build_max_layer_specs(n_in)
    fwd_layout = _compute_forward_layout(n_in, specs)
    bp_layout = _compute_backprop_layout(specs)
    val_layout = _compute_validation_layout(n_in, te_count, specs) if te_count > 0 else None
    dp = _compute_drawpad_layout(n, specs)

    total_data_cols = 13 + n_in
    tr_rows = await _read_sheet_matrix(train_sh, tr_count, total_data_cols)
    te_rows = await _read_sheet_matrix(test_sh, te_count, total_data_cols)

    np_rng = np.random.default_rng(init_seed)
    for spec in specs:
        spec["w_vals"] = np.round(np_rng.normal(0.0, spec["init_std"], size=(spec["in_dim"], spec["out_dim"])), 6).tolist()
        spec["b_vals"] = [[0.0] * spec["out_dim"]]

    wb = openpyxl.Workbook()
    ws_viewer = wb.active
    ws_viewer.title = VIEWER_SHEET
    ws_cfg = wb.create_sheet(CONFIG_SHEET)
    ws_tr = wb.create_sheet(TRAIN_SHEET)
    ws_te = wb.create_sheet(TEST_SHEET)
    ws_init = wb.create_sheet(INIT_WEIGHTS_SHEET)
    ws_w = wb.create_sheet(WEIGHTS_SHEET)
    ws_fwd = wb.create_sheet(FORWARD_SHEET)
    ws_bp = wb.create_sheet(BACKPROP_SHEET)
    ws_grad = wb.create_sheet(GRADIENTS_SHEET)
    ws_vel = wb.create_sheet(VELOCITY_SHEET)
    ws_val = wb.create_sheet(VALIDATION_SHEET) if val_layout else None
    ws_pad = wb.create_sheet(DRAWPAD_SHEET)
    ws_dash = wb.create_sheet(DASHBOARD_SHEET, 2)

    wb.calculation = CalcProperties(
        calcMode="manual",
        iterate=True,
        iterateCount=steps_f9,
        iterateDelta=0.0,
        fullCalcOnLoad=True,
    )

    # ---- 1. Viewer ----
    ws_viewer["A1"] = "MNIST Dataset Studio"
    ws_viewer["A1"].font = Font(bold=True, size=13)
    v_labels = [
        "Grid Size (N)", "N Lock Status", "Train per Digit (0=All)", "Test per Digit (0=All)",
        "Shuffle Seed", "View Split", "Sample Index", "Train Samples", "Test Samples",
        "Filename", "True Label (0–9)", "One-Hot Target",
    ]
    for idx, lbl in enumerate(v_labels, start=2):
        ws_viewer[f"A{idx}"] = lbl
        ws_viewer[f"A{idx}"].font = Font(bold=True)
    ws_viewer.column_dimensions["A"].width = 24
    ws_viewer.column_dimensions["B"].width = 30
    ws_viewer.column_dimensions["C"].width = 3

    ws_viewer["B2"] = n
    ws_viewer["B3"] = f"LOCKED at N={n}"
    ws_viewer["B4"] = tr_pd
    ws_viewer["B5"] = te_pd
    ws_viewer["B6"] = shuf_seed
    ws_viewer["B7"] = "Train" if tr_count > 0 else "Test"
    ws_viewer["B8"] = 1
    ws_viewer["B9"] = tr_count
    ws_viewer["B10"] = te_count

    dv_split = DataValidation(type="list", formula1='"Train,Test"', allow_blank=False)
    ws_viewer.add_data_validation(dv_split)
    dv_split.add("B7")

    tr_end = 1 + tr_count
    te_end = 1 + te_count
    if tr_count > 0 and te_count > 0:
        ws_viewer["B11"] = f'=IFERROR(IF($B$7="Train", INDEX(Train_Data!$B$2:$B${tr_end}, $B$8), INDEX(Test_Data!$B$2:$B${te_end}, $B$8)), "")'
        ws_viewer["B12"] = f'=IFERROR(IF($B$7="Train", INDEX(Train_Data!$C$2:$C${tr_end}, $B$8), INDEX(Test_Data!$C$2:$C${te_end}, $B$8)), "")'
        oh_tr = '&" "&'.join(f"INDEX(Train_Data!${_col_letter(4+d)}$2:${_col_letter(4+d)}${tr_end}, $B$8)" for d in range(10))
        oh_te = '&" "&'.join(f"INDEX(Test_Data!${_col_letter(4+d)}$2:${_col_letter(4+d)}${te_end}, $B$8)" for d in range(10))
        ws_viewer["B13"] = f'=IFERROR(IF($B$7="Train", {oh_tr}, {oh_te}), "")'
    else:
        src = TRAIN_SHEET if tr_count > 0 else TEST_SHEET
        end_r = tr_end if tr_count > 0 else te_end
        ws_viewer["B11"] = f'=IFERROR(INDEX({src}!$B$2:$B${end_r}, $B$8), "")'
        ws_viewer["B12"] = f'=IFERROR(INDEX({src}!$C$2:$C${end_r}, $B$8), "")'
        oh_expr = '&" "&'.join(f"INDEX({src}!${_col_letter(4+d)}$2:${_col_letter(4+d)}${end_r}, $B$8)" for d in range(10))
        ws_viewer["B13"] = f'=IFERROR({oh_expr}, "")'

    for r_off in range(n):
        ws_viewer.row_dimensions[2 + r_off].height = VIEWER_CELL_PTS
        for c_off in range(n):
            col_l = _col_letter(4 + c_off)
            if r_off == 0:
                ws_viewer.column_dimensions[col_l].width = 2.7
            px_col = _col_letter(14 + r_off * n + c_off)
            cell = ws_viewer.cell(row=2 + r_off, column=4 + c_off)
            if tr_count > 0 and te_count > 0:
                cell.value = f'=IFERROR(IF($B$7="Train", INDEX(Train_Data!{px_col}$2:{px_col}${tr_end}, $B$8), INDEX(Test_Data!{px_col}$2:{px_col}${te_end}, $B$8)), "")'
            else:
                src = TRAIN_SHEET if tr_count > 0 else TEST_SHEET
                end_r = tr_end if tr_count > 0 else te_end
                cell.value = f'=IFERROR(INDEX({src}!{px_col}$2:{px_col}${end_r}, $B$8), "")'
            cell.number_format = "0.00"
            cell.font = Font(size=7, color="3B82F6")

    last_v_col = _col_letter(3 + n)
    ws_viewer.conditional_formatting.add(
        f"D2:{last_v_col}{1 + n}",
        ColorScaleRule(start_type="num", start_value=0, start_color="000000", end_type="num", end_value=1, end_color="FFFFFF"),
    )

    # ---- 2. Config ----
    ws_cfg["A1"] = "Neural Network Config (Pure-Excel Standalone — Zero Python Needed)"
    ws_cfg["A1"].font = Font(bold=True, size=13)
    c_labels = [
        "Grid Size (N)", "Input Features (N^2)", f"Active Batch Size (1–{MAX_BATCH})",
        f"Active Hidden Depth (0–{MAX_DEPTH})", f"Active Hidden Width (1–{MAX_WIDTH})",
        "Hidden Residuals Enabled", "Steps per F9 (Baked)", "Weight Init Seed",
        "Learning Rate", "Gradient Clip", "Mode", "Active Parameters",
        "Step", "Train Batch Loss", "Train Batch Accuracy", "Test Loss", "Test Accuracy",
        "Momentum (Beta, 0–0.99)", "Weight Decay (L2 Lambda)",
    ]
    for idx, lbl in enumerate(c_labels, start=2):
        ws_cfg[f"A{idx}"] = lbl
        ws_cfg[f"A{idx}"].font = Font(bold=True)
    ws_cfg.column_dimensions["A"].width = 32
    ws_cfg.column_dimensions["B"].width = 20
    ws_cfg.column_dimensions["C"].width = 3

    ws_cfg["B2"] = f"={VIEWER_SHEET}!B2"
    ws_cfg["B3"] = "=B2*B2"
    ws_cfg["B4"] = batch_size
    ws_cfg["B5"] = depth
    ws_cfg["B6"] = width
    ws_cfg["B7"] = use_res
    ws_cfg["B8"] = steps_f9
    ws_cfg["B9"] = init_seed
    ws_cfg["B10"] = lr
    ws_cfg["B10"].number_format = "0.0000"
    ws_cfg["B11"] = grad_clip
    ws_cfg["B11"].number_format = "0.0000"
    ws_cfg["B12"] = "RESET"
    ws_cfg["B13"] = "=B3*B6+B6+B5*(B6*B6+B6)+B6*10+10"
    ws_cfg["B13"].number_format = "#,##0"
    ws_cfg["B14"] = '=IF($B$12="RESET", 0, IF($B$12="TRAIN", B14+1, B14))'
    ws_cfg["B14"].number_format = "#,##0"
    ws_cfg["B15"] = f"={FORWARD_SHEET}!D3"
    ws_cfg["B15"].number_format = "0.0000"
    ws_cfg["B16"] = f"={FORWARD_SHEET}!E3"
    ws_cfg["B16"].number_format = "0.0%"
    if val_layout:
        ws_cfg["B17"] = f"={VALIDATION_SHEET}!B3"
        ws_cfg["B17"].number_format = "0.0000"
        ws_cfg["B18"] = f"={VALIDATION_SHEET}!B4"
        ws_cfg["B18"].number_format = "0.0%"
    ws_cfg["B19"] = momentum
    ws_cfg["B19"].number_format = "0.0000"
    ws_cfg["B20"] = weight_decay
    ws_cfg["B20"].number_format = "0.0000"

    dv_b = DataValidation(type="whole", operator="between", formula1=1, formula2=MAX_BATCH, allow_blank=False)
    dv_d = DataValidation(type="whole", operator="between", formula1=0, formula2=MAX_DEPTH, allow_blank=False)
    dv_w = DataValidation(type="whole", operator="between", formula1=1, formula2=MAX_WIDTH, allow_blank=False)
    dv_res = DataValidation(type="list", formula1='"TRUE,FALSE"', allow_blank=False)
    dv_mode = DataValidation(type="list", formula1='"RESET,TRAIN,PAUSE"', allow_blank=False)
    dv_mom = DataValidation(type="decimal", operator="between", formula1=0, formula2=0.99, allow_blank=False)
    dv_wd = DataValidation(type="decimal", operator="between", formula1=0, formula2=0.1, allow_blank=False)
    for dv, target in (
        (dv_b, "B4"), (dv_d, "B5"), (dv_w, "B6"), (dv_res, "B7"),
        (dv_mode, "B12"), (dv_mom, "B19"), (dv_wd, "B20"),
    ):
        ws_cfg.add_data_validation(dv)
        dv.add(target)

    map_hdrs = [
        "Layer_Idx", "Layer_Name", "Role", "Status",
        "Max_In", "Max_Out", "Max_Params", "W_Range", "b_Range", "Z_Range", "A_Range",
    ]
    for col_off, h in enumerate(map_hdrs):
        ws_cfg.cell(row=1, column=4 + col_off, value=h)
    _style_header(ws_cfg, "D1:N1", "1E293B")
    for col_l, w_ch in (("D", 10), ("E", 18), ("F", 15), ("G", 14), ("H", 10), ("I", 10), ("J", 12), ("K", 14), ("L", 14), ("M", 14), ("N", 14)):
        ws_cfg.column_dimensions[col_l].width = w_ch

    fwd_z_map = {b["spec"]["idx"]: b["z_rng"] for b in fwd_layout["hidden_blocks"]}
    fwd_a_map = {b["spec"]["idx"]: b["a_rng"] for b in fwd_layout["hidden_blocks"]}
    fwd_z_map[len(specs) - 1] = fwd_layout["logits_rng"]
    fwd_a_map[len(specs) - 1] = fwd_layout["probs_rng"]

    for s_idx, spec in enumerate(specs):
        r = 2 + s_idx
        status_expr = f'=IF(D{r}<=$B$5, IF($B$7, "ACTIVE (Res)", "ACTIVE"), "BYPASSED")' if spec["kind"] == "hidden" else "ACTIVE"
        row_vals = [
            spec["idx"], spec["name"], spec["role"], status_expr,
            spec["in_dim"], spec["out_dim"], spec["params"],
            spec["w_range"], spec["b_range"], fwd_z_map[spec["idx"]], fwd_a_map[spec["idx"]],
        ]
        for c_off, val in enumerate(row_vals):
            ws_cfg.cell(row=r, column=4 + c_off, value=val)

    ws_cfg["A22"] = "How to Use (Pure Excel):"
    ws_cfg["A22"].font = Font(bold=True, size=11)
    ws_cfg["A23"] = "1. Edit Batch/Depth/Width/Residuals/Momentum/Decay with Mode = RESET, then press F9 once."
    ws_cfg["A24"] = f"2. Set Mode = TRAIN (B12) and press F9 to run {steps_f9} SGD+Momentum steps per keypress."
    ws_cfg["A25"] = "3. Set Mode = PAUSE (and Formulas > Calculation Options > Automatic) for live Draw_Pad & Viewer."

    # ---- 3. Train_Data & Test_Data ----
    data_headers = ["Sample_Idx", "Filename", "Label", *[f"y_{d}" for d in range(10)], *[f"p_{i}" for i in range(n_in)]]
    for ws_d, rows_d in ((ws_tr, tr_rows), (ws_te, te_rows)):
        ws_d.append(data_headers)
        _style_header(ws_d, f"A1:{_col_letter(len(data_headers))}1", "1E293B")
        for r in rows_d:
            ws_d.append(r)

    # ---- 4. Init_Weights, Weights (Iterative via Velocity!), Gradients, Velocity ----
    ws_init["A1"] = f"Initial Base Weights (Max {MAX_DEPTH}x{MAX_WIDTH})"
    ws_init["A1"].font = Font(bold=True, size=12)
    ws_w["A1"] = "Live Circular Weights (Updates via Velocity + Auto-Scales on RESET)"
    ws_w["A1"].font = Font(bold=True, size=12)
    ws_grad["A1"] = "Clipped Gradients (Mirrors Weights 1-to-1)"
    ws_grad["A1"].font = Font(bold=True, size=12)
    ws_vel["A1"] = "Momentum Velocity (v = Beta*v + Grad + Lambda*W)"
    ws_vel["A1"].font = Font(bold=True, size=12)

    raw_blocks_by_idx = {b["spec"]["idx"]: b for b in bp_layout["raw_grad_blocks"]}

    for spec in specs:
        idx = spec["idx"]
        in_dim = spec["in_dim"]
        out_dim = spec["out_dim"]
        hdr_row = spec["hdr_row"]
        col_hdr_row = spec["col_hdr_row"]
        w_start = spec["w_start"]
        b_row = spec["b_row"]
        raw_start = raw_blocks_by_idx[idx]["dw_start"]

        hdr_title = f"{spec['name']} ({spec['role']})"
        for ws_m, fill_hex in ((ws_init, "E2E8F0"), (ws_w, "DBEAFE"), (ws_grad, "FCE7F3"), (ws_vel, "E0F2FE")):
            ws_m[f"A{hdr_row}"] = hdr_title
            ws_m[f"B{hdr_row}"] = f"Max W: {in_dim}x{out_dim}"
            ws_m[f"C{hdr_row}"] = f"Max b: 1x{out_dim}"
            _style_header(ws_m, f"A{hdr_row}:C{hdr_row}", fill_hex, text_hex="111827")
            ws_m[f"A{col_hdr_row}"] = "in \\ out"
            for j in range(out_dim):
                ws_m.cell(row=col_hdr_row, column=2 + j, value=f"u_{j}").font = Font(bold=True)
            for i in range(in_dim):
                ws_m.cell(row=w_start + i, column=1, value=f"in_{i}")
            ws_m.cell(row=b_row, column=1, value="bias")

        for i in range(in_dim):
            r = w_start + i
            for j in range(out_dim):
                c = 2 + j
                col_l = _col_letter(c)
                addr = f"{col_l}{r}"
                reset_expr = _weight_reset_expr(spec, addr)
                ws_init.cell(row=r, column=c, value=spec["w_vals"][i][j]).number_format = "0.0000"
                ws_w.cell(
                    row=r, column=c,
                    value=f'=IF(Config!$B$12="RESET", {reset_expr}, IF(Config!$B$12="TRAIN", IF(ISNUMBER({addr}), {addr}-Config!$B$10*Velocity!{addr}, {reset_expr}), {addr}))',
                ).number_format = "0.0000"
                ws_grad.cell(
                    row=r, column=c,
                    value=f"=MAX(-Config!$B$11, MIN(Config!$B$11, Backprop!{col_l}{raw_start + i}))",
                ).number_format = "0.0000"
                ws_vel.cell(
                    row=r, column=c,
                    value=f'=IF(Config!$B$12="RESET", 0, IF(Config!$B$12="TRAIN", IF(ISNUMBER({addr}), Config!$B$19*{addr}+Gradients!{addr}+Config!$B$20*Weights!{addr}, 0), {addr}))',
                ).number_format = "0.0000"

        for j in range(out_dim):
            c = 2 + j
            col_l = _col_letter(c)
            addr = f"{col_l}{b_row}"
            ws_init.cell(row=b_row, column=c, value=0.0).number_format = "0.0000"
            ws_w.cell(
                row=b_row, column=c,
                value=f'=IF(Config!$B$12="RESET", Init_Weights!{addr}, IF(Config!$B$12="TRAIN", IF(ISNUMBER({addr}), {addr}-Config!$B$10*Velocity!{addr}, Init_Weights!{addr}), {addr}))',
            ).number_format = "0.0000"
            ws_grad.cell(
                row=b_row, column=c,
                value=f"=MAX(-Config!$B$11, MIN(Config!$B$11, Backprop!{col_l}{raw_start + in_dim}))",
            ).number_format = "0.0000"
            ws_vel.cell(
                row=b_row, column=c,
                value=f'=IF(Config!$B$12="RESET", 0, IF(Config!$B$12="TRAIN", IF(ISNUMBER({addr}), Config!$B$19*{addr}+Gradients!{addr}, 0), {addr}))',
            ).number_format = "0.0000"

    # ---- 5. Forward ----
    ws_fwd["A1"] = f"Forward Pass (Max Capacity: Batch {MAX_BATCH}, Depth {MAX_DEPTH}, Width {MAX_WIDTH})"
    ws_fwd["A1"].font = Font(bold=True, size=13)
    for idx, h in enumerate(["Step", "Active_Batch", "Train_Samples", "Batch_Loss", "Batch_Accuracy"], start=1):
        ws_fwd.cell(row=2, column=idx, value=h)
    _style_header(ws_fwd, "A2:E2", "1E293B")
    ws_fwd["A3"] = f"={CONFIG_SHEET}!B14"
    ws_fwd["B3"] = f"={CONFIG_SHEET}!B4"
    ws_fwd["C3"] = f"={VIEWER_SHEET}!B9"
    ws_fwd["D3"] = f'=AVERAGEIFS(P{fwd_layout["p_start"]}:P{fwd_layout["p_end"]}, A{fwd_layout["p_start"]}:A{fwd_layout["p_end"]}, "<="&{CONFIG_SHEET}!$B$4)'
    ws_fwd["D3"].number_format = "0.0000"
    ws_fwd["E3"] = f'=AVERAGEIFS(O{fwd_layout["p_start"]}:O{fwd_layout["p_end"]}, A{fwd_layout["p_start"]}:A{fwd_layout["p_end"]}, "<="&{CONFIG_SHEET}!$B$4)'
    ws_fwd["E3"].number_format = "0.0%"

    in_start = fwd_layout["in_start"]
    ws_fwd["A5"] = f"Batch Input (X: {MAX_BATCH}x{n_in}) & One-Hot Targets (Y: {MAX_BATCH}x10)"
    _style_header(ws_fwd, "A5:A5", "E2E8F0", text_hex="111827")
    in_hdrs = ["Batch_#", "Train_Idx", "Label", *[f"y_{d}" for d in range(10)], *[f"p_{i}" for i in range(n_in)]]
    for col_off, h in enumerate(in_hdrs):
        ws_fwd.cell(row=6, column=1 + col_off, value=h).font = Font(bold=True)

    for k in range(MAX_BATCH):
        r = in_start + k
        ws_fwd.cell(row=r, column=1, value=k + 1)
        ws_fwd.cell(row=r, column=2, value=f"=1+MOD({CONFIG_SHEET}!$B$14*{CONFIG_SHEET}!$B$4+{k}, MAX(1, {VIEWER_SHEET}!$B$9))")
        ws_fwd.cell(row=r, column=3, value=f"=INDEX({TRAIN_SHEET}!$C$2:$C${tr_end}, B{r})")
        for d in range(10):
            col_l = _col_letter(4 + d)
            ws_fwd.cell(row=r, column=4 + d, value=f"=INDEX({TRAIN_SHEET}!{col_l}$2:{col_l}${tr_end}, $B{r})")
        for p_i in range(n_in):
            col_l = _col_letter(14 + p_i)
            ws_fwd.cell(row=r, column=14 + p_i, value=f"=INDEX({TRAIN_SHEET}!{col_l}$2:{col_l}${tr_end}, $B{r})").number_format = "0.00"

    for b_pos, blk in enumerate(fwd_layout["hidden_blocks"]):
        spec = blk["spec"]
        idx = spec["idx"]
        out_dim = spec["out_dim"]
        w_rng = f"{WEIGHTS_SHEET}!{spec['w_range']}"
        b_rng = f"{WEIGHTS_SHEET}!{spec['b_range']}"

        if spec["kind"] == "hidden":
            ws_fwd[f"A{blk['z_hdr']}"] = f"{spec['name']} Pre-Activation Z{idx} = MMULT(prev, W) + b + Res*prev"
            z_expr = f"=MMULT({blk['prev_act_rng']}, {w_rng})+{b_rng}+({CONFIG_SHEET}!$B$7*1)*{blk['prev_act_rng']}"
        else:
            ws_fwd[f"A{blk['z_hdr']}"] = f"{spec['name']} Pre-Activation Z{idx} = MMULT(X, W0) + b0"
            z_expr = f"=MMULT({blk['prev_act_rng']}, {w_rng})+{b_rng}"

        _style_header(ws_fwd, f"A{blk['z_hdr']}:A{blk['z_hdr']}", "DBEAFE", text_hex="111827")
        ws_fwd.cell(row=blk["z_col_hdr"], column=1, value="Batch_#").font = Font(bold=True)
        for j in range(out_dim):
            ws_fwd.cell(row=blk["z_col_hdr"], column=2 + j, value=f"u_{j}").font = Font(bold=True)
        for k in range(MAX_BATCH):
            ws_fwd.cell(row=blk["z_start"] + k, column=1, value=k + 1)
            for c in range(2, 2 + out_dim):
                ws_fwd.cell(row=blk["z_start"] + k, column=c).number_format = "0.0000"
        ws_fwd[f"B{blk['z_start']}"] = ArrayFormula(ref=blk["z_rng"], text=z_expr)

        ws_fwd[f"A{blk['a_hdr']}"] = f"{spec['name']} ReLU/Bypass A{idx}"
        _style_header(ws_fwd, f"A{blk['a_hdr']}:A{blk['a_hdr']}", "DCFCE7", text_hex="111827")
        ws_fwd.cell(row=blk["a_col_hdr"], column=1, value="Batch_#").font = Font(bold=True)
        for j in range(out_dim):
            ws_fwd.cell(row=blk["a_col_hdr"], column=2 + j, value=f"u_{j}").font = Font(bold=True)
        for k in range(MAX_BATCH):
            r_a = blk["a_start"] + k
            r_z = blk["z_start"] + k
            ws_fwd.cell(row=r_a, column=1, value=k + 1)
            for j in range(out_dim):
                col_l = _col_letter(2 + j)
                if spec["kind"] == "hidden":
                    prev_a_row = fwd_layout["hidden_blocks"][b_pos - 1]["a_start"] + k
                    a_expr = f"=IF({idx}<={CONFIG_SHEET}!$B$5, IF({j}<{CONFIG_SHEET}!$B$6, MAX(0, {col_l}{r_z}), 0), {col_l}{prev_a_row})"
                else:
                    a_expr = f"=IF({j}<{CONFIG_SHEET}!$B$6, MAX(0, {col_l}{r_z}), 0)"
                ws_fwd.cell(row=r_a, column=2 + j, value=a_expr).number_format = "0.0000"

    out_spec = specs[-1]
    w_out_rng = f"{WEIGHTS_SHEET}!{out_spec['w_range']}"
    b_out_rng = f"{WEIGHTS_SHEET}!{out_spec['b_range']}"
    l_start = fwd_layout["l_start"]
    ws_fwd[f"A{fwd_layout['l_hdr']}"] = f"{out_spec['name']} Logits ({MAX_BATCH}x10)"
    _style_header(ws_fwd, f"A{fwd_layout['l_hdr']}:A{fwd_layout['l_hdr']}", "DBEAFE", text_hex="111827")
    for c_off, h in enumerate(["Batch_#", *[f"d_{d}" for d in range(10)], "", "Max_Logit"]):
        ws_fwd.cell(row=fwd_layout["l_col_hdr"], column=1 + c_off, value=h).font = Font(bold=True)
    ws_fwd[f"B{l_start}"] = ArrayFormula(
        ref=fwd_layout["logits_rng"],
        text=f"=MMULT({fwd_layout['last_hidden_act_rng']}, {w_out_rng})+{b_out_rng}",
    )
    for k in range(MAX_BATCH):
        r = l_start + k
        ws_fwd.cell(row=r, column=1, value=k + 1)
        for c in range(2, 12):
            ws_fwd.cell(row=r, column=c).number_format = "0.0000"
        ws_fwd.cell(row=r, column=13, value=f"=MAX(B{r}:K{r})").number_format = "0.0000"

    e_start = fwd_layout["e_start"]
    ws_fwd[f"A{fwd_layout['e_hdr']}"] = "Numerically Stable EXP(Logit - Max_Logit)"
    _style_header(ws_fwd, f"A{fwd_layout['e_hdr']}:A{fwd_layout['e_hdr']}", "E2E8F0", text_hex="111827")
    for c_off, h in enumerate(["Batch_#", *[f"d_{d}" for d in range(10)], "", "Sum_Exp"]):
        ws_fwd.cell(row=fwd_layout["e_col_hdr"], column=1 + c_off, value=h).font = Font(bold=True)
    for k in range(MAX_BATCH):
        er = e_start + k
        lr_row = l_start + k
        ws_fwd.cell(row=er, column=1, value=k + 1)
        for c in range(2, 12):
            ws_fwd.cell(row=er, column=c, value=f"=EXP({_col_letter(c)}{lr_row}-$M{lr_row})").number_format = "0.0000"
        ws_fwd.cell(row=er, column=13, value=f"=SUM(B{er}:K{er})").number_format = "0.0000"

    p_start = fwd_layout["p_start"]
    ws_fwd[f"A{fwd_layout['p_hdr']}"] = "Softmax Probabilities & Batch Loss / Accuracy"
    _style_header(ws_fwd, f"A{fwd_layout['p_hdr']}:A{fwd_layout['p_hdr']}", "FEF3C7", text_hex="111827")
    for c_off, h in enumerate(["Batch_#", *[f"d_{d}" for d in range(10)], "", "Pred_Digit", "True_Label", "Correct", "CrossEntropy_Loss"]):
        ws_fwd.cell(row=fwd_layout["p_col_hdr"], column=1 + c_off, value=h).font = Font(bold=True)
    for k in range(MAX_BATCH):
        pr = p_start + k
        er = e_start + k
        ir = in_start + k
        ws_fwd.cell(row=pr, column=1, value=k + 1)
        for c in range(2, 12):
            ws_fwd.cell(row=pr, column=c, value=f"={_col_letter(c)}{er}/$M{er}").number_format = "0.000"
        ws_fwd.cell(row=pr, column=13, value=f"=MATCH(MAX(B{pr}:K{pr}), B{pr}:K{pr}, 0)-1")
        ws_fwd.cell(row=pr, column=14, value=f"=C{ir}")
        ws_fwd.cell(row=pr, column=15, value=f"=IF(M{pr}=N{pr}, 1, 0)")
        ws_fwd.cell(row=pr, column=16, value=f"=-LN(MAX(1E-12, SUMPRODUCT($D{ir}:$M{ir}, B{pr}:K{pr})))").number_format = "0.0000"

    # ---- 6. Backprop ----
    ws_bp["A1"] = "Backpropagation & Raw Weight Gradients (Dynamic Batch/Depth/Width)"
    ws_bp["A1"].font = Font(bold=True, size=13)

    dz_s = bp_layout["dz_out_start"]
    ws_bp[f"A{bp_layout['dz_out_hdr']}"] = f"Output Gradient dZ{len(specs)-1} (Active Batch Masked)"
    _style_header(ws_bp, f"A{bp_layout['dz_out_hdr']}:A{bp_layout['dz_out_hdr']}", "FEE2E2", text_hex="111827")
    for c_off, h in enumerate(["Batch_#", *[f"d_{d}" for d in range(10)]]):
        ws_bp.cell(row=bp_layout["dz_out_col"], column=1 + c_off, value=h).font = Font(bold=True)
    for k in range(MAX_BATCH):
        r = dz_s + k
        p_row = p_start + k
        y_row = in_start + k
        ws_bp.cell(row=r, column=1, value=k + 1)
        for c in range(10):
            ws_bp.cell(
                row=r, column=2 + c,
                value=f"=IF($A{r}<={CONFIG_SHEET}!$B$4, ({FORWARD_SHEET}!{_col_letter(2 + c)}{p_row}-{FORWARD_SHEET}!{_col_letter(4 + c)}{y_row})/{CONFIG_SHEET}!$B$4, 0)",
            ).number_format = "0.0000"

    fwd_z_starts = {b["spec"]["idx"]: b["z_start"] for b in fwd_layout["hidden_blocks"]}
    for rblk in bp_layout["rev_blocks"]:
        idx = rblk["idx"]
        spec = rblk["spec"]
        out_dim = spec["out_dim"]
        next_spec = specs[idx + 1]
        next_dz_rng = bp_layout["dz_by_idx"][idx + 1]
        next_w_rng = f"{WEIGHTS_SHEET}!{next_spec['w_range']}"

        if next_spec["kind"] == "output":
            da_label = f"{spec['name']} dA{idx} = MMULT(dZ{idx+1}, W{idx+1}^T)"
            da_expr = f"=MMULT({next_dz_rng}, TRANSPOSE({next_w_rng}))"
        else:
            next_da_rng = bp_layout["da_by_idx"][idx + 1]
            da_label = f"{spec['name']} dA{idx} (Active Backprop + Bypass Pass-Through)"
            da_expr = (
                f"=MMULT({next_dz_rng}, TRANSPOSE({next_w_rng}))"
                f"+({CONFIG_SHEET}!$B$7*1)*{next_dz_rng}"
                f"+((({idx + 1}>{CONFIG_SHEET}!$B$5)*1)*{next_da_rng})"
            )

        ws_bp[f"A{rblk['da_hdr']}"] = da_label
        _style_header(ws_bp, f"A{rblk['da_hdr']}:A{rblk['da_hdr']}", "FFEDD5", text_hex="111827")
        ws_bp.cell(row=rblk["da_col"], column=1, value="Batch_#").font = Font(bold=True)
        for j in range(out_dim):
            ws_bp.cell(row=rblk["da_col"], column=2 + j, value=f"u_{j}").font = Font(bold=True)
        for k in range(MAX_BATCH):
            ws_bp.cell(row=rblk["da_start"] + k, column=1, value=k + 1)
            for c in range(2, 2 + out_dim):
                ws_bp.cell(row=rblk["da_start"] + k, column=c).number_format = "0.0000"
        ws_bp[f"B{rblk['da_start']}"] = ArrayFormula(ref=rblk["da_rng"], text=da_expr)

        ws_bp[f"A{rblk['dz_hdr']}"] = f"{spec['name']} dZ{idx} (Masked by Depth & Width & ReLU)"
        _style_header(ws_bp, f"A{rblk['dz_hdr']}:A{rblk['dz_hdr']}", "FEE2E2", text_hex="111827")
        ws_bp.cell(row=rblk["dz_col"], column=1, value="Batch_#").font = Font(bold=True)
        for j in range(out_dim):
            ws_bp.cell(row=rblk["dz_col"], column=2 + j, value=f"u_{j}").font = Font(bold=True)
        fz_start = fwd_z_starts[idx]
        for k in range(MAX_BATCH):
            r_dz = rblk["dz_start"] + k
            r_da = rblk["da_start"] + k
            ws_bp.cell(row=r_dz, column=1, value=k + 1)
            for j in range(out_dim):
                col_l = _col_letter(2 + j)
                if spec["kind"] == "hidden":
                    dz_expr = f"=IF(AND({idx}<={CONFIG_SHEET}!$B$5, {j}<{CONFIG_SHEET}!$B$6, {FORWARD_SHEET}!{col_l}{fz_start + k}>0), {col_l}{r_da}, 0)"
                else:
                    dz_expr = f"=IF(AND({j}<{CONFIG_SHEET}!$B$6, {FORWARD_SHEET}!{col_l}{fz_start + k}>0), {col_l}{r_da}, 0)"
                ws_bp.cell(row=r_dz, column=2 + j, value=dz_expr).number_format = "0.0000"

    fwd_a_rng_by_idx = {b["spec"]["idx"]: b["a_rng"] for b in fwd_layout["hidden_blocks"]}
    dz_se_by_idx = {b["idx"]: (b["dz_start"], b["dz_end"]) for b in bp_layout["rev_blocks"]}
    dz_se_by_idx[len(specs) - 1] = (bp_layout["dz_out_start"], bp_layout["dz_out_end"])

    for rgrad in bp_layout["raw_grad_blocks"]:
        spec = rgrad["spec"]
        idx = spec["idx"]
        in_dim = spec["in_dim"]
        out_dim = spec["out_dim"]
        prev_act_rng = f"{FORWARD_SHEET}!{fwd_layout['x_rng']}" if idx == 0 else f"{FORWARD_SHEET}!{fwd_a_rng_by_idx[idx - 1]}"
        dz_rng = bp_layout["dz_by_idx"][idx]
        dz_s_row, dz_e_row = dz_se_by_idx[idx]

        ws_bp[f"A{rgrad['hdr_row']}"] = f"Raw dW{idx}, db{idx} ({spec['name']})"
        _style_header(ws_bp, f"A{rgrad['hdr_row']}:C{rgrad['hdr_row']}", "E2E8F0", text_hex="111827")
        ws_bp.cell(row=rgrad["col_hdr_row"], column=1, value="in \\ out").font = Font(bold=True)
        for j in range(out_dim):
            ws_bp.cell(row=rgrad["col_hdr_row"], column=2 + j, value=f"u_{j}").font = Font(bold=True)
        for i in range(in_dim):
            ws_bp.cell(row=rgrad["dw_start"] + i, column=1, value=f"in_{i}")
            for c in range(2, 2 + out_dim):
                ws_bp.cell(row=rgrad["dw_start"] + i, column=c).number_format = "0.0000"
        ws_bp.cell(row=rgrad["db_row"], column=1, value="bias")

        ws_bp[f"B{rgrad['dw_start']}"] = ArrayFormula(
            ref=rgrad["dw_range"],
            text=f"=MMULT(TRANSPOSE({prev_act_rng}), {dz_rng})",
        )
        for j in range(out_dim):
            c = 2 + j
            col_l = _col_letter(c)
            ws_bp.cell(row=rgrad["db_row"], column=c, value=f"=SUM({col_l}{dz_s_row}:{col_l}{dz_e_row})").number_format = "0.0000"

    # ---- 7. Validation ----
    if ws_val is not None and val_layout is not None:
        vl_start, vl_end = val_layout["l_start"], val_layout["l_end"]
        ws_val["A1"] = "Validation Suite (Test_Data — Live Config Width/Depth/Residuals)"
        ws_val["A1"].font = Font(bold=True, size=13)
        ws_val.column_dimensions["A"].width = 18
        ws_val.column_dimensions["B"].width = 14
        ws_val.column_dimensions["C"].width = 3

        for r_off, lbl in enumerate(["Test Samples", "Test Loss", "Test Accuracy", "Correct / Total"], start=2):
            ws_val[f"A{r_off}"] = lbl
            ws_val[f"A{r_off}"].font = Font(bold=True)

        ws_val["B2"] = f"={VIEWER_SHEET}!B10"
        ws_val["B2"].number_format = "#,##0"
        ws_val["B3"] = f"=AVERAGE(Q{vl_start}:Q{vl_end})"
        ws_val["B3"].number_format = "0.0000"
        ws_val["B4"] = f"=AVERAGE(P{vl_start}:P{vl_end})"
        ws_val["B4"].number_format = "0.0%"
        ws_val["B5"] = f'=SUM(P{vl_start}:P{vl_end})&" / "&B2'

        ws_val["D2"] = "Confusion Matrix (Rows = True Digit 0–9, Cols = Predicted Digit 0–9)"
        ws_val["D2"].font = Font(bold=True)
        for c_off, h in enumerate(["True \\ Pred", *list(range(10)), "Total", "Digit Acc"]):
            ws_val.cell(row=3, column=4 + c_off, value=h)
        _style_header(ws_val, "D3:P3", "1E293B")

        for d in range(10):
            r = 4 + d
            ws_val.cell(row=r, column=4, value=d).font = Font(bold=True)
            for p in range(10):
                col_l = _col_letter(5 + p)
                ws_val.cell(row=r, column=5 + p, value=f"=COUNTIFS($O${vl_start}:$O${vl_end}, $D{r}, $N${vl_start}:$N${vl_end}, {col_l}$3)")
            ws_val.cell(row=r, column=15, value=f"=SUM(E{r}:N{r})")
            diag_col = _col_letter(5 + d)
            ws_val.cell(row=r, column=16, value=f"=IF(O{r}>0, {diag_col}{r}/O{r}, 0)").number_format = "0.0%"

        ws_val["D14"] = "Pred Total"
        for p in range(10):
            col_l = _col_letter(5 + p)
            ws_val.cell(row=14, column=5 + p, value=f"=SUM({col_l}4:{col_l}13)")
        ws_val["O14"] = "=SUM(O4:O13)"
        ws_val["P14"] = "=B4"
        ws_val["P14"].number_format = "0.0%"
        _style_header(ws_val, "D14:P14", "E2E8F0", text_hex="111827")

        ws_val.conditional_formatting.add(
            "E4:N13",
            ColorScaleRule(start_type="num", start_value=0, start_color="FFFFFF", end_type="num", end_value=max(1, te_count // 10), end_color="3B82F6"),
        )

        for b_pos, blk in enumerate(val_layout["hidden_blocks"]):
            spec = blk["spec"]
            idx = spec["idx"]
            out_dim = spec["out_dim"]
            w_rng = f"{WEIGHTS_SHEET}!{spec['w_range']}"
            b_rng = f"{WEIGHTS_SHEET}!{spec['b_range']}"

            if spec["kind"] == "hidden":
                ws_val[f"A{blk['z_hdr']}"] = f"{spec['name']} Pre-Activation Z{idx} = MMULT(prev, W) + b + Res*prev"
                z_expr = f"=MMULT({blk['prev_act_rng']}, {w_rng})+{b_rng}+({CONFIG_SHEET}!$B$7*1)*{blk['prev_act_rng']}"
            else:
                ws_val[f"A{blk['z_hdr']}"] = f"{spec['name']} Pre-Activation Z{idx} = MMULT(Test, W0) + b0"
                z_expr = f"=MMULT({blk['prev_act_rng']}, {w_rng})+{b_rng}"

            _style_header(ws_val, f"A{blk['z_hdr']}:A{blk['z_hdr']}", "DBEAFE", text_hex="111827")
            ws_val.cell(row=blk["z_col_hdr"], column=1, value="Test_#").font = Font(bold=True)
            for j in range(out_dim):
                ws_val.cell(row=blk["z_col_hdr"], column=2 + j, value=f"u_{j}").font = Font(bold=True)
            for k in range(te_count):
                ws_val.cell(row=blk["z_start"] + k, column=1, value=k + 1)
                for c in range(2, 2 + out_dim):
                    ws_val.cell(row=blk["z_start"] + k, column=c).number_format = "0.0000"
            ws_val[f"B{blk['z_start']}"] = ArrayFormula(ref=blk["z_rng"], text=z_expr)

            ws_val[f"A{blk['a_hdr']}"] = f"{spec['name']} ReLU/Bypass A{idx}"
            _style_header(ws_val, f"A{blk['a_hdr']}:A{blk['a_hdr']}", "DCFCE7", text_hex="111827")
            ws_val.cell(row=blk["a_col_hdr"], column=1, value="Test_#").font = Font(bold=True)
            for j in range(out_dim):
                ws_val.cell(row=blk["a_col_hdr"], column=2 + j, value=f"u_{j}").font = Font(bold=True)
            for k in range(te_count):
                r_a = blk["a_start"] + k
                r_z = blk["z_start"] + k
                ws_val.cell(row=r_a, column=1, value=k + 1)
                for j in range(out_dim):
                    col_l = _col_letter(2 + j)
                    if spec["kind"] == "hidden":
                        prev_a_row = val_layout["hidden_blocks"][b_pos - 1]["a_start"] + k
                        a_expr = f"=IF({idx}<={CONFIG_SHEET}!$B$5, IF({j}<{CONFIG_SHEET}!$B$6, MAX(0, {col_l}{r_z}), 0), {col_l}{prev_a_row})"
                    else:
                        a_expr = f"=IF({j}<{CONFIG_SHEET}!$B$6, MAX(0, {col_l}{r_z}), 0)"
                    ws_val.cell(row=r_a, column=2 + j, value=a_expr).number_format = "0.0000"

        ws_val[f"A{val_layout['l_hdr']}"] = f"{out_spec['name']} Test Logits & Per-Sample Results ({te_count}x10)"
        _style_header(ws_val, f"A{val_layout['l_hdr']}:A{val_layout['l_hdr']}", "FEF3C7", text_hex="111827")
        for c_off, h in enumerate(["Test_#", *[f"d_{d}" for d in range(10)], "", "Max_Logit", "Pred_Digit", "True_Label", "Correct", "Test_Loss"]):
            ws_val.cell(row=val_layout["l_col_hdr"], column=1 + c_off, value=h).font = Font(bold=True)
        ws_val[f"B{vl_start}"] = ArrayFormula(
            ref=val_layout["logits_rng"],
            text=f"=MMULT({val_layout['last_hidden_act_rng']}, {w_out_rng})+{b_out_rng}",
        )
        for k in range(te_count):
            r = vl_start + k
            tr = 2 + k
            ws_val.cell(row=r, column=1, value=k + 1)
            for c in range(2, 12):
                ws_val.cell(row=r, column=c).number_format = "0.0000"
            ws_val.cell(row=r, column=13, value=f"=MAX(B{r}:K{r})").number_format = "0.0000"
            ws_val.cell(row=r, column=14, value=f"=MATCH(M{r}, B{r}:K{r}, 0)-1")
            ws_val.cell(row=r, column=15, value=f"={TEST_SHEET}!C{tr}")
            ws_val.cell(row=r, column=16, value=f"=IF(N{r}=O{r}, 1, 0)")
            lse_terms = "+".join(f"EXP({_col_letter(c)}{r}-$M{r})" for c in range(2, 12))
            ws_val.cell(row=r, column=17, value=f"=M{r}+LN({lse_terms})-SUMPRODUCT({TEST_SHEET}!$D{tr}:$M{tr}, B{r}:K{r})").number_format = "0.0000"

    # ---- 8. Draw_Pad (28x28 -> Thickened -> Auto-Center & Scale -> NxN) ----
    m = dp["m"]
    pc = dp["pred_col"]
    pc0, pc1, pc2 = _col_letter(pc), _col_letter(pc + 1), _col_letter(pc + 2)

    ws_pad["A1"] = f"Interactive {m}x{m} Drawing Pad -> Auto-Centered {n}x{n} Classifier"
    ws_pad["A1"].font = Font(bold=True, size=13)
    ws_pad["B2"] = f"Tip: Ctrl+drag cells on B4:{dp['canvas_end_col_l']}{dp['canvas_end_row']}, type 1 + Ctrl+Enter (or Insert > Checkbox). Delete clears."
    ws_pad["B2"].font = Font(color="475569")

    ws_pad[f"{pc0}2"] = "Smooth / Thicken?"
    ws_pad[f"{pc0}2"].font = Font(bold=True)
    ws_pad[f"{pc1}2"] = True
    ws_pad[f"{pc1}2"].fill = PatternFill("solid", fgColor="F1F5F9")
    dv_smooth = DataValidation(type="list", formula1='"TRUE,FALSE"', allow_blank=False)
    ws_pad.add_data_validation(dv_smooth)
    dv_smooth.add(f"{pc1}2")

    ws_pad[f"{pc0}3"] = "Auto-Center & Scale?"
    ws_pad[f"{pc0}3"].font = Font(bold=True)
    ws_pad[f"{pc1}3"] = True
    ws_pad[f"{pc1}3"].fill = PatternFill("solid", fgColor="F1F5F9")
    dv_auto = DataValidation(type="list", formula1='"TRUE,FALSE"', allow_blank=False)
    ws_pad.add_data_validation(dv_auto)
    dv_auto.add(f"{pc1}3")

    ws_pad.column_dimensions["A"].width = 18
    for c in range(dp["canvas_start_col"], dp["preview_end_col"] + 2):
        ws_pad.column_dimensions[_col_letter(c)].width = 3.5

    ws_pad["B3"] = f"Drawing Canvas ({m}x{m}: TRUE/1 = Ink, FALSE/0 = Empty)"
    ws_pad["B3"].font = Font(bold=True)
    p_col_l = _col_letter(dp["preview_start_col"])
    ws_pad[f"{p_col_l}3"] = f"MNIST-Normalized Preview ({n}x{n})"
    ws_pad[f"{p_col_l}3"].font = Font(bold=True)

    dark_fill = PatternFill("solid", fgColor="0F172A")
    dark_font = Font(color="0F172A", size=7)
    small_font = Font(size=7)

    for r_off in range(m):
        ws_pad.row_dimensions[dp["canvas_start_row"] + r_off].height = PAD_CELL_PTS
        rr = dp["raw_start"] + r_off
        for c_off in range(m):
            c_cell = ws_pad.cell(row=dp["canvas_start_row"] + r_off, column=dp["canvas_start_col"] + c_off, value=False)
            c_cell.fill = dark_fill
            c_cell.font = dark_font

            raw_cell_addr = f"{_col_letter(2 + c_off)}{dp['canvas_start_row'] + r_off}"
            c_raw = ws_pad.cell(
                row=rr,
                column=2 + c_off,
                value=f"=IF(ISLOGICAL({raw_cell_addr}), IF({raw_cell_addr}, 1, 0), IF(ISNUMBER({raw_cell_addr}), MIN(1, MAX(0, {raw_cell_addr})), 0))",
            )
            c_raw.number_format = "0.00"
            c_raw.font = small_font

            c_thick = ws_pad.cell(
                row=dp["thick_start"] + r_off,
                column=2 + c_off,
                value=_drawpad_thicken_formula(r_off, c_off, m, dp["raw_start"], dp["smooth_cell_ref"]),
            )
            c_thick.number_format = "0.00"
            c_thick.font = small_font

        # Row profile
        ws_pad[f"{dp['row_sum_col']}{rr}"] = f"=SUM(B{rr}:{dp['canvas_end_col_l']}{rr})"
        ws_pad[f"{dp['min_r_col']}{rr}"] = f"=IF({dp['row_sum_col']}{rr}>0, {r_off}, {m})"
        ws_pad[f"{dp['max_r_col']}{rr}"] = f"=IF({dp['row_sum_col']}{rr}>0, {r_off}, -1)"
        ws_pad[f"{dp['r_idx_col']}{rr}"] = r_off
        for prof_col in (dp["row_sum_col"], dp["min_r_col"], dp["max_r_col"], dp["r_idx_col"]):
            ws_pad[f"{prof_col}{rr}"].font = small_font

    for c_off in range(m):
        col_l = _col_letter(2 + c_off)
        ws_pad[f"{col_l}{dp['col_sum_row']}"] = f"=SUM({col_l}{dp['raw_start']}:{col_l}{dp['raw_end']})"
        ws_pad[f"{col_l}{dp['min_col_row']}"] = f"=IF({col_l}{dp['col_sum_row']}>0, {c_off}, {m})"
        ws_pad[f"{col_l}{dp['max_col_row']}"] = f"=IF({col_l}{dp['col_sum_row']}>0, {c_off}, -1)"
        ws_pad[f"{col_l}{dp['c_idx_row']}"] = c_off
        for pr_r in (dp["col_sum_row"], dp["min_col_row"], dp["max_col_row"], dp["c_idx_row"]):
            ws_pad[f"{col_l}{pr_r}"].font = small_font

    ws_pad.conditional_formatting.add(
        dp["canvas_rng"],
        FormulaRule(
            formula=["OR(B4=TRUE, N(B4)>0)"],
            stopIfTrue=True,
            fill=PatternFill("solid", fgColor="FFFFFF"),
            font=Font(color="FFFFFF", size=7),
        ),
    )

    ws_pad[f"A{dp['raw_hdr']}"] = f"Raw Numeric Canvas ({m}x{m})"
    ws_pad[f"A{dp['raw_hdr']}"].font = Font(bold=True)
    ws_pad[f"A{dp['thick_hdr']}"] = f"Thickened Stroke Canvas ({m}x{m})"
    ws_pad[f"A{dp['thick_hdr']}"].font = Font(bold=True)

    # Metrics block
    ml, mv, mr = dp["metrics_col_lbl"], dp["metrics_col_val"], dp["metrics_start_row"]
    rs_c, mr_c, xr_c, ri_c = dp["row_sum_col"], dp["min_r_col"], dp["max_r_col"], dp["r_idx_col"]
    rs, re = dp["raw_start"], dp["raw_end"]
    end_c = dp["canvas_end_col_l"]
    m_items = [
        ("Total Ink", f"=SUM(B{rs}:{end_c}{re})"),
        ("Center Y", f"=IF({mv}{mr}>0, SUMPRODUCT({rs_c}{rs}:{rs_c}{re}, {ri_c}{rs}:{ri_c}{re})/{mv}{mr}, {(m - 1) / 2})"),
        ("Center X", f"=IF({mv}{mr}>0, SUMPRODUCT(B{dp['col_sum_row']}:{end_c}{dp['col_sum_row']}, B{dp['c_idx_row']}:{end_c}{dp['c_idx_row']})/{mv}{mr}, {(m - 1) / 2})"),
        ("Digit Span", f"=IF({mv}{mr}>0, MAX(1, MAX({xr_c}{rs}:{xr_c}{re})-MIN({mr_c}{rs}:{mr_c}{re})+1, MAX(B{dp['max_col_row']}:{end_c}{dp['max_col_row']})-MIN(B{dp['min_col_row']}:{end_c}{dp['min_col_row']})+1), 20)"),
        ("Scale Ratio", f"=IF({dp['autoscale_cell_ref']}, {mv}{mr + 3}/({n}*20/28), {m}/{n})"),
        ("Target Cy", f"=IF({dp['autoscale_cell_ref']}, {mv}{mr + 1}, {(m - 1) / 2})"),
        ("Target Cx", f"=IF({dp['autoscale_cell_ref']}, {mv}{mr + 2}, {(m - 1) / 2})"),
    ]
    for off, (lbl, expr) in enumerate(m_items):
        ws_pad[f"{ml}{mr + off}"] = lbl
        ws_pad[f"{ml}{mr + off}"].font = Font(bold=True, size=8)
        c_mv = ws_pad[f"{mv}{mr + off}"]
        c_mv.value = expr
        c_mv.number_format = "0.00"
        c_mv.font = small_font

    # Src_R & Src_C tables
    ws_pad[f"A{dp['src_r_hdr']}"] = "Resample Row Coords (out_r, src_r, r0, r1, dr)"
    ws_pad[f"A{dp['src_r_hdr']}"].font = Font(bold=True)
    for r_off in range(n):
        sr = dp["src_r_start"] + r_off
        vals = [r_off, f"=${mv}${mr + 5}+(B{sr}-{(n - 1) / 2})*${mv}${mr + 4}", f"=INT(C{sr})", f"=D{sr}+1", f"=C{sr}-D{sr}"]
        for c_i, v in enumerate(vals):
            cell = ws_pad.cell(row=sr, column=2 + c_i, value=v)
            cell.font = small_font

    ws_pad[f"A{dp['src_c_hdr']}"] = "Resample Col Coords (out_c, src_c, c0, c1, dc)"
    ws_pad[f"A{dp['src_c_hdr']}"].font = Font(bold=True)
    for c_off in range(n):
        sc = dp["src_c_start"] + c_off
        vals = [c_off, f"=${mv}${mr + 6}+(B{sc}-{(n - 1) / 2})*${mv}${mr + 4}", f"=INT(C{sc})", f"=D{sc}+1", f"=C{sc}-D{sc}"]
        for c_i, v in enumerate(vals):
            cell = ws_pad.cell(row=sc, column=2 + c_i, value=v)
            cell.font = small_font

    # Preview N x N (Bilinear)
    for r_off in range(n):
        for c_off in range(n):
            c_prev = ws_pad.cell(
                row=dp["canvas_start_row"] + r_off,
                column=dp["preview_start_col"] + c_off,
                value=_drawpad_bilinear_formula(r_off, c_off, dp),
            )
            c_prev.number_format = "0.00"
            c_prev.font = Font(size=7, color="3B82F6")

    ws_pad.conditional_formatting.add(
        dp["preview_rng"],
        ColorScaleRule(start_type="num", start_value=0, start_color="000000", end_type="num", end_value=1, end_color="FFFFFF"),
    )

    # Flattened 1 x N^2
    ws_pad[f"A{dp['flat_hdr']}"] = f"Flattened Network Input (1x{dp['n_in']})"
    ws_pad[f"A{dp['flat_hdr']}"].font = Font(bold=True)
    flat_idx = 0
    for r_off in range(n):
        for c_off in range(n):
            src_addr = f"{_col_letter(dp['preview_start_col'] + c_off)}{dp['canvas_start_row'] + r_off}"
            c_flat = ws_pad.cell(row=dp["flat_row"], column=2 + flat_idx, value=f"={src_addr}")
            c_flat.number_format = "0.00"
            c_flat.font = small_font
            flat_idx += 1

    for b_pos, blk in enumerate(dp["hidden_blocks"]):
        spec = blk["spec"]
        idx = spec["idx"]
        out_dim = spec["out_dim"]
        w_rng = f"{WEIGHTS_SHEET}!{spec['w_range']}"
        b_rng = f"{WEIGHTS_SHEET}!{spec['b_range']}"

        if spec["kind"] == "hidden":
            ws_pad[f"A{blk['z_hdr']}"] = f"{spec['name']} Z{idx} (+Res)"
            z_expr = f"=MMULT({blk['prev_act_rng']}, {w_rng})+{b_rng}+({CONFIG_SHEET}!$B$7*1)*{blk['prev_act_rng']}"
        else:
            ws_pad[f"A{blk['z_hdr']}"] = f"{spec['name']} Z{idx}"
            z_expr = f"=MMULT({blk['prev_act_rng']}, {w_rng})+{b_rng}"

        ws_pad[f"A{blk['z_hdr']}"].font = Font(bold=True)
        ws_pad[f"B{blk['z_row']}"] = ArrayFormula(ref=blk["z_rng"], text=z_expr)
        for c in range(2, 2 + out_dim):
            c_z = ws_pad.cell(row=blk["z_row"], column=c)
            c_z.number_format = "0.00"
            c_z.font = small_font

        ws_pad[f"A{blk['a_hdr']}"] = f"{spec['name']} A{idx}"
        ws_pad[f"A{blk['a_hdr']}"].font = Font(bold=True)
        for j in range(out_dim):
            col_l = _col_letter(2 + j)
            if spec["kind"] == "hidden":
                prev_a_row = dp["hidden_blocks"][b_pos - 1]["a_row"]
                a_expr = f"=IF({idx}<={CONFIG_SHEET}!$B$5, IF({j}<{CONFIG_SHEET}!$B$6, MAX(0, {col_l}{blk['z_row']}), 0), {col_l}{prev_a_row})"
            else:
                a_expr = f"=IF({j}<{CONFIG_SHEET}!$B$6, MAX(0, {col_l}{blk['z_row']}), 0)"
            c_a = ws_pad.cell(row=blk["a_row"], column=2 + j, value=a_expr)
            c_a.number_format = "0.00"
            c_a.font = small_font

    ws_pad[f"A{dp['l_hdr']}"] = "Output Logits (1x10)"
    ws_pad[f"A{dp['l_hdr']}"].font = Font(bold=True)
    ws_pad[f"B{dp['l_row']}"] = ArrayFormula(
        ref=dp["logits_rng"],
        text=f"=MMULT({dp['last_hidden_act_rng']}, {w_out_rng})+{b_out_rng}",
    )
    for c in range(2, 12):
        c_l = ws_pad.cell(row=dp["l_row"], column=c)
        c_l.number_format = "0.00"
        c_l.font = small_font
    ws_pad[f"M{dp['l_row']}"] = f"=MAX(B{dp['l_row']}:K{dp['l_row']})"
    ws_pad[f"M{dp['l_row']}"].number_format = "0.00"
    ws_pad[f"M{dp['l_row']}"].font = small_font

    ws_pad[f"A{dp['e_hdr']}"] = "Exp Shifted (1x10)"
    ws_pad[f"A{dp['e_hdr']}"].font = Font(bold=True)
    for c in range(2, 12):
        c_e = ws_pad.cell(row=dp["e_row"], column=c, value=f"=EXP({_col_letter(c)}{dp['l_row']}-$M{dp['l_row']})")
        c_e.number_format = "0.00"
        c_e.font = small_font
    ws_pad[f"M{dp['e_row']}"] = f"=SUM(B{dp['e_row']}:K{dp['e_row']})"
    ws_pad[f"M{dp['e_row']}"].number_format = "0.00"
    ws_pad[f"M{dp['e_row']}"].font = small_font

    ws_pad[f"A{dp['p_hdr']}"] = "Softmax Probabilities (0–9)"
    ws_pad[f"A{dp['p_hdr']}"].font = Font(bold=True)
    for c in range(2, 12):
        c_p = ws_pad.cell(row=dp["p_row"], column=c, value=f"={_col_letter(c)}{dp['e_row']}/$M{dp['e_row']}")
        c_p.number_format = "0%"
        c_p.font = small_font

    ws_pad.column_dimensions[pc0].width = 18
    ws_pad.column_dimensions[pc1].width = 13
    ws_pad.column_dimensions[pc2].width = 22

    ws_pad[f"{pc0}5"] = "Predicted Digit"
    ws_pad[f"{pc0}5"].font = Font(bold=True)
    ws_pad[f"{pc1}5"] = f"=MATCH(MAX({dp['probs_rng']}), {dp['probs_rng']}, 0)-1"
    ws_pad[f"{pc1}5"].number_format = "0"
    ws_pad[f"{pc1}5"].font = Font(bold=True, size=20)
    ws_pad[f"{pc1}5"].fill = PatternFill("solid", fgColor="DCFCE7")

    ws_pad[f"{pc0}6"] = "Confidence"
    ws_pad[f"{pc0}6"].font = Font(bold=True)
    ws_pad[f"{pc1}6"] = f"=MAX({dp['probs_rng']})"
    ws_pad[f"{pc1}6"].number_format = "0.0%"
    ws_pad[f"{pc1}6"].font = Font(bold=True)

    for c_off, h in enumerate(["Digit", "Prob", "Confidence Bar"]):
        ws_pad.cell(row=8, column=pc + c_off, value=h)
    _style_header(ws_pad, f"{pc0}8:{pc2}8", "1E293B")

    for d in range(10):
        r = 9 + d
        prob_cell = f"{_col_letter(2 + d)}${dp['p_row']}"
        ws_pad.cell(row=r, column=pc, value=d).number_format = "0"
        c_p = ws_pad.cell(row=r, column=pc + 1, value=f"={prob_cell}")
        c_p.number_format = "0.0%"
        c_b = ws_pad.cell(row=r, column=pc + 2, value=f'=REPT("█", ROUND({prob_cell}*20, 0))')
        c_b.font = Font(color="2563EB")

    # ---- 9. Dashboard ----
    dl = _compute_dashboard_layout(n)
    dp_start = fwd_layout["p_start"]
    w0_start = specs[0]["w_start"]

    ws_dash["A1"] = "Excel Neural Network — Live Training Dashboard"
    ws_dash["A1"].font = Font(bold=True, size=14)
    ws_dash.row_dimensions[1].height = 24
    ws_dash.row_dimensions[2].height = 18

    ws_dash.column_dimensions["A"].width = 18
    ws_dash.column_dimensions["B"].width = 20
    ws_dash.column_dimensions["C"].width = 2.5
    ws_dash.column_dimensions["D"].width = 10
    for c_l in ("E", "F", "G", "H", "I", "J", "K", "L", "M", "N"):
        ws_dash.column_dimensions[c_l].width = 4.6
    ws_dash.column_dimensions["O"].width = 7
    ws_dash.column_dimensions["P"].width = 7.5
    ws_dash.column_dimensions["Q"].width = 2.5
    for c in range(dl["hm_start_col"], dl["hm_end_col"] + 1):
        ws_dash.column_dimensions[_col_letter(c)].width = 2.4
    for r in range(3, dl["last_row"] + 1):
        ws_dash.row_dimensions[r].height = DASH_CELL_PTS

    ws_dash["A2"] = "Training Status & Metrics"
    ws_dash["A2"].font = Font(bold=True)
    dash_kpis = [
        ("Mode (Config!B12)", f"={CONFIG_SHEET}!B12", None),
        ("Step", f"={CONFIG_SHEET}!B14", "#,##0"),
        ("Learning Rate", f"={CONFIG_SHEET}!B10", "0.0000"),
        ("Architecture", f'="B"&{CONFIG_SHEET}!B4&" • D"&{CONFIG_SHEET}!B5&" • W"&{CONFIG_SHEET}!B6&IF({CONFIG_SHEET}!B7," (Res)","")', None),
        ("Active Params", f"={CONFIG_SHEET}!B13", "#,##0"),
        ("Train Batch Loss", f"={CONFIG_SHEET}!B15", "0.0000"),
        ("Train Batch Acc", f"={CONFIG_SHEET}!B16", "0.0%"),
        ("Test Loss", f"={CONFIG_SHEET}!B17" if te_count > 0 else "", "0.0000"),
        ("Test Accuracy", f"={CONFIG_SHEET}!B18" if te_count > 0 else "", "0.0%"),
    ]
    for off, (lbl, formula, num_fmt) in enumerate(dash_kpis):
        r = 3 + off
        c_lbl = ws_dash.cell(row=r, column=1, value=lbl)
        c_lbl.font = Font(bold=True, size=9)
        c_val = ws_dash.cell(row=r, column=2, value=formula)
        c_val.font = Font(size=9)
        if num_fmt:
            c_val.number_format = num_fmt
    ws_dash["B11"].font = Font(bold=True, size=11)
    ws_dash["B11"].fill = PatternFill("solid", fgColor="DCFCE7")

    ws_dash["A13"] = "Set Mode on Config!B12, then press F9 here!"
    ws_dash["A13"].font = Font(size=8, color="64748B")

    ws_dash["D2"] = "Live 10×10 Confusion Matrix (Unseen Test_Data)"
    ws_dash["D2"].font = Font(bold=True)
    if te_count > 0:
        for r in range(3, 15):
            for c in range(4, 17):
                col_l = _col_letter(c)
                cell = ws_dash.cell(row=r, column=c, value=f"={VALIDATION_SHEET}!{col_l}{r}")
                cell.font = Font(size=9, bold=(r == 3 or c == 4))
                if r == 3:
                    cell.fill = PatternFill("solid", fgColor="1E293B")
                    cell.font = Font(size=9, bold=True, color="FFFFFF")
                elif r == 14:
                    cell.fill = PatternFill("solid", fgColor="E2E8F0")
                if r >= 4:
                    cell.number_format = "0.0%" if c == 16 else "0"
        ws_dash.conditional_formatting.add(
            "E4:N13",
            ColorScaleRule(start_type="num", start_value=0, start_color="FFFFFF", end_type="num", end_value=max(1, te_count // 10), end_color="3B82F6"),
        )

    ws_dash["D16"] = "Sample #1 Live Output Probabilities (0–9)"
    ws_dash["D16"].font = Font(bold=True)
    for c_off, h in enumerate(["Digit", *list(range(10))]):
        ws_dash.cell(row=17, column=4 + c_off, value=h)
    _style_header(ws_dash, "D17:N17", "1E293B")
    ws_dash["D18"] = "Prob"
    ws_dash["D18"].font = Font(bold=True, size=9)
    for d in range(10):
        c_p = ws_dash.cell(row=18, column=5 + d, value=f"={FORWARD_SHEET}!{_col_letter(2 + d)}{dp_start}")
        c_p.number_format = "0%"
        c_p.font = Font(size=8)
    ws_dash.conditional_formatting.add(
        "E18:N18",
        ColorScaleRule(start_type="num", start_value=0, start_color="FFFFFF", end_type="num", end_value=1, end_color="22C55E"),
    )

    ws_dash["D19"] = "Pred:"
    ws_dash["D19"].font = Font(bold=True, size=9)
    ws_dash["E19"] = f"={FORWARD_SHEET}!M{dp_start}"
    ws_dash["E19"].number_format = "0"
    ws_dash["E19"].font = Font(bold=True, size=9)
    ws_dash["E19"].fill = PatternFill("solid", fgColor="DCFCE7")
    ws_dash["G19"] = "True:"
    ws_dash["G19"].font = Font(bold=True, size=9)
    ws_dash["H19"] = f"={FORWARD_SHEET}!N{dp_start}"
    ws_dash["H19"].number_format = "0"
    ws_dash["H19"].font = Font(bold=True, size=9)

    hm_rule = ColorScaleRule(
        start_type="num", start_value=-0.25, start_color="EF4444",
        mid_type="num", mid_value=0, mid_color="111827",
        end_type="num", end_value=0.25, end_color="22C55E",
    )
    for hm in dl["heatmaps"]:
        n_idx = hm["neuron_idx"]
        w_col_l = _col_letter(2 + n_idx)
        hdr_col_l = _col_letter(hm["start_col"])
        ws_dash[f"{hdr_col_l}{hm['hdr_row']}"] = f"L0 Neuron {n_idx} Weights"
        ws_dash[f"{hdr_col_l}{hm['hdr_row']}"].font = Font(bold=True, size=9)
        for r_off in range(n):
            for c_off in range(n):
                cell = ws_dash.cell(
                    row=hm["start_row"] + r_off,
                    column=hm["start_col"] + c_off,
                    value=f"={WEIGHTS_SHEET}!{w_col_l}{w0_start + r_off * n + c_off}",
                )
                cell.number_format = ";;;"
        ws_dash.conditional_formatting.add(hm["range"], hm_rule)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    wb.save(EXPORT_XLSX_PATH)

    print(
        f"Exported standalone '{EXPORT_XLSX_PATH.name}' (13 tabs incl. Dashboard, Momentum={momentum}, "
        f"WeightDecay={weight_decay}, 28x28 Auto-Center Draw_Pad, Steps/F9={steps_f9})!"
    )