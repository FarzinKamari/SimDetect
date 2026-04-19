from pathlib import Path
from datetime import datetime
from typing import Dict, List

import numpy as np
import streamlit as st
from imageio.v2 import imread

from backend import compare_batch, compute_similarity, list_metrics
from utils import SUPPORTED_EXTS, make_results_df

import warnings
warnings.filterwarnings("ignore", message="The parameter 'pretrained' is deprecated")
warnings.filterwarnings("ignore", message="Arguments other than a weight enum")

# Page config
st.set_page_config(page_title="SimDetect v1.0.0", page_icon="🖼️", layout="wide")

# Page section paddings and some aesthetics
st.markdown(
    """
    <style>
      /* Bring contents a bit higher */
      .block-container { padding-top: 1.75rem; padding-bottom: 0.75rem; }

      /* Slightly tighten vertical gaps between elements */
      div[data-testid="stVerticalBlock"] { gap: 0.6rem; }

      /* Sidebar: reduce spacing/padding so metrics fit better */
      section[data-testid="stSidebar"] .block-container { padding-top: 0.75rem; }
      section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] { gap: 0.35rem; }
      section[data-testid="stSidebar"] label { line-height: 1.1rem; }

      section[data-testid="stSidebar"] button {
        padding: 0.25rem 0.55rem !important;
        font-size: 0.85rem !important;
        line-height: 1.1rem !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

### Logging console
# Separate logs per tab, so one tab never triggers/affects the other tabs console
if "logs_single" not in st.session_state:
    st.session_state.logs_single = []
if "logs_batch" not in st.session_state:
    st.session_state.logs_batch = []
if "console_expanded_single" not in st.session_state:
    st.session_state.console_expanded_single = False
if "console_expanded_batch" not in st.session_state:
    st.session_state.console_expanded_batch = False
if "df_single" not in st.session_state:
    st.session_state.df_single = None
if "df_batch" not in st.session_state:
    st.session_state.df_batch = None   


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log_message(tab_key: str, msg: str, level: str = "info"):
    store = "logs_single" if tab_key == "single" else "logs_batch"
    st.session_state[store].append((_ts(), level, msg))


def clear_logs(tab_key: str):
    store = "logs_single" if tab_key == "single" else "logs_batch"
    st.session_state[store].clear()


def render_console(tab_key: str):
    store = "logs_single" if tab_key == "single" else "logs_batch"
    expanded_key = "console_expanded_single" if tab_key == "single" else "console_expanded_batch"
    logs = st.session_state[store][-500:]  # keep last 500 lines

    # Header row with title on the left and enlarge button on the right
    h1, h2 = st.columns([10, 1])
    with h1:
        st.markdown("### Console")
    with h2:
        if st.button("Expand" if not st.session_state[expanded_key] else "Collapse",
                     key=f"toggle_console_{tab_key}",
                     help="Expand / collapse console"):
            st.session_state[expanded_key] = not st.session_state[expanded_key]
            st.rerun()

    level_color = {
        "info": "#e5e7eb",
        "warning": "#fbbf24",
        "error": "#f87171",
    }

    lines = []
    for t, level, msg in logs:
        c = level_color.get(level, "#e5e7eb")
        safe = (
            msg.replace("&", "&amp;")
               .replace("<", "&lt;")
               .replace(">", "&gt;")
        )
        lines.append(f"<span style='color:{c}'>[{t}] {safe}</span>")

    height = 320 if st.session_state[expanded_key] else 80

    html = f"""
    <div style="
        background:#000000;
        color:#e5e7eb;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', 'Courier New', monospace;
        font-size: 12px;
        line-height: 1.45;
        padding: 8px 10px;
        border-radius: 10px;
        border: 1px solid #262626;
        height: {height}px;
        overflow-y: auto;
        white-space: pre-wrap;
    ">
    """ + ("<br/>".join(lines) if lines else "") + "</div>"

    st.markdown(html, unsafe_allow_html=True)


def compute_all_metrics(
    cand_img: np.ndarray,
    ref_img: np.ndarray,
    metrics: List[str],
    tab_key: str
) -> Dict[str, float]:
    out = {}
    for m in metrics:
        try:
            raw = compute_similarity(cand_img, ref_img, m)
            out[f"{m}"] = float(raw)
        except Exception as e:
            out[f"{m}"] = None
            log_message(tab_key, f"[ERROR] {m}: {e}", level="error")
    return out

### Sidebar metrics (checkbox column)
metrics_all = sorted(list_metrics())

if "metric_checks" not in st.session_state:
    st.session_state.metric_checks = {m: False for m in metrics_all}
else:
    # keep keys in sync if metrics list changes
    for m in metrics_all:
        st.session_state.metric_checks.setdefault(m, False)


def _select_all_metrics():
    for m in metrics_all:
        st.session_state.metric_checks[m] = True
        st.session_state[f"metric_{m}"] = True


def _deselect_all_metrics():
    for m in metrics_all:
        st.session_state.metric_checks[m] = False
        st.session_state[f"metric_{m}"] = False


with st.sidebar:
    st.markdown("### Select desired metrics:")

    # Select/Deselect controls
    b1, b2 = st.columns(2)
    with b1:
        st.button("Select all", key="select_all_metrics", on_click=_select_all_metrics, use_container_width=True)
    with b2:
        st.button("Deselect all", key="deselect_all_metrics", on_click=_deselect_all_metrics, use_container_width=True)

    # Checkboxes shown as a column
    for m in metrics_all:
        if f"metric_{m}" not in st.session_state:
            st.session_state[f"metric_{m}"] = st.session_state.metric_checks[m]
        st.session_state.metric_checks[m] = st.checkbox(m, key=f"metric_{m}")

    # Sidebar help for SimDetect
    st.markdown("---")
    with st.expander("ℹ️ Help for using SimDetect", expanded=False):
        st.markdown(
            """
### Single Comparison
- Select one or more metrics.
- Upload:
  - **input image**
  - **reference image**
- Click **Run single comparison**.

### Batch Comparison
- Click **Browse** and choose a folder.
- (Optional) enable recursive search.
- Set:
  - **Delimiter** (example: `_` or `-`)
  - **Ref ID** (example: `ref`)
- Click **Run batch comparison**.

### Supported formats
`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`

### Console
Use the **Console** at the bottom of each tab to see warnings/errors.

### Note
All images are resized to **400×400** before similarity calculations.
            """
        )

metric_filter = [m for m, v in st.session_state.metric_checks.items() if v]

### UI
st.markdown("<h1 style='font-size:2rem;'>SimDetect v1.0.0</h1>", unsafe_allow_html=True)
st.caption("Detect similarity between input image(s) and reference image(s) using available metrics from the scientific literature.")

# Keep the same tab labels
tab_single, tab_batch = st.tabs(["Single Comparisons", "Batch Comparisons"])

## Single Compare tab
with tab_single:
    st.subheader("Single Image Comparisons")
    cand_imgs = st.file_uploader("Upload input image(s)", type=[e.lstrip(".") for e in SUPPORTED_EXTS], accept_multiple_files=True, key="single_cand")
    ref_img = st.file_uploader("Upload a reference image", type=[e.lstrip(".") for e in SUPPORTED_EXTS], key="single_ref")

    run_single = st.button("Run single comparison", key="run_single")

    progress_bar = st.empty()
    progress_text = st.empty()

    if run_single:
        if not metric_filter:
            log_message("single", "No metrics selected. Please select at least one metric.", level="warning")
        elif not ref_img or not cand_imgs:
            log_message("single", "Please upload one reference image and one or more candidate images.", level="warning")
        else:
            try:
                ref = imread(ref_img)
                log_message("single", f"Loaded reference image: {ref_img.name}", level="info")

                rows = []
                total = len(cand_imgs)
                progress_bar.progress(0)
                progress_text.caption("Starting single analysis...")

                for i, cand_file in enumerate(cand_imgs, start=1):
                    cand = imread(cand_file)
                    log_message("single", f"Loaded candidate image: {cand_file.name}", level="info")

                    row = {"candidate": cand_file.name, "reference": ref_img.name}
                    row.update(compute_all_metrics(cand, ref, metric_filter, tab_key="single"))
                    rows.append(row)

                    percent = int((i / total) * 100) if total else 0
                    progress_bar.progress(percent)
                    progress_text.caption(f"Analysed {i} / {total} comparisons — last comparison: {cand_file.name}")

                st.session_state.df_single = make_results_df(rows)

                progress_bar.progress(100)
                progress_text.caption(f"Finished analysing {len(rows)} comparison row(s).")

                log_message(
                    "single",
                    f"Completed: {len(rows)} comparison row(s) using {len(metric_filter)} metric(s).",
                    level="info",
                )

            except Exception as e:
                st.session_state.df_single = None
                log_message("single", f"Failed to read or compare images: {e}", level="error")

    if st.session_state.df_single is not None:
        df_single_display = st.session_state.df_single.copy()
        df_single_display.index = range(1, len(df_single_display) + 1)
        st.dataframe(df_single_display, use_container_width=True)
        csv_bytes = st.session_state.df_single.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CSV",
            csv_bytes,
            file_name="metrics_single.csv",
            mime="text/csv",
            key="download_single_csv",
        )

    render_console("single")

## Batch Compare tab
def _browse_folder_dialog():
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)
        folder = filedialog.askdirectory()
        root.destroy()

        if folder:
            st.session_state["batch_path"] = folder
    except Exception as e:
        log_message("batch", f"Folder browse not available: {e}", level="error")


with tab_batch:
    st.subheader("Batch Image Comparisons")

    # Help shown only in Batch Comparison
    with st.expander("Help for Batch Comparisons", expanded=False):
        st.markdown(
            """
### Reference naming rule
The app detects the **reference image** using:
- **Delimiter** (for splitting filename)
- **Ref ID** (token that identifies the reference)

It checks the filename **without extension**.

### Example
If:
- **Delimiter** = `_`
- **Ref ID** = `ref`

Then:
- `case1_ref.png` is a reference
- `case1_01.png` is a candidate
- `case2_0X.png` is a candidate
- `barn_A_ref_03.png` is a reference (contains token `ref`)
- `case1-ref.png` is NOT a reference (unless delimiter is `-`)

### Recommended folder content
Each folder should contain:
- **At least 1 reference image**
- **1 or more candidate images**

If multiple references are found in a (sub)folder, the app uses all references in M refs × N candidates manner.
            """
        )

    # Top row: folder + browse + recursive checkbox only
    c1, c2, c3 = st.columns([8, 1.5, 3], vertical_alignment="bottom")
    with c1:
        if "batch_path" not in st.session_state:
            st.session_state["batch_path"] = str(Path.cwd())

        cand_dir_str = st.text_input(
            "Folder path:",
            key="batch_path",
            disabled=True
        )
    with c2:
        st.button("Browse", key="batch_browse_btn", on_click=_browse_folder_dialog, use_container_width=True)
    with c3:
        recursive = st.checkbox("Search all subfolders", value=True, key="batch_recursive")

    # Naming convention section
    st.markdown("#### Naming convention for batch analysis")
    nc1, nc2 = st.columns([1.2, 1.2], vertical_alignment="bottom")
    with nc1:
        name_delim = st.text_input("Delimiter", value="_", key="batch_delim")
    with nc2:
        ref_id = st.text_input("Ref ID", value="ref", key="batch_ref_id")

    # Naming examples (live)
    delim_preview = (st.session_state.get("batch_delim", "_") or "_").strip()
    ref_preview = (st.session_state.get("batch_ref_id", "ref") or "ref").strip()
    st.markdown(f"**Input images:** `*[{delim_preview}]**.ext`")
    st.markdown(f"**Reference image(s):** `***[{delim_preview}][{ref_preview}].ext`")

    run_batch = st.button("Run batch comparison", key="run_batch")

    progress_bar = st.empty()
    progress_text = st.empty()

    if run_batch:
        if not metric_filter:
            log_message("batch", "No metrics selected. Please select at least one metric.", level="warning")
        else:
            cand_dir = Path(st.session_state.get("batch_path", cand_dir_str))
            if not cand_dir.is_dir():
                log_message("batch", f"Not a valid folder: {cand_dir}", level="error")
            else:
                delim = (st.session_state.get("batch_delim", "_") or "_").strip()
                ref_identifier = (st.session_state.get("batch_ref_id", "ref") or "ref").strip().lower()

                def _update_progress(done: int, total: int, current_name: str) -> None:
                    percent = int((done / total) * 100) if total else 0
                    progress_bar.progress(percent)
                    progress_text.caption(f"Analysed {done} / {total} comparisons — last comparison: {current_name}")

                progress_bar.progress(0)
                progress_text.caption("Starting batch analysis...")

                df, messages = compare_batch(
                    cand_dir,
                    metric_filter,
                    recursive=recursive,
                    delimiter=delim,
                    ref_identifier=ref_identifier,
                    progress_callback=_update_progress,
                )

                for level, msg in messages:
                    log_message("batch", msg, level=level)

                if not df.empty:
                    st.session_state.df_batch = df
                    progress_bar.progress(100)
                    progress_text.caption(f"Finished analysing {len(df)} comparison rows.")
                    log_message(
                        "batch",
                        f"Completed: {len(df)} comparison row(s) using {len(metric_filter)} metric(s).",
                        level="info",
                    )
                else:
                    st.session_state.df_batch = None
                    progress_text.caption("No comparison rows could be produced.")
                    log_message(
                        "batch",
                        "Something went wrong and no comparisons could be produced!",
                        level="warning"
                    )

    if st.session_state.df_batch is not None:
        df_batch_display = st.session_state.df_batch.copy()
        df_batch_display.index = range(1, len(df_batch_display) + 1)
        st.dataframe(df_batch_display, use_container_width=True)
        csv_bytes = st.session_state.df_batch.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CSV",
            csv_bytes,
            file_name="metrics_batch.csv",
            mime="text/csv",
            key="download_batch_csv",
        )

    render_console("batch")