

import io
import os
import sys
import zipfile
from datetime import datetime
from html import escape

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from sklearn import datasets
from sklearn.inspection import permutation_importance
from sklearn.metrics import auc, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for folder in ("01_data_quality", "02_preparation", "03_models", "04_evaluation"):
    path = os.path.join(ROOT, folder)
    if path not in sys.path:
        sys.path.append(path)

st.set_page_config(page_title="BLACK BOX", layout="wide", initial_sidebar_state="expanded")

from data_loader import load_csv
from data_inspection import inspect_data
from data_quality_report import format_quality_report, generate_quality_report
from preprocessing import basic_cleaning
from data_analysis import eda_summary
from data_splitting import detect_problem_type, prepare_dataset
from model_training import get_models, train_model
from model_comparison import compare_from_prepared
import model_evaluation as ev

try:
    import shap
    from model_explainability import explain_model
except ImportError:
    shap = explain_model = None

S = st.session_state
S.setdefault("page", "Welcome")
S.setdefault("theme", "dark")
S.setdefault("menu", True)
S.setdefault("history", [])

PAGES = [
    "Welcome", "Upload Data", "Dashboard", "Data Analysis", "Preprocessing",
    "Train & Compare", "Explain AI", "Predict", "Error Analysis", "Reports",
]
PURPLE, LILAC, MAX_MB = "#6D28D9", "#A78BFA", 50

THEMES = {
    "dark": {
        "bg": "#191624", "surface": "rgba(33,29,45,.94)", "card-solid": "#232030",
        "elevated": "#2C283B", "border": "rgba(196,181,253,.22)", "text": "#F6F5FA",
        "text-muted": "#B4AFC6", "input-bg": "#262235", "stripe": "rgba(196,181,253,.05)",
        "tile-soft": "rgba(167,139,250,.18)", "shadow": "0 1px 2px rgba(0,0,0,.45)",
    },
    "light": {
        "bg": "#FBFBFD", "surface": "rgba(255,255,255,.92)", "card-solid": "#FFFFFF",
        "elevated": "#F5F4F9", "border": "#E7E7EC", "text": "#1D1D1F",
        "text-muted": "#6E6E73", "input-bg": "#FFFFFF", "stripe": "rgba(109,40,217,.035)",
        "tile-soft": "rgba(109,40,217,.08)", "shadow": "0 1px 2px rgba(20,15,45,.08)",
    },
}


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def friendly_dtype(dt):
    s = str(dt).lower()
    if "int" in s:
        return "Numerical (Integer)"
    if "float" in s:
        return "Numerical (Decimal)"
    if "datetime" in s:
        return "DateTime"
    if "bool" in s:
        return "Boolean"
    return "Categorical (Text)"


def get_demo(name):
    rng = np.random.default_rng(42)

    if name == "Iris":
        df = datasets.load_iris(as_frame=True).frame
        df["target"] = df["target"].astype(str)
        return df

    if name == "Titanic":
        n = 300
        cls = rng.choice(["1st", "2nd", "3rd"], n, p=[0.25, 0.25, 0.5])
        sex = rng.choice(["male", "female"], n, p=[0.6, 0.4])
        age = rng.integers(1, 75, n).astype(float)
        age[rng.random(n) < 0.1] = np.nan
        fare = (rng.gamma(2.0, 12, n) * np.select([cls == "1st", cls == "2nd"], [3, 2], 1)).round(2)
        chance = 0.15 + 0.5 * (sex == "female") + 0.15 * (cls == "1st")
        survived = np.where(rng.random(n) < chance, "Yes", "No")
        return pd.DataFrame({"Class": cls, "Sex": sex, "Age": age, "Fare": fare, "Survived": survived})

    n = 153
    temp = rng.normal(77, 9, n).round(1)
    wind = rng.normal(9.9, 3.5, n).round(1)
    solar = rng.uniform(7, 334, n).round(0)
    solar[rng.random(n) < 0.05] = np.nan
    ozone = (0.8 * temp - 0.5 * wind + rng.normal(0, 10, n)).clip(1, 168).round(0)
    return pd.DataFrame({"Solar_R": solar, "Wind": wind, "Temp": temp, "Ozone": ozone})


def set_data(df, name):
    for key in ("prepared", "training", "result", "target", "xai_show_global", "xai_show_local", "xai_local_raw"):
        S.pop(key, None)
    S.df, S.name = df, name


def load_demo(name):
    S.pop("err", None)
    set_data(get_demo(name), f"{name}_Demo.csv")


def read_upload():
    file = S.get("upload")
    S.pop("err", None)
    if file is None:
        return
    try:
        if file.size > MAX_MB * 1024 ** 2:
            raise ValueError(f"File is larger than {MAX_MB} MB.")
        raw = file.getvalue()
        if file.name.lower().endswith("xlsx"):
            text = pd.read_excel(io.BytesIO(raw)).to_csv(index=False)
        else:
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("latin-1")
        df = load_csv(io.StringIO(text))
        if df.empty or df.shape[1] < 2:
            raise ValueError("Dataset must contain at least 2 columns and 1 row.")
        set_data(df, file.name)
    except Exception as exc:
        S.err = str(exc)


def go(page):
    S.page = page


def toggle_theme():
    S.theme = "light" if S.theme == "dark" else "dark"


def toggle_menu():
    S.menu = not S.menu


def apply_styles():
    colors = "".join(f"--bb-{k}:{v};" for k, v in THEMES[S.theme].items())
    variables = f":root,.stApp{{--bb-primary:{PURPLE};--bb-accent:{LILAC};{colors}}}"
    hidden = "section[data-testid='stSidebar']{display:none !important}" if S.page == "Welcome" or not S.menu else ""
    st.markdown(f"<style>{read('style.css')}\n{variables}\n{hidden}</style>", unsafe_allow_html=True)


def card(key, title=None, brief=None):
    box = st.container(border=True, key=f"card_{key}")
    if title:
        sub = f'<div class="bb-card-brief">{brief}</div>' if brief else ""
        box.markdown(f'<div class="bb-card-head"><h4 class="bb-card-title">{title}</h4>{sub}</div>', unsafe_allow_html=True)
    return box


def kpis(items):
    html = "".join(
        f'<div class="bb-kpi-card"><div class="bb-kpi-label">{label}</div><div class="bb-kpi-value">{value}</div></div>'
        for label, value in items
    )
    st.markdown(f'<div class="bb-kpi-grid">{html}</div>', unsafe_allow_html=True)


def insight(text, level=""):
    st.markdown(f'<div class="bb-insight-box {level}">{text}</div>', unsafe_allow_html=True)


def fmt(value):
    if pd.isna(value):
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return escape(str(value)).replace("$", "&#36;").replace("\n", " ")


def html_table(df, max_rows=50, index=False):
    if df is None or len(df) == 0:
        return '<p class="bb-empty">No data available.</p>'
    if index:
        df = df.reset_index().rename(columns={"index": "Row"})
    head = "".join(f"<th>{escape(str(c))}</th>" for c in df.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in row) + "</tr>"
        for row in df.head(max_rows).itertuples(index=False)
    )
    return f'<div class="bb-dt-scroll"><table class="dataTable"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def table(df, **kwargs):
    st.markdown(html_table(df, **kwargs), unsafe_allow_html=True)


def chart(fig, height=330):
    dark = S.theme == "dark"
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", size=12, color="#F6F5FA" if dark else "#1D1D1F"),
        margin=dict(l=10, r=10, t=20, b=10),
        height=height,
        legend_title_text="",
    )
    st.plotly_chart(fig, use_container_width=True, theme=None)


def bar(df, **kwargs):
    chart(px.bar(df, color_discrete_sequence=[PURPLE, LILAC], **kwargs))


def capture(fn, *args, **kwargs):
    original = plt.show

    def show(*_, **__):
        dark = S.theme == "dark"
        fg = "#F6F5FA" if dark else "#1D1D1F"
        bg = "#232030" if dark else "#FFFFFF"

        for number in plt.get_fignums():
            fig = plt.figure(number)
            fig.patch.set_facecolor(bg)
            for ax in fig.axes:
                ax.set_facecolor(bg)
                ax.title.set_color(fg)
                ax.xaxis.label.set_color(fg)
                ax.yaxis.label.set_color(fg)
                ax.tick_params(colors=fg, which="both")
                for spine in ax.spines.values():
                    spine.set_color((0.77, 0.71, 0.99, 0.3) if dark else "#D1D5DB")
            for txt in fig.findobj(plt.matplotlib.text.Text):
                txt.set_color(fg)
            st.pyplot(fig, facecolor=bg)
        plt.close("all")

    style = ["dark_background", {"figure.facecolor": "#232030", "axes.facecolor": "#232030"}] if S.theme == "dark" else ["default"]
    plt.show = show
    try:
        with plt.style.context(style):
            return fn(*args, **kwargs)
    finally:
        plt.show = original


def dense(x):
    return x.toarray() if hasattr(x, "toarray") else x


def health(info):
    penalty = (
        100 * info["missing_total"] / max(S.df.size, 1)
        + 100 * info["duplicate_rows"] / max(len(S.df), 1)
        + 5 * len(info["constant_columns"] + info["all_missing_columns"])
    )
    return max(0, round(100 - penalty))


def need(key, message="Upload a dataset first."):
    if key in S:
        return True
    with card("guard"):
        st.write(message)
    return False


def pick_model(key):
    names = list(S.training["models"])
    best = S.result.get("best_model_name")
    with card(key, "Choose Trained Model"):
        name = st.radio("Model", names, horizontal=True, index=names.index(best) if best in names else 0,
                        label_visibility="collapsed", key=f"{key}_model")
    return name, S.training["models"][name]


def input_row(p, key):
    X, values, cols = p["X_train"], {}, st.columns(3)
    for i, col in enumerate(X.columns):
        with cols[i % 3]:
            if pd.api.types.is_numeric_dtype(X[col]):
                median = X[col].median()
                val = 0.0 if pd.isna(median) else float(median)
                values[col] = st.number_input(col, value=val, key=f"{key}_{col}")
            else:
                opts = sorted(X[col].dropna().astype(str).unique())
                opts = opts if opts else ["Unknown"]
                values[col] = st.selectbox(col, opts, key=f"{key}_{col}")
    return pd.DataFrame([values])


def feature_effects(model, p, row, answer):
    names = [n.split("__", 1)[-1] for n in p["feature_names"]]
    if shap:
        try:
            if p["task"] == "classification" and hasattr(model, "predict_proba"):
                index = list(model.classes_).index(answer)
                predict = lambda a: model.predict_proba(a)[:, index]
            else:
                predict = model.predict
            background = shap.sample(dense(p["X_train_processed"]), min(25, p["X_train_processed"].shape[0]))
            values = shap.KernelExplainer(predict, background).shap_values(row, nsamples=40)[0]
            return pd.DataFrame({"Feature": names, "Effect": values}).sort_values("Effect", key=abs).tail(10)
        except Exception:
            pass

    X_train_d = dense(p["X_train_processed"])
    baseline = np.median(X_train_d, axis=0)
    row_d = dense(row).flatten()
    diff = row_d - baseline

    if hasattr(model, "feature_importances_"):
        weights = model.feature_importances_
    elif hasattr(model, "coef_"):
        weights = np.mean(np.abs(model.coef_), axis=0) if model.coef_.ndim > 1 else np.abs(model.coef_)
    else:
        perm = permutation_importance(model, dense(p["X_test_processed"]), p["y_test"], n_repeats=3, random_state=42)
        weights = np.maximum(0, perm.importances_mean)

    effects = diff * weights
    return pd.DataFrame({"Feature": names, "Effect": effects}).sort_values("Effect", key=abs).tail(10)


def show_prediction(name, model, p, raw, explain=True):
    row = dense(p["preprocessor"].transform(raw))
    answer = model.predict(row)[0]
    insight(f"Model: <b>{name}</b> | Prediction: <b>{fmt(answer)}</b>")

    if p["task"] == "classification" and hasattr(model, "predict_proba"):
        probs = pd.DataFrame({"Class": [str(c) for c in model.classes_], "Probability": model.predict_proba(row)[0]})
        bar(probs, x="Probability", y="Class", orientation="h", text_auto=".2f")

    if explain:
        try:
            with st.spinner("Computing explanation..."):
                effects = feature_effects(model, p, row, answer)
            st.caption("Positive effect pushes prediction up, negative pushes down.")
            bar(effects, x="Effect", y="Feature", orientation="h")
        except Exception as exc:
            st.caption(f"Explanation unavailable: {exc}")


def welcome():
    _, theme = st.columns([6, 1])
    theme_button(theme)
    left, right = st.columns([1.35, 1], gap="large", vertical_alignment="center")

    with left:
        st.markdown(
            '<div class="bb-landing-wrap">'
            '<div class="bb-landing-copy">'
            '<h1 class="bb-hero-display">Clean it, train it, explain it<span class="bb-hl-shine">Understand your model</span></h1>'
            '<p class="bb-landing-about">Upload a dataset, compare machine learning models, and see why each prediction was made.</p>'
            '<ol class="bb-flow"><li>Upload</li><li>Analyze</li><li>Train</li><li>Explain</li></ol>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.button("Get Started", on_click=go, args=("Upload Data",), key="start")

    with right:
        html = read("robot.html")
        if S.theme == "dark":
            html = html.replace("<html>", '<html data-theme="dark">')
        components.html(html, height=430)


def upload():
    st.markdown(f'<p class="bb-stage-desc">Upload a CSV/Excel file (up to {MAX_MB} MB) or load a demo dataset.</p>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.4], gap="medium")

    with left, card("up", "Upload Dataset", "Choose a file or try a quick demo."):
        st.file_uploader("Choose CSV or Excel", type=["csv", "xlsx"], key="upload", on_change=read_upload)
        if S.get("err"):
            st.error(S.err)
        for col, demo in zip(st.columns(3), ("Titanic", "Iris", "Airquality")):
            col.button(demo, key=f"demo_{demo}", on_click=load_demo, args=(demo,), use_container_width=True)

    with right, card("sum", "Dataset Summary", "Rows, columns, missing cells and duplicates."):
        if "df" in S:
            info = inspect_data(S.df)
            kpis([("ROWS", f"{len(S.df):,}"), ("COLUMNS", S.df.shape[1]),
                  ("MISSING", info["missing_total"]), ("DUPLICATES", info["duplicate_rows"])])
        else:
            st.write("Upload a file or start with a demo dataset.")

    if "df" not in S:
        return

    left, right = st.columns([1, 2], gap="medium")

    with left, card("dt", "Column Types", "Detected data type of each column."):
        types = [friendly_dtype(t) for t in S.df.dtypes]
        table(pd.DataFrame({"Column": S.df.columns, "Type": types}))

    with right, card("pv", "Data Preview", "First 50 rows."):
        table(S.df)


def dashboard():
    st.markdown('<p class="bb-stage-desc">Live summary of your dataset health and model performance.</p>', unsafe_allow_html=True)
    info = inspect_data(S.df) if "df" in S else None
    result = S.get("result")
    score = f"{result['comparison_table'].iloc[0][result['sort_by']]:.3f}" if result else "-"

    kpis([("ROWS", f"{len(S.df):,}" if info else 0), ("COLUMNS", S.df.shape[1] if info else 0),
          ("HEALTH SCORE", f"{health(info) if info else 0}/100"), ("BEST MODEL SCORE", score)])

    left, right = st.columns(2, gap="medium")

    with left, card("snap", "Model Snapshot", "Test score of every trained model."):
        if result:
            bar(result["comparison_table"], x="Algorithm", y=result["sort_by"], text_auto=".3f")
        else:
            st.caption("Prepare data and train 2+ models to see the ranking.")

    with right, card("hlth", "Data Health & Advice", "Problems found in the uploaded dataset."):
        if info:
            report = generate_quality_report(S.df, info)
            st.write(f"**{report['status']}** - {report['summary']}")
            for issue in report["issues"]:
                insight(issue, "warning")
        else:
            st.caption("No dataset loaded yet.")


def analysis():
    st.markdown('<p class="bb-stage-desc">Distributions, correlations, quality checks and statistics.</p>', unsafe_allow_html=True)
    if not need("df"):
        return

    left, right = st.columns(2, gap="medium")

    with left, card("dist", "Feature Explorer", "Histogram, boxplot or bar chart of one column."):
        col = st.selectbox("Feature", S.df.columns)
        kind = st.radio("Chart", ["Histogram", "Boxplot", "Bar"], horizontal=True)
        if kind == "Histogram":
            chart(px.histogram(S.df, x=col, nbins=st.slider("Bins", 5, 50, 25), color_discrete_sequence=[PURPLE]))
        elif kind == "Boxplot":
            if pd.api.types.is_numeric_dtype(S.df[col]):
                chart(px.box(S.df, y=col, color_discrete_sequence=[PURPLE]))
            else:
                st.caption("Boxplot needs a numeric column.")
        else:
            counts = S.df[col].astype(str).value_counts().head(20).reset_index()
            counts.columns = ["Value", "Count"]
            bar(counts, x="Value", y="Count")

    with right, card("corr", "Correlation Heatmap", "Relationships between numeric features (-1 to +1)."):
        numeric = S.df.select_dtypes("number")
        if numeric.shape[1] < 2:
            st.caption("At least two numeric columns are needed.")
        else:
            chart(px.imshow(numeric.corr(), zmin=-1, zmax=1, text_auto=".2f" if numeric.shape[1] <= 8 else False,
                            color_continuous_scale=["#F43F5E", "#F5F3FF", PURPLE]), height=380)

    left, right = st.columns(2, gap="medium")

    with left, card("mis", "Missing Values, Outliers & Duplicates", "Per-column quality check."):
        info = inspect_data(S.df)
        insight(f"Total missing: {info['missing_total']} | Duplicate rows: {info['duplicate_rows']}",
                "warning" if info["missing_total"] or info["duplicate_rows"] else "")
        table(pd.DataFrame({
            "Column": S.df.columns,
            "Missing": S.df.isna().sum().values,
            "Outliers": [info["outliers"].get(c, {}).get("count", 0) for c in S.df.columns],
            "Unique": [info["unique_values"][c] for c in S.df.columns],
        }))

    with right, card("sta", "Statistical Summary", "Mean, std, min, quartiles and max."):
        summary = eda_summary(S.df)
        table(summary["numerical_summary"].T.reset_index().rename(columns={"index": "Feature"}))
        if len(summary["categorical_summary"]):
            table(summary["categorical_summary"].T.reset_index().rename(columns={"index": "Feature"}))

    with card("qr", "Data Quality Audit & Health Report", "Detailed structural assessment of the uploaded dataset."):
        report = generate_quality_report(S.df, info)
        status_map = {
            "Good": ("#10B981", "rgba(16, 185, 129, .12)", "#10B981"),
            "Needs attention": ("#EF4444", "rgba(239, 68, 68, .12)", "#EF4444"),
            "Review recommended": ("#F59E0B", "rgba(245, 158, 11, .12)", "#F59E0B"),
        }
        color, bg, border = status_map.get(report["status"], ("#8B5CF6", "rgba(139, 92, 246, .12)", "#8B5CF6"))

        st.markdown(
            f'<div class="bb-report-header" style="border: 1px solid {border}; background: {bg};">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">'
            f'<span style="font-size:16px; font-weight:700; color:{color};">● {escape(report["status"])}</span>'
            f'<span class="bb-badge-pill" style="border-color:{border};">Score: {health(info)}/100</span>'
            f'</div>'
            f'<div style="font-size:14px; font-weight:500; color:var(--bb-text);">{escape(report["summary"])}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        kpis([
            ("DATASET SHAPE", f"{report['rows']:,} × {report['columns']}"),
            ("MISSING CELLS", f"{report['missing_total']:,}"),
            ("DUPLICATE ROWS", f"{report['duplicate_rows']:,}"),
            ("POTENTIAL OUTLIERS", f"{report['outlier_total']:,}"),
        ])

        if report["issues"]:
            tags = "".join(f'<span class="bb-issue-tag">⚠ {escape(i)}</span>' for i in report["issues"])
            st.markdown(f'<div style="margin-bottom:16px;"><div style="font-size:13px; font-weight:600; color:var(--bb-text); margin-bottom:6px;">Detected Issues:</div><div style="display:flex; flex-wrap:wrap; gap:8px;">{tags}</div></div>', unsafe_allow_html=True)

        c_mis, c_out = st.columns(2, gap="medium")
        with c_mis:
            st.markdown("<b>Missing Values by Column</b>", unsafe_allow_html=True)
            if report["missing_values_by_column"]:
                mis_data = pd.DataFrame([
                    {"Column": k, "Missing": v, "Percent": f"{(v / max(1, report['rows']) * 100):.1f}%"}
                    for k, v in report["missing_values_by_column"].items()
                ])
                table(mis_data)
            else:
                st.markdown('<p class="bb-empty">No missing values detected.</p>', unsafe_allow_html=True)

        with c_out:
            st.markdown("<b>Potential Outliers (IQR Method)</b>", unsafe_allow_html=True)
            out_items = [(k, v["count"]) for k, v in report["outliers_by_column"].items() if v.get("count", 0) > 0]
            if out_items:
                out_data = pd.DataFrame([
                    {"Column": k, "Outliers": count, "Percent": f"{(count / max(1, report['rows']) * 100):.1f}%"}
                    for k, count in out_items
                ])
                table(out_data)
            else:
                st.markdown('<p class="bb-empty">No outliers detected.</p>', unsafe_allow_html=True)

        with st.expander("View Formatted Text Report"):
            raw_text = format_quality_report(report)
            st.markdown(f'<pre class="bb-pre">{escape(raw_text)}</pre>', unsafe_allow_html=True)
            st.download_button("Download Report (TXT)", raw_text, "data_quality_report.txt", "text/plain", key="dl_txt_qr")


def preprocessing():
    st.markdown('<p class="bb-stage-desc">Choose target column, then clean and split safely.</p>', unsafe_allow_html=True)
    if not need("df"):
        return

    left, right = st.columns([1, 1.8], gap="medium")

    with left, card("prep", "Prepare Data", "Select target and clean automatically."):
        cols = list(S.df.columns)
        target = st.selectbox("1. Target Column", cols, index=len(cols) - 1)
        target_clean = S.df[target].dropna()
        is_num = pd.api.types.is_numeric_dtype(target_clean)
        n_uniq = target_clean.nunique()

        if not is_num:
            detected_task = "classification"
            available_tasks = ["classification"]
            task_desc = "Text categories (Classification locked)."
        elif n_uniq <= 10:
            detected_task = "classification"
            available_tasks = ["classification", "regression"]
            task_desc = "Discrete numbers (Classification recommended)."
        else:
            detected_task = "regression"
            available_tasks = ["regression", "classification"]
            task_desc = "Continuous numbers (Regression recommended)."

        if is_num and (target_clean.astype(float) % 1 != 0).any():
            detected_task, available_tasks = "regression", ["regression"]
            task_desc = "Decimal numbers (Regression only)."

        insight(f"Recommended: <b>{detected_task.upper()}</b> — {task_desc}")
        task = st.selectbox("Task Type", available_tasks)
        ignored = st.multiselect("2. Ignore Columns", [c for c in cols if c != target])
        scaling = st.selectbox("3. Scaling", ["standard", "none"])
        ratio = st.slider("Test Ratio", 0.1, 0.4, 0.2, 0.05)

        if st.button("Prepare Data", type="primary", use_container_width=True):
            if n_uniq < 2:
                st.error("The selected target has fewer than 2 distinct values.")
            elif len(ignored) >= len(cols) - 1:
                st.error("You cannot ignore all feature columns.")
            else:
                effective_task = detected_task if task == "auto" else task
                if not is_num:
                    effective_task = "classification"
                try:
                    prepared = prepare_dataset(S.df.drop(columns=ignored), target, effective_task, ratio, scale_numeric=scaling == "standard")
                except Exception as exc:
                    st.error(f"Could not prepare data: {exc}")
                else:
                    for key in ("training", "result", "xai_show_global", "xai_show_local", "xai_local_raw"):
                        S.pop(key, None)
                    S.prepared, S.target = prepared, target
                    st.rerun()

    with right:
        if "prepared" not in S:
            with card("empty"):
                st.caption("Click 'Prepare Data' to clean and split.")
            return

        p = S.prepared
        processed = pd.DataFrame(dense(p["X_train_processed"]), columns=p["feature_names"])
        kpis([("TRAIN", len(p["y_train"])), ("TEST", len(p["y_test"])),
              ("FEATURES", processed.shape[1]), ("MISSING LEFT", int(processed.isna().sum().sum()))])

        with card("log", "What Happened?", "Every cleaning step applied to the data."):
            steps = [(k.replace("_", " ").capitalize(), ", ".join(map(str, v)) or "None" if isinstance(v, list) else v)
                     for k, v in p["cleaning_log"].items()]
            table(pd.DataFrame(steps, columns=["Step", "Result"]))

        with card("pv2", "Processed Data Preview", "Imputed, encoded and scaled training rows."):
            table(processed, max_rows=30)


def train(p, chosen):
    candidates = get_models(p["task"], n_train=p["X_train_processed"].shape[0])
    models = {}
    for n in chosen:
        try:
            m, _ = train_model(candidates[n], p["X_train_processed"], p["y_train"])
            models[n] = m
        except Exception:
            continue

    if not models:
        raise ValueError("Selected models could not be trained.")

    result = compare_from_prepared(models, p)
    best = result["comparison_table"].iloc[0]
    S.training, S.result = {"models": models}, result
    S.history.append({
        "Run": len(S.history) + 1, "Dataset": S.name, "Target": S.target, "Task": p["task"],
        "Best Model": result["best_model_name"], "Score": round(best[result["sort_by"]], 3),
        "Time": datetime.now().strftime("%H:%M:%S"),
    })


def training():
    st.markdown('<p class="bb-stage-desc">Pick at least 2 algorithms, train them on the same split and compare.</p>', unsafe_allow_html=True)
    if not need("prepared", "Complete Preprocessing first."):
        return

    p = S.prepared
    names = list(get_models(p["task"]))
    left, right = st.columns([1, 2.2], gap="medium")

    with left, card("lab", "Model Lab", f"Task: {p['task'].upper()}"):
        chosen = [n for n in names if st.checkbox(n, value=True, key=f"use_{n}")]
        if st.button("Train & Compare", disabled=len(chosen) < 2, type="primary", use_container_width=True):
            try:
                with st.spinner("Training models..."):
                    train(p, chosen)
            except Exception as exc:
                st.error(f"Training failed: {exc}")
            else:
                st.rerun()

    if "result" not in S:
        return

    result, models = S.result, S.training["models"]
    scores = pd.DataFrame([
        {"Algorithm": n, "Train": round(m.score(p["X_train_processed"], p["y_train"]), 3),
         "Test": round(m.score(p["X_test_processed"], p["y_test"]), 3)}
        for n, m in models.items()
    ])

    with right:
        insight(f"Best model: <b>{result['best_model_name']}</b> | Trained: {len(models)} | Ranked by {result['sort_by']}")
        a, b = st.columns(2, gap="medium")
        with a, card("rnk", "Test Ranking", "Main test metric per algorithm."):
            bar(result["comparison_table"], x=result["sort_by"], y="Algorithm", orientation="h", text_auto=".3f", height=300)
        with b, card("tvt", "Train vs Test", "Accuracy (classification) or R2 (regression)."):
            chart(px.bar(scores, y="Algorithm", x=["Train", "Test"], barmode="group", orientation="h",
                         color_discrete_sequence=[PURPLE, LILAC]), height=300)

    a, b = st.columns([1, 1.4], gap="medium")

    with a, card("ovf", "Overfitting Check", "A train-test gap above 0.1 is flagged."):
        gap = scores["Train"] - scores["Test"]
        table(scores.assign(Gap=gap.round(3), Status=["Possible overfitting" if g > 0.1 else "OK" for g in gap]))

    with b, card("ful", "Full Metrics Table", "All metrics on the same test data."):
        table(result["comparison_table"])


def explain():
    st.markdown('<p class="bb-stage-desc">Pick a trained model to see its top features and explain single predictions.</p>', unsafe_allow_html=True)
    if not need("result", "Train models first."):
        return

    name, model = pick_model("xai")
    p = S.prepared

    if S.get("xai_active_model") != name:
        S.xai_active_model = name
        S.xai_show_global = False
        S.xai_show_local = False
        S.xai_local_raw = None

    left, right = st.columns(2, gap="medium")

    with left, card("glob", "Global Feature Importance", "Summary of the most influential features."):
        c1, c2 = st.columns([1, 1])
        if c1.button("Show Important Features", type="primary", use_container_width=True):
            S.xai_show_global = True
        if S.get("xai_show_global") and c2.button("Hide Features", use_container_width=True):
            S.xai_show_global = False
            st.rerun()

        if S.get("xai_show_global"):
            shown_global = False
            if explain_model is not None:
                try:
                    with st.spinner("Computing SHAP..."):
                        out = capture(explain_model, model, p["X_train_processed"], p["X_test_processed"],
                                      p["feature_names"], name, p["task"], max_samples=30)
                    if out is not None:
                        shown_global = True
                except Exception:
                    shown_global = False

            if not shown_global:
                with st.spinner("Computing Feature Importance..."):
                    names = [n.split("__", 1)[-1] for n in p["feature_names"]]
                    perm = permutation_importance(model, dense(p["X_test_processed"]), p["y_test"], n_repeats=5, random_state=42)
                    imp_df = pd.DataFrame({"Feature": names, "Importance": perm.importances_mean})
                    imp_df = imp_df.sort_values("Importance", ascending=True).tail(12)
                    bar(imp_df, x="Importance", y="Feature", orientation="h", text_auto=".3f")
                    st.caption("Feature importance calculated via model permutation.")

    with right, card("why", "Why This Prediction?", "Explain one test row or your own input."):
        mode = st.radio("Mode", ["Pick Row", "Custom Input"], horizontal=True, label_visibility="collapsed")
        if mode == "Pick Row":
            number = st.number_input("Test row #", 1, len(p["y_test"]), 1)
            raw = p["X_test"].iloc[[number - 1]]
            st.caption(f"Actual value: {fmt(p['y_test'].iloc[number - 1])}")
        else:
            raw = input_row(p, "xai_in")

        if st.button("Explain", type="primary", use_container_width=True):
            S.xai_show_local = True
            S.xai_local_raw = raw

        if S.get("xai_show_local") and S.get("xai_local_raw") is not None:
            show_prediction(name, model, p, S.xai_local_raw)


def predict():
    st.markdown('<p class="bb-stage-desc">Enter new data and get a prediction with the factors behind it.</p>', unsafe_allow_html=True)
    if not need("result", "Train models first."):
        return

    name, model = pick_model("prd")
    p = S.prepared

    with card("inp", "New Data", "Fill the same features used for training."):
        raw = input_row(p, "prd_in")
        run = st.button("Predict", type="primary")

    if run:
        with card("out", "Prediction"):
            show_prediction(name, model, p, raw)


def errors():
    st.markdown('<p class="bb-stage-desc">Evaluate any trained model and inspect its mistakes.</p>', unsafe_allow_html=True)
    if not need("result", "Train models first."):
        return

    name, model = pick_model("err")
    p = S.prepared
    X, y = p["X_test_processed"], p["y_test"]

    if p["task"] == "regression":
        out = ev.evaluate_regression(model, X, y, name)
        kpis([("MAE", f"{out.get('MAE', 0.0):.3f}"), ("MSE", f"{out.get('MSE', 0.0):.3f}"),
              ("RMSE", f"{out.get('RMSE', 0.0):.3f}"), ("R2", f"{out.get('R2', 0.0):.3f}")])
        with card("res", "Residuals", "Errors should scatter around zero."):
            found = capture(ev.analyze_regression_errors, model, X, y, name)
            table(found["worst_predictions"], index=True)
        return

    out = ev.evaluate_classification(model, X, y, name, show=False)
    report, classes = out["report"], [str(c) for c in model.classes_]
    weighted = report.get("weighted avg", {})
    acc = report.get("accuracy", 0.0)
    prec = weighted.get("precision", 0.0)
    rec = weighted.get("recall", 0.0)
    f1 = weighted.get("f1-score", 0.0)
    kpis([("ACCURACY", f"{acc:.3f}"), ("PRECISION", f"{prec:.3f}"),
          ("RECALL", f"{rec:.3f}"), ("F1-SCORE", f"{f1:.3f}")])

    left, right = st.columns(2, gap="medium")

    with left, card("cm", "Confusion Matrix", "Actual against predicted."):
        chart(px.imshow(out["confusion_matrix"], x=classes, y=classes, text_auto=True,
                        labels=dict(x="Predicted", y="Actual"), color_continuous_scale=["#EDE9FE", PURPLE]))

    with right, card("roc", "ROC Curve", "Separation quality per class."):
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)
            shown = range(1, 2) if len(classes) == 2 else range(len(classes))
            curves = []
            for i in shown:
                try:
                    bin_y = np.asarray(y) == model.classes_[i]
                    if bin_y.sum() > 0 and (~bin_y).sum() > 0:
                        fpr, tpr, _ = roc_curve(bin_y, probs[:, i])
                        curves.append(pd.DataFrame({"FPR": fpr, "TPR": tpr, "Class": f"{classes[i]} (AUC={auc(fpr, tpr):.3f})"}))
                except Exception:
                    pass
            if curves:
                chart(px.line(pd.concat(curves), x="FPR", y="TPR", color="Class", color_discrete_sequence=[PURPLE, LILAC, "#F43F5E", "#10B981"]))
            else:
                st.caption("ROC curve requires both positive and negative samples.")
        else:
            st.caption("This model does not provide probabilities.")

    left, right = st.columns(2, gap="medium")

    with left, card("rep", "Per-Class Metrics", "Precision, recall and F1 for every class."):
        table(pd.DataFrame(report).T.reset_index().rename(columns={"index": "Class"}))

    with right, card("bad", "Misclassified Cases", "Test rows the model predicted wrongly."):
        wrong = ev.analyze_classification_errors(model, X, y, name)
        if wrong["error_count"]:
            table(wrong["errors"], index=True)
        else:
            insight("No errors on the test set.")


def reports():
    st.markdown('<p class="bb-stage-desc">Download report, cleaned data and trained models.</p>', unsafe_allow_html=True)
    if not need("df"):
        return

    text = format_quality_report(generate_quality_report(S.df, inspect_data(S.df)))
    html = f"<meta charset='utf-8'><h1>BLACK BOX Report</h1><pre>{escape(text)}</pre>"
    if "result" in S:
        html += f"<h2>Model Comparison</h2><p>Best model: {escape(S.result['best_model_name'])}</p>"
        html += S.result["comparison_table"].to_html(index=False)
    clean = basic_cleaning(S.df)[0]

    left, right = st.columns(2, gap="medium")

    with left, card("rp", "Project Report", "HTML report with quality summary and model comparison."):
        st.download_button("Download Report (HTML)", html, "blackbox_report.html", "text/html", use_container_width=True)
        st.download_button("Cleaned Data (CSV)", clean.to_csv(index=False), "cleaned_data.csv", "text/csv", use_container_width=True)

    with right, card("kt", "Export Kit", "Raw data, cleaned data, report and models in one ZIP."):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr("data/raw_data.csv", S.df.to_csv(index=False))
            zf.writestr("data/clean_data.csv", clean.to_csv(index=False))
            zf.writestr("report.html", html)
            if "training" in S:
                for key, item in {**S.training["models"], "preprocessor": S.prepared["preprocessor"]}.items():
                    part = io.BytesIO()
                    joblib.dump(item, part)
                    zf.writestr(f"models/{key}.joblib", part.getvalue())
        st.download_button("Download Export Kit (ZIP)", buffer.getvalue(), "blackbox_bundle.zip", use_container_width=True)

    with card("hi", "Experiment History", "All training runs in this session."):
        table(pd.DataFrame(S.history))


def theme_button(container):
    container.button("Light Mode" if S.theme == "dark" else "Dark Mode", key="theme_toggle",
                     on_click=toggle_theme, use_container_width=True)


def header():
    i = PAGES.index(S.page)
    menu, title, badge, theme, back, forward = st.columns([0.5, 3.4, 2.8, 1.3, 0.5, 0.5], vertical_alignment="center")
    menu.button("☰", key="menu_btn", on_click=toggle_menu, use_container_width=True)
    title.markdown(f'<div class="bb-topbar-title">{S.page}</div>', unsafe_allow_html=True)
    label = f"{S.name} ({len(S.df):,} x {S.df.shape[1]})" if "df" in S else "No dataset"
    badge.markdown(f'<span class="bb-badge-pill">{escape(label)}</span>', unsafe_allow_html=True)
    theme_button(theme)
    back.button("←", key="prev", on_click=go, args=(PAGES[i - 1],), disabled=i <= 1, use_container_width=True)
    forward.button("→", key="next", on_click=go, args=(PAGES[min(i + 1, len(PAGES) - 1)],), disabled=i >= len(PAGES) - 1, use_container_width=True)


def sidebar():
    with st.sidebar:
        st.markdown('<div class="bb-brand"><div class="bb-brand-title">BLACK BOX</div><div class="bb-brand-sub">Smart ML Studio</div></div>', unsafe_allow_html=True)
        for page in PAGES:
            st.button(page, key=f"nav_{page}", on_click=go, args=(page,),
                      type="primary" if page == S.page else "secondary", use_container_width=True)
        dots = "".join(
            f'<div class="bb-status-row"><span class="bb-status-dot{" ready" if key in S else ""}"></span>{label}</div>'
            for label, key in [("Data Loaded", "df"), ("Preprocessed", "prepared"), ("Models Trained", "result")]
        )
        st.markdown(f'<div class="bb-pipeline-status">{dots}</div>', unsafe_allow_html=True)


VIEWS = {
    "Welcome": welcome, "Upload Data": upload, "Dashboard": dashboard, "Data Analysis": analysis,
    "Preprocessing": preprocessing, "Train & Compare": training, "Explain AI": explain,
    "Predict": predict, "Error Analysis": errors, "Reports": reports,
}

apply_styles()

if S.page != "Welcome":
    sidebar()
    header()

VIEWS[S.page]()

footer = "bb-foot bb-foot-full" if S.page == "Welcome" or not S.menu else "bb-foot"
st.markdown(f'<div class="{footer}">Copyright © 2026 <b>BLACK BOX</b>. All rights reserved.</div>', unsafe_allow_html=True)