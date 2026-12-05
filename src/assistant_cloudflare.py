"""Cloudflare Workers AI assistant bridge for VNI_Risk.

Python owns retrieval, calculations and evidence selection. The Cloudflare
Worker only forwards this bounded context to Workers AI for explanation, as in
the GitHub Pages AI Beta architecture of vnindex-main.
"""
from __future__ import annotations

import json
import ssl
import urllib.error
import urllib.request
from typing import Any, Optional

import certifi
import pandas as pd

from config import CLOUDFLARE_WORKER_TOKEN, CLOUDFLARE_WORKER_URL
from src import assistant_tools as tools
from src.assistant import (
    _detect_model,
    _extract_capital,
    _extract_confidence,
    _phrase_in_text,
    normalize_text,
    retrieve_knowledge,
)


class CloudflareAssistantError(RuntimeError):
    """Raised when the Cloudflare Worker cannot complete a request."""


MODEL_ORDER = [
    "GRU-FIAPARCH", "GRU-APARCH", "GRU-GARCH",
    "FIAPARCH", "APARCH", "GARCH", "LSTM", "GRU",
]


def _records(frame: Optional[pd.DataFrame], limit: int = 30) -> list[dict[str, Any]]:
    """Convert a DataFrame to JSON-safe records; NaN/NaT become null."""
    if frame is None or frame.empty:
        return []
    return json.loads(frame.head(limit).to_json(orient="records", date_format="iso"))


def _add_source(sources: list[str], source: str) -> None:
    if source and source not in sources:
        sources.append(source)


def _has(q: str, phrases: tuple[str, ...] | list[str]) -> bool:
    return any(_phrase_in_text(q, phrase) for phrase in phrases)


def _mentioned_models(q: str) -> list[str]:
    """Find every explicitly named model, matching specific hybrids first."""
    found: list[str] = []
    for model in MODEL_ORDER:
        aliases = tools.MODEL_ALIASES.get(model, [model])
        if any(_phrase_in_text(q, alias) for alias in aliases):
            found.append(model)
    # Keep model names in canonical order; do not collapse multiple models.
    return found


def _filter_models(frame: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    if not models or "Model" not in frame.columns:
        return frame
    wanted = {name.casefold() for name in models}
    return frame[frame["Model"].astype(str).str.casefold().isin(wanted)].copy()




def _is_composite_evaluation(q: str) -> bool:
    """Detect questions asking jointly about forecast accuracy and risk protection.

    This deliberately accepts natural Vietnamese wording, not only metric names.
    """
    asks_forecast_quality = _has(q, [
        "du bao tot nhat", "ket qua du bao", "du bao chinh xac",
        "hieu qua du bao", "forecast accuracy", "forecast performance",
        "sai so du bao", "du bao volatility",
    ]) or _has(q, ["mse", "mae"])
    asks_risk_quality = _has(q, [
        "phong ngua rui ro", "quan tri rui ro", "bao ve von",
        "kiem soat rui ro", "phong ve rui ro", "risk management",
        "risk protection", "var tot nhat", "backtest var",
        "kha nang bao phu rui ro",
    ])
    # Also catch the common compound form even if the first phrase is vague.
    broad_best_question = _has(q, [
        "mo hinh nao tot nhat", "mo hinh tot nhat",
        "tot nhat ve du bao", "tot nhat ve rui ro",
    ])
    return (asks_forecast_quality and asks_risk_quality) or (
        broad_best_question and asks_risk_quality
    )


def _risk_candidate_summary(frame: pd.DataFrame, alpha: float) -> dict[str, Any]:
    """Summarize VaR backtests using explicit 5% p-value and nominal-hit criteria."""
    if frame is None or frame.empty:
        return {"alpha": alpha, "confidence": round((1.0 - alpha) * 100), "eligible_models": [], "closest_eligible_model": None}

    p_columns = [
        col for col in ("Binomial_p", "Kupiec_p", "Independence_p", "Conditional_Coverage_p")
        if col in frame.columns
    ]
    numeric = frame.copy()
    for col in p_columns + ["Hit_Rate"]:
        if col in numeric.columns:
            numeric[col] = pd.to_numeric(numeric[col], errors="coerce")
    eligible = numeric
    if p_columns:
        eligible = eligible[eligible[p_columns].ge(0.05).all(axis=1)]
    if "Hit_Rate" in eligible.columns:
        eligible = eligible.assign(_distance=(eligible["Hit_Rate"] - alpha).abs())
        eligible = eligible.sort_values(["_distance", "Model"], ascending=[True, True])
    candidate = None if eligible.empty else str(eligible.iloc[0]["Model"])
    return {
        "alpha": float(alpha),
        "confidence": int(round((1.0 - alpha) * 100)),
        "eligible_models": eligible["Model"].astype(str).tolist() if "Model" in eligible else [],
        "closest_eligible_model": candidate,
        "selection_rule": (
            "Eligible means all available Binomial, Kupiec, Independence and Conditional Coverage p-values are >= 0.05; "
            "among eligible models, choose the violation rate closest to nominal alpha. This is a descriptive rule, not a guarantee."
        ),
    }


def _composite_findings(scores: pd.DataFrame, backtests: pd.DataFrame, dm: pd.DataFrame) -> dict[str, Any]:
    """Compute deterministic leaders so the LLM explains evidence rather than ranking by guess."""
    score_test = scores[scores["Set"].astype(str).str.casefold() == "test"].copy()
    for col in ("MSE", "MAE"):
        score_test[col] = pd.to_numeric(score_test[col], errors="coerce")
    best_mse = score_test.sort_values("MSE").iloc[0] if not score_test.empty else None
    best_mae = score_test.sort_values("MAE").iloc[0] if not score_test.empty else None

    backtest_summaries = {}
    for alpha in (0.05, 0.01):
        level = backtests[pd.to_numeric(backtests["alpha"], errors="coerce").sub(alpha).abs() < 1e-9].copy()
        backtest_summaries[str(int(round((1.0-alpha)*100)))] = _risk_candidate_summary(level, alpha)

    dm_rows = []
    if dm is not None and not dm.empty:
        for _, row in dm.iterrows():
            p_holm = pd.to_numeric(pd.Series([row.get("P_Holm")]), errors="coerce").iloc[0]
            dm_rows.append({
                "group": str(row.get("Group", "")),
                "reference": str(row.get("Reference", "")),
                "better_model": str(row.get("Better_Model", "")),
                "dm_statistic": None if pd.isna(row.get("DM")) else float(row.get("DM")),
                "p_value": None if pd.isna(row.get("P_Value")) else float(row.get("P_Value")),
                "p_holm": None if pd.isna(p_holm) else float(p_holm),
                "significant_after_holm_5pct": bool(row.get("Significant", False)),
            })

    return {
        "forecast_accuracy_test": {
            "best_mse_model": None if best_mse is None else str(best_mse["Model"]),
            "best_mse": None if best_mse is None else float(best_mse["MSE"]),
            "best_mae_model": None if best_mae is None else str(best_mae["Model"]),
            "best_mae": None if best_mae is None else float(best_mae["MAE"]),
            "n_test": None if best_mse is None else int(best_mse["N"]),
            "rule": "Lower Test MSE/MAE is better for point forecast loss; this alone does not establish statistical superiority or VaR adequacy.",
        },
        "risk_coverage_by_confidence": backtest_summaries,
        "dm_interpretation": {
            "rule": "Use the Better_Model and Reference columns exactly as stored. P_Holm < 0.05 is significant in the prespecified direction; otherwise do not claim statistical superiority.",
            "rows": dm_rows,
        },
        "overall_conclusion_guardrail": (
            "Do not declare one universal best model. Report forecast leader separately from VaR coverage leader at each confidence level. "
            "For this research, 95% and 99% VaR may identify different preferred models. Do not combine them into a single score unless a weighting rule is explicitly supplied."
        ),
    }


def build_research_context(
    question: str,
    defaults: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, Any], list[str]]:
    """Select local evidence for the question and return structured context.

    Multi-model questions retain all named models. Knowledge retrieval uses
    whole-token/specificity scoring, so APARCH cannot steal a FIAPARCH query.
    """
    defaults = defaults or {}
    raw_question = (question or "").strip()
    q = normalize_text(raw_question)
    if not q:
        raise ValueError("Câu hỏi đang trống.")

    mentioned_models = _mentioned_models(q)
    detected_model = _detect_model(q)
    default_model = str(defaults.get("model", "ALL")).strip().upper()
    selected_models = mentioned_models or ([] if default_model == "ALL" else [default_model])
    selected_model = selected_models[0] if len(selected_models) == 1 else None

    confidence = _extract_confidence(q, default=float(defaults.get("confidence", 0.99)))
    if confidence not in (0.95, 0.99):
        confidence = 0.99
    capital = _extract_capital(raw_question)
    if capital is None:
        raw_capital = defaults.get("capital")
        capital = float(raw_capital) if raw_capital not in (None, "") else None

    split = "Validation" if _has(q, ["validation", "tap validation"]) else "Test"
    metric = "MAE" if _has(q, ["mae"]) and not _has(q, ["mse"]) else "MSE"

    context: dict[str, Any] = {
        "project": "VNI_Risk",
        "assistant_design": "Python retrieves/calculates evidence locally; Cloudflare Workers AI explains supplied evidence.",
        "question": raw_question,
        "selected_settings": {
            "models": selected_models or ["ALL"],
            "var_confidence": confidence,
            "portfolio_value_vnd": capital,
            "evaluation_split": split,
            "forecast_metric": metric,
        },
        "data_policy": (
            "Only use supplied VNI_Risk artifacts for project-specific numbers. "
            "The latest saved market session is not realtime. Forecast T+1 means the session after the data cutoff."
        ),
    }
    sources: list[str] = []
    evidence: list[str] = []

    # Intent detection. Composite questions deliberately retrieve all evaluation
    # evidence (Test scores, VaR 95/99 backtests and DM/Holm), like vnindex-main.
    asks_composite = _is_composite_evaluation(q)
    asks_comparison = _has(q, ["so sanh", "khac nhau", "compare", "doi chieu", "tot hon"])
    asks_scores = asks_composite or _has(q, [
        "mse", "mae", "model score", "sai so du bao", "xep hang mo hinh",
        "mo hinh nao tot", "mo hinh nao co ket qua du bao", "diem so", "forecast loss",
        "du bao tot nhat", "ket qua du bao tot nhat", "du bao chinh xac nhat",
    ]) or (asks_comparison and len(mentioned_models) >= 2)
    asks_dm = asks_composite or _has(q, [
        "diebold", "mariano", "dm test", "holm", "p value", "y nghia thong ke",
        "kiem dinh thong ke",
    ])
    asks_backtest = asks_composite or _has(q, [
        "backtest", "kupiec", "christoffersen", "vi pham var", "ty le vi pham",
        "conditional coverage", "independence test", "kiem dinh var", "coverage var",
        "phong ngua rui ro", "quan tri rui ro", "bao ve von", "phong ve rui ro",
        "kiem soat rui ro", "phong ngua",
    ]) or (
        _has(q, ["var"]) and _has(q, ["95", "99", "tail risk", "risk coverage", "bao phu rui ro"])
        and asks_comparison
    )
    asks_market = _has(q, [
        "vn index", "vnindex", "gia moi nhat", "phien moi nhat", "thi truong hien tai",
        "market summary", "dong cua thi truong",
    ])
    asks_forecast = _has(q, [
        "du bao t 1", "sigma t 1", "sigma du bao", "forecast t 1",
        "du bao phien ke tiep", "du bao moi nhat", "volatility du bao",
    ])
    asks_parameters = _has(q, [
        "tham so", "cac tham so", "parameter", "parameters", "he so uoc luong",
        "omega", "beta", "phi", "gamma", "delta",
    ])
    asks_current_var = (
        _has(q, ["tinh var", "var t 1", "var cho danh muc", "var voi von", "tinh toan var", "portfolio var"])
        or ("var" in q.split() and capital is not None and not asks_backtest)
    )

    if asks_market:
        market = tools.market_summary()
        context["market_summary"] = market
        evidence.append("market_summary")
        _add_source(sources, "data/market_data.csv + data/updates/vnindex_updates.csv")
        _add_source(sources, "src/prediction.py: make_features()")

    if asks_parameters:
        parameter_models = [m for m in selected_models if m in {"GARCH", "APARCH", "FIAPARCH"}]
        if not parameter_models and detected_model in {"GARCH", "APARCH", "FIAPARCH"}:
            parameter_models = [detected_model]
        if parameter_models:
            parameter_context = {}
            for model_name in parameter_models:
                frame = tools.model_parameters(model_name)
                parameter_context[model_name] = _records(frame, limit=20)
            context["econometric_model_parameters"] = {
                "values": parameter_context,
                "interpretation": (
                    "Values are loaded from models/econometric_params.csv; they are saved artifacts, not newly estimated values. "
                    "For FIAPARCH, mu is the mean-equation parameter; omega, beta, phi, d, gamma and delta form the saved FIAPARCH parameterization."
                ),
            }
            evidence.append("econometric_model_parameters")
            _add_source(sources, "models/econometric_params.csv")
            _add_source(sources, "src/prediction.py: econometric_paths()")

    if asks_scores:
        if asks_composite:
            # Keep the full Test leaderboard and both loss measures. Validation is
            # included for context, but Test determines the reported out-of-sample leader.
            score_all = tools.read_model_scores().copy()
            score_all = score_all[score_all["Set"].astype(str).str.casefold().isin(["test", "validation"])].copy()
            score_all["MSE"] = pd.to_numeric(score_all["MSE"], errors="coerce")
            score_all["MAE"] = pd.to_numeric(score_all["MAE"], errors="coerce")
            context["model_scores"] = {
                "primary_split": "Test",
                "rows_by_split": {
                    name: _records(group.sort_values("MSE"), limit=20)
                    for name, group in score_all.groupby("Set", sort=False)
                },
                "interpretation_note": (
                    "Use Test as the primary out-of-sample comparison. Show both MSE and MAE. "
                    "Validation is supporting model-selection information, not a replacement for Test. "
                    "Lower errors do not alone prove statistical superiority or VaR adequacy."
                ),
            }
            evidence.append("model_scores_test_validation")
        else:
            score_frame = tools.model_scores(set_name=split, metric=metric)
            score_frame = _filter_models(score_frame, mentioned_models)
            context["model_scores"] = {
                "split": split,
                "sorted_by": metric,
                "rows": _records(score_frame, limit=20),
                "interpretation_note": (
                    "Lower MSE/MAE means lower point-forecast loss. It does not alone prove statistical superiority or VaR adequacy."
                ),
            }
            evidence.append("model_scores")
        _add_source(sources, "results/model_scores.csv")

    dm_frame = pd.DataFrame()
    if asks_dm:
        dm_frame = tools.dm_results()
        # Composite decisions need the complete comparison family; do not filter
        # away GRU-vs-hybrid or hybrid-vs-baseline rows.
        if mentioned_models and not asks_composite and {"Reference", "Better_Model"}.issubset(dm_frame.columns):
            dm_frame = dm_frame[
                dm_frame["Reference"].astype(str).isin(mentioned_models)
                | dm_frame["Better_Model"].astype(str).isin(mentioned_models)
            ].copy()
        context["dm_results"] = {"rows": _records(dm_frame, limit=40)}
        evidence.append("dm_results")
        _add_source(sources, "results/dm_results.csv")

    backtest_frame = pd.DataFrame()
    if asks_backtest:
        if asks_composite:
            # An unspecified risk confidence must not silently default to 99%.
            # Supply both 95% and 99% so the LLM can explain the tail-risk trade-off.
            backtest_frame = tools.var_backtest(alpha=None)
            context["var_backtest_by_confidence"] = {
                "95": _records(backtest_frame[pd.to_numeric(backtest_frame["alpha"], errors="coerce").sub(0.05).abs() < 1e-9], limit=40),
                "99": _records(backtest_frame[pd.to_numeric(backtest_frame["alpha"], errors="coerce").sub(0.01).abs() < 1e-9], limit=40),
            }
            evidence.append("var_backtest_95_and_99")
        else:
            alpha = 1.0 - confidence
            backtest_frame = tools.var_backtest(alpha=alpha)
            backtest_frame = _filter_models(backtest_frame, mentioned_models)
            context["var_backtest"] = {
                "confidence": confidence,
                "alpha": alpha,
                "rows": _records(backtest_frame, limit=40),
                "interpretation_note": (
                    "Kupiec tests unconditional coverage; Independence tests serial independence of violations; "
                    "Conditional Coverage combines both. Interpret p-values using the stated 5% significance level."
                ),
            }
            evidence.append("var_backtest")
        _add_source(sources, "results/var_backtest.csv")

    if asks_composite:
        score_for_findings = tools.read_model_scores()
        full_backtests = backtest_frame if not backtest_frame.empty else tools.var_backtest(alpha=None)
        full_dm = dm_frame if not dm_frame.empty else tools.dm_results()
        context["composite_evaluation"] = _composite_findings(
            score_for_findings, full_backtests, full_dm
        )
        context["composite_evaluation"]["decision_note"] = (
            "Forecast accuracy and risk coverage are different objectives. Report leaders separately. "
            "For VaR, show both 95% and 99% when the question does not specify a confidence level. "
            "A p-value >= 0.05 means fail to reject H0, not proof that the model is correct."
        )
        evidence.append("deterministic_composite_findings")

    if asks_forecast or asks_current_var:
        forecast = tools.current_forecast()
        forecast_frame = _filter_models(forecast["table"], mentioned_models)
        context["current_forecast"] = {
            "cutoff": forecast["cutoff"],
            "sessions": int(forecast["sessions"]),
            "rolling_mean_60": float(forecast["rolling_mean"]),
            "rows": _records(forecast_frame, limit=20),
            "note": "Inference with saved artifacts; no model retraining occurs for this request.",
        }
        evidence.append("current_forecast")
        _add_source(sources, "models/ + src/prediction.py: PredictionEngine.forecast()")

    if asks_current_var:
        # current_var accepts one model or all; for multi-model questions calculate all, then filter.
        var_model = selected_model if len(selected_models) == 1 else None
        var_result = tools.current_var(capital=capital, confidence=confidence, model=var_model)
        var_frame = var_result["table"]
        var_frame = _filter_models(var_frame, mentioned_models)
        context["current_var"] = {
            "cutoff": var_result["cutoff"],
            "capital_vnd": capital,
            "confidence": confidence,
            "rows": _records(var_frame, limit=20),
            "assumption": "One-session VaR under the project's normal-return assumption; this is not a maximum-loss guarantee.",
        }
        evidence.append("current_var")
        _add_source(sources, "src/risk.py: forecast_var_table()")

    # This follows vnindex-main: retrieve relevant method notes and make them
    # explicit context, but unlike a broad static prompt it uses question-aware ranking.
    notes = retrieve_knowledge(raw_question, limit=3)
    if notes:
        context["thesis_knowledge"] = [
            {"id": item.get("id"), "title": item.get("title"), "answer": item.get("answer"), "sources": item.get("sources", [])}
            for item in notes
        ]
        evidence.append("thesis_knowledge")
        for item in notes:
            for source in item.get("sources", []):
                _add_source(sources, str(source))

    context["evidence_included"] = evidence
    context["source_labels"] = sources
    if not evidence:
        context["notice"] = (
            "No matching local research artifact or thesis note was selected. "
            "Do not invent project-specific facts; explain the limitation."
        )
    return context, sources


def ask_cloudflare(
    question: str,
    history: Optional[list[dict[str, str]]] = None,
    defaults: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build local evidence and ask the configured Cloudflare Worker to explain it."""
    if not CLOUDFLARE_WORKER_URL:
        raise CloudflareAssistantError("Chưa cấu hình CLOUDFLARE_WORKER_URL trong .env.")
    if not CLOUDFLARE_WORKER_TOKEN:
        raise CloudflareAssistantError("Chưa cấu hình CLOUDFLARE_WORKER_TOKEN trong .env.")

    context, sources = build_research_context(question, defaults)
    safe_history: list[dict[str, str]] = []
    for item in (history or [])[-6:]:
        role, content = item.get("role"), item.get("content")
        if role in {"user", "assistant"} and isinstance(content, str):
            safe_history.append({"role": role, "content": content[:2500]})

    payload = {
        "question": question.strip(),
        "history": safe_history,
        "context": context,
        "sources": sources,
    }
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > 24_000:
        raise CloudflareAssistantError(
            "Ngữ cảnh nghiên cứu vượt giới hạn 24 KB. Hãy thu hẹp câu hỏi hoặc chọn ít mô hình hơn."
        )

    request = urllib.request.Request(
        CLOUDFLARE_WORKER_URL.rstrip("/") + "/assistant",
        data=encoded,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "VNI-Risk-AI/1.1",
            "Authorization": f"Bearer {CLOUDFLARE_WORKER_TOKEN}",
        },
        method="POST",
    )
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    try:
        with urllib.request.urlopen(request, timeout=90, context=ssl_context) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1200]
        raise CloudflareAssistantError(f"Cloudflare Worker trả HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise CloudflareAssistantError(f"Không kết nối được Cloudflare Worker: {exc.reason}") from exc
    except TimeoutError as exc:
        raise CloudflareAssistantError("Cloudflare Worker phản hồi quá thời gian 90 giây.") from exc
    except json.JSONDecodeError as exc:
        raise CloudflareAssistantError("Worker không trả về JSON hợp lệ.") from exc

    answer = result.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise CloudflareAssistantError(f"Worker không trả về nội dung answer hợp lệ: {str(result)[:600]}")

    return {
        "answer": answer,
        "model": result.get("model", "Unknown"),
        "provider": result.get("source", "Cloudflare Workers AI"),
        "sources": result.get("sources") or sources,
        "context": context,
        "evidence_included": context.get("evidence_included", []),
    }
