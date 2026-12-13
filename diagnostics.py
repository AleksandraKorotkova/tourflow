"""Диагностика выбранной модели. Не заменяет вневыборочную оценку качества."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

import forecasting as fc


def diagnose(frame, series, model, settings):
    """Остатки на log-шкале при обучении выбранной модели на всей истории.

    Для SARIMAX исключается начальный период дифференцирования/инициализации.
    Ljung–Box: model_df=1 для AR(1) SARIMAX; для остальных — описательный
    тест с model_df=0 (не строгая поправка на все оценённые параметры).
    """
    X = fc.build_exog(frame, series.index, series.index[-1], settings)
    log_y = np.log(series.to_numpy(dtype=float))
    burn, model_df = 0, 0
    converged = None
    if model == "SARIMAX":
        fitted, _ = fc.fit_sarimax(series, X, X.iloc[:1])
        predicted = np.asarray(fitted.fittedvalues, dtype=float)
        burn = max(fc.SEASON + 1, int(fitted.loglikelihood_burn))
        model_df = 1
        converged = bool(fitted.mle_retvals.get("converged", False))
    elif model == "Регрессия":
        design = fc._regression_design(series.index, 0, X)
        fitted = Ridge(alpha=1e-3).fit(design, log_y)
        predicted = fitted.predict(design)
    elif model == "Хольт — Винтерс":
        fitted = fc.fit_holt_winters(series)
        predicted = np.asarray(fitted.fittedvalues, dtype=float)
        burn = fc.SEASON
    elif model == fc.BASELINE:
        predicted = np.log(series.shift(fc.SEASON).to_numpy(dtype=float))
        burn = fc.SEASON
    else:
        raise ValueError(f"Неизвестная модель для диагностики: {model}")

    table = pd.DataFrame({"actual": series.to_numpy(),
                          "fitted": np.exp(predicted),
                          "residual_log": log_y - predicted}, index=series.index)
    table = table.iloc[burn:].replace([np.inf, -np.inf], np.nan).dropna()
    table["residual_people"] = table.actual - table.fitted
    residuals = table.residual_log
    max_lag = min(12, max(0, len(table) // 4))
    values = residuals.to_numpy()
    nonconstant = len(values) >= 8 and np.std(values) > 1e-12
    lag_list = sorted(set(k for k in (6, 12, max_lag) if model_df < k <= max_lag))
    lb = pd.DataFrame(columns=["lb_stat", "lb_pvalue"])
    acf_table = pd.DataFrame(columns=["lag", "acf"])
    if nonconstant and lag_list:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lb = acorr_ljungbox(values, lags=lag_list, model_df=model_df, return_df=True)
        acf_table = pd.DataFrame({"lag": range(max_lag + 1),
                                  "acf": acf(values, nlags=max_lag, fft=False)})
    last_p = float(lb.lb_pvalue.iloc[-1]) if not lb.empty else None
    report = {
        "model": model, "kind": "in_sample_residuals", "scale": "log",
        "n": len(table), "burn_in_excluded": burn,
        "mean_residual_log": float(residuals.mean()) if len(table) else None,
        "mean_residual_people": float(table.residual_people.mean()) if len(table) else None,
        "alpha": 0.05, "model_df": model_df, "test_lags": lag_list if nonconstant else [],
        "ljung_box_pvalue_last": last_p,
        "autocorrelation_detected": bool(last_p < 0.05) if last_p is not None else None,
        "converged": converged,
        "limitations": "Остатки обученной модели, не ошибки будущего прогноза. "
                        "Короткая история; отсутствие значимости не доказывает независимость. "
                        "Кроме SARIMAX тест описательный, без поправки на все параметры.",
    }
    return table, lb.rename_axis("lag"), acf_table, report


def save_diagnostics(out_dir, diagnostic):
    """Таблицы в diagnostics, PNG также в figures для существующего списка GUI."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir) / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    table, lb, acf_table, report = diagnostic
    table.rename_axis("period").to_csv(out / "residuals.csv", encoding="utf-8-sig")
    lb.to_csv(out / "ljung_box.csv", encoding="utf-8-sig")
    acf_table.to_csv(out / "acf.csv", index=False, encoding="utf-8-sig")
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False,
                                                 indent=2, allow_nan=False), encoding="utf-8")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    axes[0].plot(table.index.to_timestamp(), table.residual_log, color="#2a78d6")
    axes[0].axhline(0, color="gray", linewidth=1)
    axes[0].set_title(f"{report['model']}: остатки обученной модели (логарифмы)")
    axes[0].set_ylabel("Факт − расчёт, log")
    if not acf_table.empty:
        axes[1].stem(acf_table.lag, acf_table.acf)
        bound = 1.96 / np.sqrt(len(table))
        axes[1].axhline(bound, linestyle="--", color="gray")
        axes[1].axhline(-bound, linestyle="--", color="gray")
    else:
        axes[1].text(.5, .5, "Недостаточно данных или остатки постоянны", ha="center")
    axes[1].set_title("Автокорреляция; границы ориентировочные")
    axes[1].set_xlabel("Лаг, месяцев")
    fig.savefig(out / "residual_diagnostics.png", dpi=150)
    plt.close(fig)
    # GUI уже подхватывает все PNG из figures и подписывает неизвестные по имени.
    # Поэтому дополнительный график не требует замены локально настроенного gui.py.
    import shutil
    figures = Path(out_dir) / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    chart = figures / "Диагностика лучшей модели.png"
    shutil.copyfile(out / "residual_diagnostics.png", chart)
    return chart


def describe(report):
    prefix = (f"Диагностика модели «{report['model']}»: остатков {report['n']}, "
              f"начальных наблюдений исключено {report['burn_in_excluded']}. ")
    p = report["ljung_box_pvalue_last"]
    if p is None:
        text = "Для проверки автокорреляции недостаточно данных либо остатки постоянны."
    else:
        lag = report["test_lags"][-1]
        text = f"Тест Льюнга — Бокса до лага {lag}: p={p:.4f}. "
        text += ("Выявлена остаточная автокорреляция: модель не описала всю временную структуру."
                 if p < .05 else "На уровне 5 % остаточная автокорреляция не выявлена; это не доказывает её отсутствия.")
    if report["converged"] is False:
        text += " Оптимизатор SARIMAX не подтвердил сходимость; результат требует осторожной интерпретации."
    return prefix + text + " Диагностика обученной модели не заменяет историческую проверку прогноза."
