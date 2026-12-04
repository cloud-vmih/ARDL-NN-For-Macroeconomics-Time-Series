"""CPI benchmark: ARDL-screened FFNN, VAR-NN, LSTM and last observation."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from .models.sarimax import SARIMAXConfig, fit_predict_sarimax
from statsmodels.tsa.api import VAR

from .config import ARDLSelectionConfig, TensorFlowRuntimeConfig
from .features import build_lagged_design
from .lag_selection import ARDLOrderSelector
from .metrics import evaluate_forecast
from .models.tensorflow_runtime import bootstrap_tensorflow
from .stationarity import apply_stationarity_transform
from .config import StationarityConfig

TARGET = "cpi_mom_inflation"
FEATURES = ("broad_money", "wti", "policy_rate", "USDVND")
METRICS = ("MSE", "RMSE", "MAE", "MAPE", "R2", "Directional_Accuracy")


def load_panel(path):
    raw = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    expected = pd.date_range("1995-01-01", "2024-12-01", freq="MS")
    if not raw.index.equals(expected):
        raise ValueError("Expected complete chronological CPI monthly panel, 1995--2024")
    frame = raw[[TARGET, *FEATURES]].astype(float).copy()
    for name in ("broad_money", "wti", "USDVND"):
        frame[name] = frame[name].diff()
    frame = frame.iloc[1:]
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("CPI panel contains nonfinite values")
    return frame


def select_var_order(train):
    """Use statsmodels' common-sample order selection on training data only.

    A zero-order winner is raised to one because the neural input needs history.
    Selection failures are propagated rather than silently changing algorithms.
    """
    result = VAR(train).select_order(maxlags=6, trend="c")
    selected = int(result.selected_orders["aic"])
    lag = max(1, selected)
    table = pd.DataFrame(result.ics)
    table.insert(0, "lag", range(len(table)))
    table["selected_by_aic"] = table["lag"].eq(selected)
    table["selected_lag_used"] = lag
    table["selection_method"] = "statsmodels_VAR_select_order"
    return lag, table


def windows(scaled, lag, recurrent=False):
    values = scaled.to_numpy(np.float32)
    # Common holdback six for every candidate, including lower VAR orders.
    # Prefix padding only aligns arrays to the shared date index. Padded rows
    # are excluded from recurrent training/refitting via fit_start below.
    padded = np.pad(values, ((max(0, lag - 6), 0), (0, 0)))
    offset = max(0, lag - 6)
    x = np.stack([padded[i+offset-lag:i+offset] for i in range(6, len(values))])
    return (x if recurrent else x.reshape(len(x), -1)), values[6:]


def run_cpi_benchmark(args):
    profile = getattr(args, 'dataset_profile', 'cpi-forecast')
    TARGET = 'unemployment_rate' if profile == 'us-unemployment' else 'cpi_mom_inflation'
    FEATURES = ('manufacturing_hours', 'nonfarm_payrolls', 'cpi_all_items', 'industrial_prod') if profile == 'us-unemployment' else ('broad_money', 'wti', 'policy_rate', 'USDVND')
    if profile == 'indpro-growth':
        TARGET = 'INDPRO_growth_mom_pct'
        FEATURES = ('DPCERA3M086SBEA', 'RETAILx', 'HOUST', 'FEDFUNDS')
    if profile == 'pcepi-inflation':
        TARGET = 'PCEPI_inflation_mom_pct'
        FEATURES = ('OILPRICEx', 'FEDFUNDS', 'INDPRO', 'TWEXAFEGSMTHx')
    if profile == 'retail-growth':
        TARGET = 'RETAILx_growth_mom_pct'
        FEATURES = ('RPI_growth_mom_pct', 'PAYEMS_growth_mom_pct', 'UMCSENTx_diff1', 'CPIAUCSL_growth_mom_pct')
        retail_dates = pd.read_csv(args.data, usecols=['date'], parse_dates=['date'])['date']
        if not pd.DatetimeIndex(retail_dates).equals(pd.date_range('1995-01-01', '2024-12-01', freq='MS')):
            raise ValueError('retail-growth requires the 360-month 1995--2024 panel')
    if profile == 'housing-growth':
        TARGET = 'HOUST_growth_mom_pct'
        FEATURES = ('PERMIT_growth_mom_pct', 'GS10', 'RPI_growth_mom_pct', 'UNRATE')
    if profile == 'sp500-return':
        TARGET = 'SP500_return_mom_pct'
        FEATURES = ('T10YFFM', 'BAAFFM', 'INDPRO_growth_mom_pct', 'CPIAUCSL_growth_mom_pct')
    prepared_profile = profile in {'retail-growth', 'housing-growth', 'sp500-return'}
    if profile in {'us-unemployment', 'indpro-growth', 'pcepi-inflation', 'retail-growth', 'housing-growth', 'sp500-return'}:
        raw = pd.read_csv(args.data, parse_dates=['date']).set_index('date')
        if not raw.index.equals(pd.date_range(raw.index.min(), raw.index.max(), freq='MS')):
            raise ValueError('Expected unique, complete chronological monthly observations')
        frame = raw[[TARGET, *FEATURES]].astype(float).copy()
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError('Unemployment input contains nonfinite values')
        raw_train_end = int(len(raw) * .70)
        raw_val_end = int(len(raw) * .85)
        screened = apply_stationarity_transform(frame[list(FEATURES)], frame[list(FEATURES)].iloc[:raw_train_end], StationarityConfig(enabled=not prepared_profile))
        transforms = {TARGET: 'level', **screened.transforms}
        # Keep the forecast target in original units; screen only exogenous inputs.
        for name in FEATURES:
            if transforms[name] == 'diff1':
                frame[name] = frame[name].diff()
        dropped_prefix = 0 if prepared_profile else 1
        frame = frame.iloc[dropped_prefix:].copy()
        train_end, val_end = raw_train_end - dropped_prefix, raw_val_end - dropped_prefix
    else:
        frame = load_panel(args.data)
        raw_train_end, raw_val_end = 251, 306
        train_end, val_end = 250, 305
        transforms = {TARGET: 'level', 'policy_rate': 'level', **{k: 'diff1' for k in ('broad_money', 'wti', 'USDVND')}}
    widths = tuple(dict.fromkeys(args.benchmark_hidden_units))
    seeds = tuple(dict.fromkeys(args.paper_seeds))
    lr = args.benchmark_learning_rate
    legacy_recurrent = getattr(args, 'recurrent_preset', 'sigmoid-sgd-window10') == 'tanh-128x2-window24'
    recurrent_lookback = 24 if legacy_recurrent else 10
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if Path(run_id).name != run_id:
        raise ValueError("run-id must be a single directory name")
    root = Path(args.output_root) / "benchmark" / run_id
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {root}")
    manifest = {
        "status": "running", "models": list(args.benchmark_models),
        "hidden_units": widths, "learning_rate": lr, "seeds": seeds,
        "dataset_profile": profile,
        "target": TARGET, "features": FEATURES, "raw_split": [raw_train_end, raw_val_end-raw_train_end, len(frame)+(0 if prepared_profile else 1)-raw_val_end],
        "transforms": transforms,
        "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "epochs": 100, "batch_size": 32, "patience": 12, "min_delta": 1e-5,
        "scaler": "train-only frozen MinMax [-1,1]", "shuffle": True,
        "forecast_protocol": "rolling_one_step_observed_history",
        "varnn_output_dimension": 1,
        "varnn_loss_scope": "scaled_target_only",
        "recurrent_config": {"lstm_units": [8, 21], "gru_units": [10, 75],
            "lstm_dropout": [0.2, 0.4], "gru_dropout": [0.4, 0.4],
            "activation": "sigmoid", "optimizer": "SGD", "learning_rate": 0.1,
            "lookback": 10, "epochs": 100, "batch_size": 32,
            "early_stopping": False, "parameter_source": "user_supplied_fixed_configuration"},
    }
    def save_manifest():
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest['recurrent_preset'] = getattr(args, 'recurrent_preset', 'sigmoid-sgd-window10')
    if legacy_recurrent:
        manifest['recurrent_config'].update(lstm_units=[128,128], gru_units=[128,128],
            lstm_dropout=[0.2,0.2], gru_dropout=[0.2,0.2], activation='tanh',
            optimizer='Adam', learning_rate=lr, lookback=24)
    save_manifest()
    try:
        if profile in {'us-unemployment', 'indpro-growth', 'pcepi-inflation', 'retail-growth', 'housing-growth', 'sp500-return'}:
            screened.screen.to_csv(root / 'stationarity_screen_train_only.csv', index=False)
        scalers = {c: MinMaxScaler((-1, 1)).fit(frame.iloc[:train_end][[c]]) for c in frame}
        scaled = frame.copy()
        for c in frame:
            scaled[c] = scalers[c].transform(frame[[c]]).ravel()
        selector = ARDLOrderSelector(ARDLSelectionConfig(
            max_target_lag=6, max_exog_lag=6, top_n=3, ic="aic",
            target_lag_strategy="ardl_select_order", lag_spec_strategy="staged", max_lag_specs=16,
        ))
        specs = []
        if {"ardl_ffnn_no_vmd", "ardl_rank1_ffnn", "ardlnn_nodes_from_lags", "ardlnn_wrapper_nodes_from_lags"}.intersection(args.benchmark_models):
            orders, specs = selector.select(frame.iloc[:train_end], TARGET, list(FEATURES))
            orders.to_csv(root / "ardl_orders_train_only.csv", index=False)
        var_order, var_table = select_var_order(frame.iloc[:train_end])
        var_table.to_csv(root / "var_order_search.csv", index=False)
        tf, device, runtime = bootstrap_tensorflow(TensorFlowRuntimeConfig(
            device=args.tensorflow_device, gpu_index=args.gpu_index,
        ))
        manifest.update(runtime=runtime, var_order=var_order, lag_spec_count=len(specs),
                        var_lag_selection_method="statsmodels_VAR_select_order",
                        var_lag_criterion="aic", var_maxlags=6, var_min_lag_used=1)
        manifest.update(varnn_nodes_from_input=args.varnn_nodes_from_input,
                        varnn_effective_hidden_units=[len(frame.columns) * var_order] if args.varnn_nodes_from_input else list(widths))
        if "ardlnn_nodes_from_lags" in args.benchmark_models:
            rank1 = specs[0]
            rank1_width = len(rank1.target_lags) + sum(len(lags) for lags in rank1.exog_lags.values())
            manifest.update(ardlnn_lag_selection="train_only_ARDL_AIC_rank1",
                            ardlnn_lag_spec=rank1.label,
                            ardlnn_effective_hidden_units=rank1_width)
        save_manifest()
        dates = frame.index[6:]
        n_train, n_val = train_end - 6, val_end - train_end
        train_slice, val_slice, test_slice = slice(0, n_train), slice(n_train, n_train+n_val), slice(n_train+n_val, None)
        metric_rows, forecast_rows, search_rows = [], [], []

        def model_for(pipeline, width, shape, outputs, seed):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            with tf.device(device):
                if pipeline in {"lstm", "gru"}:
                    recurrent_layer = tf.keras.layers.LSTM if pipeline == "lstm" else tf.keras.layers.GRU
                    first, second = (8, 21) if pipeline == "lstm" else (10, 75)
                    if legacy_recurrent:
                        first, second = 128, 128
                    activation = 'tanh' if legacy_recurrent else 'sigmoid'
                    layers = [tf.keras.layers.Input(shape=shape),
                        recurrent_layer(first, activation=activation, return_sequences=True),
                        tf.keras.layers.Dropout(0.2 if legacy_recurrent or pipeline == "lstm" else 0.4),
                        recurrent_layer(second, activation=activation),
                        tf.keras.layers.Dropout(0.2 if legacy_recurrent else 0.4), tf.keras.layers.Dense(outputs)]
                else:
                    layers = [tf.keras.layers.Input(shape=shape), tf.keras.layers.Dense(width, activation="tanh"), tf.keras.layers.Dense(outputs)]
                model = tf.keras.Sequential(layers)
                optimizer = tf.keras.optimizers.SGD(learning_rate=0.1) if pipeline in {"lstm", "gru"} and not legacy_recurrent else tf.keras.optimizers.Adam(learning_rate=lr)
                model.compile(optimizer=optimizer, loss="mse", run_eagerly=args.tensorflow_run_eagerly)
            return model

        def target_prediction(model, x):
            pred = np.asarray(model.predict(x, batch_size=32, verbose=0))[:, :1]
            return scalers[TARGET].inverse_transform(pred).ravel()

        def record(pipeline, config_id, seed, split, ds, pred):
            actual = frame.loc[ds, TARGET].to_numpy()
            metric_rows.append(dict(pipeline=pipeline, configuration_id=config_id, seed=seed, split=split, **evaluate_forecast(actual, pred)))
            for date, actual_value, value in zip(ds, actual, pred):
                forecast_rows.append(dict(date=date, split=split, actual=actual_value, predicted=value, seed=seed, pipeline=pipeline, scale="level", configuration_id=config_id, forecast_protocol="rolling_one_step_observed_history"))

        for pipeline in ("ardl_ffnn_no_vmd", "ardl_rank1_ffnn", "ardlnn_nodes_from_lags", "ardlnn_wrapper_nodes_from_lags", "varnn", "varnn_nodes_from_input", "lstm", "gru"):
            if pipeline not in args.benchmark_models:
                continue
            candidates = []
            if pipeline in {"ardl_ffnn_no_vmd", "ardl_rank1_ffnn", "ardlnn_nodes_from_lags", "ardlnn_wrapper_nodes_from_lags"}:
                for spec in (specs[:1] if pipeline in {"ardlnn_nodes_from_lags", "ardl_rank1_ffnn"} else specs):
                    design = build_lagged_design(scaled, TARGET, spec).loc[dates]
                    candidates.append((spec.label, design.drop(columns=TARGET).to_numpy(np.float32), design[[TARGET]].to_numpy(np.float32)))
            else:
                recurrent = pipeline in {"lstm", "gru"}
                x, y = windows(scaled, recurrent_lookback if recurrent else var_order, recurrent)
                candidates.append((f"lag={recurrent_lookback if recurrent else var_order}", x, y[:, :1]))
            effective_widths = (len(frame.columns) * var_order,) if pipeline == "varnn" and args.varnn_nodes_from_input else widths
            if pipeline == "varnn_nodes_from_input":
                effective_widths = (len(frame.columns) * var_order,)
            if pipeline == "ardlnn_nodes_from_lags":
                effective_widths = (rank1_width,)
            recurrent = pipeline in {"lstm", "gru"}
            fit_start = recurrent_lookback - 6 if recurrent else 0
            if recurrent:
                effective_widths = (128 if legacy_recurrent else (8 if pipeline == "lstm" else 10),)
            auto_wrapper = pipeline == "ardlnn_wrapper_nodes_from_lags"
            if auto_wrapper:
                effective_widths = (None,)
            for width in effective_widths:
                config_id = f"h{width}_tanh_lr{str(lr).replace('.', 'p')}"
                if recurrent:
                    config_id = "h8x21_sigmoid_sgd_lr0p1_dropout0p2x0p4_window10" if pipeline == "lstm" else "h10x75_sigmoid_sgd_lr0p1_dropout0p4x0p4_window10"
                    if legacy_recurrent:
                        config_id = f"h128_tanh_lr{str(lr).replace('.', 'p')}_layers2_dropout0p2_window24"
                candidate_results = []
                for label, x, y in candidates:
                    candidate_width = x.shape[1] if auto_wrapper else width
                    candidate_config_id = f"h{candidate_width}_tanh_lr{str(lr).replace('.', 'p')}"
                    if recurrent:
                        candidate_config_id = config_id
                    member_results = []
                    for seed in seeds:
                        model = model_for(pipeline, candidate_width, x.shape[1:], y.shape[1], seed)
                        callback = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, min_delta=1e-5, restore_best_weights=True)
                        history = model.fit(x[fit_start:n_train], y[fit_start:n_train], validation_data=(x[val_slice], y[val_slice]), epochs=100, batch_size=32, shuffle=True, callbacks=[] if recurrent else [callback], verbose=0)
                        epoch = 100 if recurrent else int(np.argmin(history.history["val_loss"]) + 1)
                        pred = target_prediction(model, x[val_slice])
                        score = evaluate_forecast(frame.loc[dates[val_slice], TARGET], pred)
                        search_rows.append(dict(pipeline=pipeline, configuration_id=candidate_config_id, hidden_units=candidate_width, input_dimension=int(np.prod(x.shape[1:])), seed=seed, lag_spec=label, best_epoch=epoch, epochs_trained=len(history.history["loss"]), **score))
                        member_results.append((seed, epoch, pred, score["RMSE"]))
                    candidate_results.append((np.mean([r[3] for r in member_results]), label, x, y, member_results))
                _, label, x, y, members = min(candidate_results, key=lambda row: row[0])
                if auto_wrapper:
                    width = x.shape[1]
                    config_id = f"h{width}_tanh_lr{str(lr).replace('.', 'p')}"
                    manifest.update(ardlnn_wrapper_node_rule="hidden_units_equals_candidate_input_dimension",
                                    ardlnn_wrapper_selected_lag_spec=label,
                                    ardlnn_wrapper_effective_hidden_units=width)
                for seed, epoch, pred, _ in members:
                    record(pipeline, config_id, seed, "validation", dates[val_slice], pred)
                    model = model_for(pipeline, width, x.shape[1:], y.shape[1], seed)
                    model.fit(x[fit_start:n_train+n_val], y[fit_start:n_train+n_val], epochs=epoch, batch_size=32, shuffle=True, verbose=0)
                    record(pipeline, config_id, seed, "test", dates[test_slice], target_prediction(model, x[test_slice]))
                print(f"[{pipeline}] {config_id}: selected {label}", flush=True)
                pd.DataFrame(metric_rows).to_csv(root / "all_config_seed_metrics.csv", index=False)
                pd.DataFrame(forecast_rows).to_csv(root / "benchmark_forecasts_comparison.csv", index=False)
                pd.DataFrame(search_rows).to_csv(root / "validation_search.csv", index=False)
        if "random_forest" in args.benchmark_models:
            x, _ = windows(scaled, 6)
            y = frame.loc[dates, TARGET].to_numpy()
            rf_audit = []
            for depth in (3, 6, None):
                for leaf in (1, 5):
                    config_id = f"trees200_depth{depth}_leaf{leaf}"
                    for seed in seeds:
                        model = RandomForestRegressor(n_estimators=200, max_depth=depth, min_samples_leaf=leaf, random_state=seed, n_jobs=-1)
                        model.fit(x[train_slice], y[train_slice])
                        pred = model.predict(x[val_slice])
                        record("random_forest", config_id, seed, "validation", dates[val_slice], pred)
                        rf_audit.append(dict(configuration_id=config_id, seed=seed, **evaluate_forecast(y[val_slice], pred)))
                        model.fit(x[:n_train+n_val], y[:n_train+n_val])
                        record("random_forest", config_id, seed, "test", dates[test_slice], model.predict(x[test_slice]))
            pd.DataFrame(rf_audit).to_csv(root / "random_forest_validation_search.csv", index=False)
        if "sarimax" in args.benchmark_models:
            cfg = SARIMAXConfig()
            sarimax_audit = []
            eligible = []
            for order in cfg.order_grid:
                for seasonal in cfg.seasonal_order_grid:
                    config_id = f"order{order}_seasonal{seasonal}"
                    try:
                        pred, aic, converged, iterations = fit_predict_sarimax(frame, target=TARGET, features=FEATURES, fit_end=train_end, prediction_start=train_end, prediction_end=val_end, order=order, seasonal_order=seasonal, config=cfg)
                        score = evaluate_forecast(frame[TARGET].iloc[train_end:val_end], pred)
                        sarimax_audit.append(dict(configuration_id=config_id, converged=converged, aic=aic, **score))
                        if converged:
                            eligible.append((score['RMSE'], config_id, order, seasonal, pred))
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        sarimax_audit.append(dict(configuration_id=config_id, converged=False, error=str(exc)))
            pd.DataFrame(sarimax_audit).to_csv(root / "sarimax_validation_search.csv", index=False)
            if not eligible:
                raise ValueError('No converged SARIMAX validation candidate')
            _, config_id, order, seasonal, val_pred = min(eligible, key=lambda row: row[0])
            test_pred, _, converged, _ = fit_predict_sarimax(frame, target=TARGET, features=FEATURES, fit_end=val_end, prediction_start=val_end, prediction_end=len(frame), order=order, seasonal_order=seasonal, config=cfg)
            if not converged:
                raise ValueError('Validation-selected SARIMAX failed refit convergence')
            record('sarimax', config_id, None, 'validation', dates[val_slice], val_pred)
            record('sarimax', config_id, None, 'test', dates[test_slice], test_pred)
        for split, ds in (("validation", dates[val_slice]), ("test", dates[test_slice])):
            if "naive_last_observation" in args.benchmark_models:
                record("naive_last_observation", "last_value", None, split, ds, frame[TARGET].shift(1).loc[ds].to_numpy())
        metrics = pd.DataFrame(metric_rows)
        metrics.to_csv(root / "all_config_seed_metrics.csv", index=False)
        pd.DataFrame(forecast_rows).to_csv(root / "benchmark_forecasts_comparison.csv", index=False)
        per_config = metrics.groupby(["pipeline", "configuration_id", "split"], as_index=False)[list(METRICS)].mean()
        per_config.to_csv(root / "configuration_metrics.csv", index=False)
        per_config.groupby(["pipeline", "split"], as_index=False)[list(METRICS)].mean().to_csv(root / "grid_average_metrics.csv", index=False)
        selected = per_config[per_config.split.eq("validation")].sort_values("RMSE").groupby("pipeline", as_index=False).head(1)
        selected.to_csv(root / "selected_configurations.csv", index=False)
        metrics.merge(selected[["pipeline", "configuration_id"]], on=["pipeline", "configuration_id"]).to_csv(root / "selected_configuration_metrics.csv", index=False)
        selected_members = metrics.merge(selected[["pipeline", "configuration_id"]], on=["pipeline", "configuration_id"])
        comparison = []
        for (pipeline, config_id), group in selected_members.groupby(["pipeline", "configuration_id"]):
            row = dict(pipeline=pipeline, configuration_id=config_id)
            for split in ('validation', 'test'):
                members = group[group.split.eq(split)]
                for name in METRICS:
                    row[f'{split}_{name}'] = members[name].mean()
                    if split == 'test':
                        row[f'test_{name}_sd'] = members[name].std(ddof=1)
                if split == 'test':
                    row['test_run_count'] = len(members)
            comparison.append(row)
        pd.DataFrame(comparison).to_csv(root / 'selected_validation_test_comparison.csv', index=False)
        manifest["status"] = "success"
        print(f"Completed {profile} benchmark: {root}", flush=True)
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save_manifest()
