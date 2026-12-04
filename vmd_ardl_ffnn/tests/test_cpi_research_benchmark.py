"""Fast orchestration checks; neural training is replaced by a deterministic stub."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pandas as pd

from vmd_ardl_ffnn import cpi_research_benchmark as benchmark
from vmd_ardl_ffnn.features import LagSpec
from vmd_ardl_ffnn.metrics import evaluate_forecast


def test_cpi_benchmark_complete_grid(tmp_path, monkeypatch):
    dates = pd.date_range('1995-02-01', periods=359, freq='MS')
    frame = pd.DataFrame(np.random.default_rng(7).normal(size=(359, 5)), index=dates, columns=[benchmark.TARGET, *benchmark.FEATURES])
    monkeypatch.setattr(benchmark, 'load_panel', lambda path: frame)
    spec = LagSpec((1, 6), {name: (1,) for name in benchmark.FEATURES})
    monkeypatch.setattr(benchmark.ARDLOrderSelector, 'select', lambda *a: (pd.DataFrame({'ok': [1]}), [spec]))
    monkeypatch.setattr(benchmark, 'select_var_order', lambda train: (2, pd.DataFrame({'lag': [2], 'aic': [1.]})))

    class Model:
        def __init__(self, layers):
            self.outputs = layers[-1]
        def compile(self, **kwargs): pass
        def fit(self, *args, **kwargs):
            return SimpleNamespace(history={'val_loss': [1., .5], 'loss': [1., .5]})
        def predict(self, x, **kwargs):
            return np.zeros((len(x), self.outputs))

    tf = SimpleNamespace(device=lambda d: nullcontext(), keras=SimpleNamespace(
        backend=SimpleNamespace(clear_session=lambda: None),
        utils=SimpleNamespace(set_random_seed=lambda seed: None),
        layers=SimpleNamespace(Input=lambda **k: None, Dense=lambda n, **k: n, LSTM=lambda n, **k: n, GRU=lambda n, **k: n, Dropout=lambda rate: None),
        optimizers=SimpleNamespace(Adam=lambda **k: None, SGD=lambda **k: None),
        callbacks=SimpleNamespace(EarlyStopping=lambda **k: None), Sequential=Model))
    monkeypatch.setattr(benchmark, 'bootstrap_tensorflow', lambda c: (tf, '/CPU:0', {}))
    source = tmp_path / 'source.csv'
    source.write_text('stub')
    args = SimpleNamespace(benchmark_hidden_units=[8,16,24,32,64], benchmark_learning_rate=.0003,
        paper_seeds=[7,42,123,2024,2025], run_id='check', output_root=tmp_path,
        data=source, tensorflow_device='cpu', gpu_index=0, tensorflow_run_eagerly=False,
        benchmark_models=['ardl_ffnn_no_vmd','varnn','lstm','naive_last_observation'], varnn_nodes_from_input=False)
    benchmark.run_cpi_benchmark(args)
    root = tmp_path / 'benchmark/check'
    metrics = pd.read_csv(root / 'all_config_seed_metrics.csv')
    assert set(metrics.pipeline) == {'ardl_ffnn_no_vmd', 'lstm', 'varnn', 'naive_last_observation'}
    assert len(metrics) == 112  # FFNN/VAR grids + fixed LSTM x five seeds, two splits + naive
    forecasts = pd.read_csv(root / 'benchmark_forecasts_comparison.csv')
    counts = forecasts.groupby(['pipeline','configuration_id','seed','split'], dropna=False).size()
    assert set(counts) == {54,55}
    for _, group in forecasts.groupby(['pipeline','configuration_id','seed','split'], dropna=False):
        assert group.date.nunique() == len(group)
    assert 'MSE' in pd.read_csv(root / 'grid_average_metrics.csv')
    # Automatic ARDL width uses the actual feature count, including target lags.
    args.run_id = 'rank1-auto'
    args.benchmark_models = ['ardlnn_nodes_from_lags']
    benchmark.run_cpi_benchmark(args)
    auto = pd.read_csv(tmp_path / 'benchmark/rank1-auto/all_config_seed_metrics.csv')
    assert set(auto.pipeline) == {'ardlnn_nodes_from_lags'}
    assert set(auto.configuration_id) == {'h6_tanh_lr0p0003'}  # 2 target + 4 exogenous
    assert len(auto) == 10  # five seeds, validation and test
    args.run_id = 'wrapper-auto'
    args.benchmark_models = ['ardlnn_wrapper_nodes_from_lags']
    second = LagSpec((1, 6), {name: (1, 2) for name in benchmark.FEATURES})
    monkeypatch.setattr(benchmark.ARDLOrderSelector, 'select', lambda *a: (pd.DataFrame({'ok': [1]}), [spec, second]))
    benchmark.run_cpi_benchmark(args)
    search = pd.read_csv(tmp_path / 'benchmark/wrapper-auto/validation_search.csv')
    assert len(search) == 10  # two specs times five seeds; no width grid
    assert set(search.hidden_units) == {6, 10}
    assert (search.hidden_units == search.input_dimension).all()
    selected = pd.read_csv(tmp_path / 'benchmark/wrapper-auto/all_config_seed_metrics.csv')
    assert len(selected) == 10
    assert selected.configuration_id.nunique() == 1
    # The same orchestration must honor unemployment column names and splits.
    us = pd.DataFrame(np.random.default_rng(11).normal(size=(309, 5)),
        columns=['unemployment_rate','manufacturing_hours','nonfarm_payrolls','cpi_all_items','industrial_prod'],
        index=pd.date_range('2000-01-01', periods=309, freq='MS'))
    us.index.name = 'date'
    us.to_csv(source)
    args.run_id = 'unemployment'
    args.dataset_profile = 'us-unemployment'
    args.benchmark_models = ['varnn','lstm','naive_last_observation']
    args.benchmark_hidden_units = [8]
    benchmark.run_cpi_benchmark(args)
    us_fc = pd.read_csv(tmp_path / 'benchmark/unemployment/benchmark_forecasts_comparison.csv')
    assert us_fc[us_fc.split.eq('test')].date.nunique() == 47
    assert us_fc[us_fc.split.eq('validation')].date.nunique() == 46
    assert us_fc[us_fc.split.eq('test')].date.min() == '2021-11-01'
    class FakeForest:
        def __init__(self, **kwargs): pass
        def fit(self, x, y): self.mean = np.mean(y)
        def predict(self, x): return np.full(len(x), self.mean)
    monkeypatch.setattr(benchmark, 'RandomForestRegressor', FakeForest)
    monkeypatch.setattr(benchmark, 'fit_predict_sarimax', lambda frame, **kw: (
        np.zeros(kw['prediction_end'] - kw['prediction_start']), 0., True, 1))
    args.run_id = 'all-eleven'
    us_spec = LagSpec((1, 6), {name: (1,) for name in us.columns[1:]})
    monkeypatch.setattr(benchmark.ARDLOrderSelector, 'select', lambda *a: (pd.DataFrame({'ok': [1]}), [us_spec]))
    args.benchmark_models = ['ardl_ffnn_no_vmd','ardl_rank1_ffnn','ardlnn_nodes_from_lags',
        'ardlnn_wrapper_nodes_from_lags','varnn','varnn_nodes_from_input','lstm','gru',
        'random_forest','sarimax','naive_last_observation']
    benchmark.run_cpi_benchmark(args)
    comparison = pd.read_csv(tmp_path / 'benchmark/all-eleven/selected_validation_test_comparison.csv')
    assert len(comparison) == 11
    assert set(comparison.pipeline) == set(args.benchmark_models)
    assert comparison.test_MSE.notna().all()


def test_mse_is_per_run_squared_loss():
    result = evaluate_forecast([1,2], [2,4])
    assert result['MSE'] == 2.5
    assert np.isclose(result['RMSE'] ** 2, result['MSE'])


def test_var_order_delegates_to_statsmodels(monkeypatch):
    calls = []
    class FakeVAR:
        def __init__(self, train):
            calls.append(train)
        def select_order(self, **kwargs):
            assert kwargs == {'maxlags': 6, 'trend': 'c'}
            return SimpleNamespace(selected_orders={'aic': 0}, ics={'aic': [0., 1., 2.]})
    monkeypatch.setattr(benchmark, 'VAR', FakeVAR)
    train = pd.DataFrame({'a': [1., 2.]})
    lag, audit = benchmark.select_var_order(train)
    assert calls[0] is train
    assert lag == 1
    assert audit.loc[0, 'selected_by_aic']
    assert (audit.selected_lag_used == 1).all()
