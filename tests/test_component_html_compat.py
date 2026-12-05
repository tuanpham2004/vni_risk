"""Regression tests for Streamlit's built-in HTML component API."""
import sys
import types

import src.chart_components as chart_components


def _install_fake_streamlit(monkeypatch, calls):
    streamlit_module = types.ModuleType("streamlit")
    streamlit_module.__path__ = []
    components_module = types.ModuleType("streamlit.components")
    components_module.__path__ = []
    v1_module = types.ModuleType("streamlit.components.v1")

    # Match the supported built-in API: there is intentionally no `key` arg.
    def html(html, width=None, height=None, scrolling=False, *, tab_index=None):
        calls.append({
            "html": html,
            "width": width,
            "height": height,
            "scrolling": scrolling,
            "tab_index": tab_index,
        })

    v1_module.html = html
    streamlit_module.components = components_module
    components_module.v1 = v1_module
    monkeypatch.setitem(sys.modules, "streamlit", streamlit_module)
    monkeypatch.setitem(sys.modules, "streamlit.components", components_module)
    monkeypatch.setitem(sys.modules, "streamlit.components.v1", v1_module)


def test_render_tv_charts_does_not_forward_unsupported_key(monkeypatch):
    calls = []
    _install_fake_streamlit(monkeypatch, calls)
    monkeypatch.setattr(chart_components, "build_tv_document", lambda charts, rows: "<html>tv</html>")

    chart_components.render_tv_charts(
        [{"series": []}], height=500, key="overview_chart"
    )

    assert len(calls) == 1
    assert calls[0]["height"] == 500
    assert calls[0]["scrolling"] is False
    assert "key" not in calls[0]


def test_render_echarts_does_not_forward_unsupported_key(monkeypatch):
    calls = []
    _install_fake_streamlit(monkeypatch, calls)
    monkeypatch.setattr(chart_components, "build_echarts_document", lambda *args, **kwargs: "<html>echarts</html>")

    chart_components.render_echarts_bar(
        ["GARCH"], [0.1], height=420, key="evaluation_chart"
    )

    assert len(calls) == 1
    assert calls[0]["height"] == 420
    assert calls[0]["scrolling"] is False
    assert "key" not in calls[0]
