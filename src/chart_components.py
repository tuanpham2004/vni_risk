"""Interactive chart components that mirror vnindex-main.

Time series use the exact Lightweight Charts + tvchart.js stack shipped by
vnindex-main.  Categorical comparison charts use the bundled Apache ECharts
library and the same neutral VNRisk theme.
"""
from __future__ import annotations

import json
from functools import lru_cache
from html import escape
from pathlib import Path
from typing import Any


ASSET_DIR = Path(__file__).resolve().parents[1] / "assets"
MODEL_LINE = {
    "GARCH": {"color": "#3D5A80", "style": 0},
    "APARCH": {"color": "#3D5A80", "style": 2},
    "FIAPARCH": {"color": "#3D5A80", "style": 1},
    "LSTM": {"color": "#2A7F62", "style": 2},
    "GRU": {"color": "#2A7F62", "style": 0},
    "GRU-GARCH": {"color": "#C0662B", "style": 0},
    "GRU-APARCH": {"color": "#C0662B", "style": 2},
    "GRU-FIAPARCH": {"color": "#C0662B", "style": 1},
    "Sigma_Target": {"color": "#1D1C1A", "style": 0, "width": 2.5},
}
MODEL_COLORS = {
    "GARCH": "#3D5A80", "APARCH": "#6F88AD", "FIAPARCH": "#9FB0C8",
    "LSTM": "#6FA896", "GRU": "#2A7F62",
    "GRU-GARCH": "#C0662B", "GRU-APARCH": "#D58E5C", "GRU-FIAPARCH": "#E4B48E",
    "Sigma_Target": "#1D1C1A",
}


@lru_cache(maxsize=1)
def _lightweight_source() -> str:
    path = ASSET_DIR / "lightweight-charts.js"
    if not path.exists():
        raise FileNotFoundError(f"Thiếu thư viện biểu đồ: {path}")
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _tvchart_source() -> str:
    path = ASSET_DIR / "vnindex_tvchart.js"
    if not path.exists():
        raise FileNotFoundError(f"Thiếu mã tvchart.js: {path}")
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _echarts_source() -> str:
    path = ASSET_DIR / "echarts.min.js"
    if not path.exists():
        raise FileNotFoundError(f"Thiếu thư viện ECharts: {path}")
    return path.read_text(encoding="utf-8")


def _json_for_script(value: Any) -> str:
    """Serialize JSON safely for an inline script block."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")


def series_from_frame(
    frame,
    column: str,
    *,
    name: str | None = None,
    color: str = "#1D1C1A",
    kind: str = "line",
    width: float = 1.8,
    style: int = 0,
    fill: str | None = None,
    keep: bool = False,
    visible: bool = True,
    markers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convert a date-indexed pandas frame to Lightweight Charts data points.

    All dates are retained. Null/NaN feature warm-up rows are omitted only for
    the affected series, never by trimming the underlying market history.
    """
    import math

    points: list[dict[str, Any]] = []
    for date, raw_value in frame[column].items():
        if raw_value is None:
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value):
            continue
        ts = date.strftime("%Y-%m-%d") if hasattr(date, "strftime") else str(date)[:10]
        points.append({"time": ts, "value": value})
    spec: dict[str, Any] = {
        "id": column,
        "name": name or column,
        "type": kind,
        "data": points,
        "color": color,
        "width": width,
        "style": style,
        "visible": visible,
        "keep": keep,
    }
    if fill:
        spec["fill"] = fill
    if markers:
        spec["markers"] = markers
    return spec


def model_series_from_frame(frame, model: str, *, selected: bool = True) -> dict[str, Any]:
    style = MODEL_LINE.get(model, {"color": "#1D1C1A", "style": 0})
    spec = series_from_frame(
        frame,
        model,
        color=style["color"],
        width=float(style.get("width", 1.8)),
        style=int(style.get("style", 0)),
        keep=(model == "Sigma_Target"),
    )
    spec["visible"] = selected
    return spec


# def _chart_panel_html(index: int, chart: dict[str, Any]) -> str:
#     title = escape(str(chart.get("title", "")))
#     caption = escape(str(chart.get("caption", "")))
#     height = int(chart.get("height", 320))
#     if chart.get("bare"):
#         return f'<div id="tv-chart-{index}" class="tv-mount tv-bare" style="height:{height}px"></div>'
#     return (
#         '<section class="tv-panel">'
#         f'<div class="tv-panel-head"><h3>{title}</h3>'
#         + (f'<p>{caption}</p>' if caption else "")
#         + "</div>"
#         f'<div id="tv-chart-{index}" class="tv-mount" style="height:{height}px"></div>'
#         "</section>"
#     )

def _chart_panel_html(index: int, chart: dict[str, Any]) -> str:
    title = escape(str(chart.get("title", "")))
    caption = escape(str(chart.get("caption", "")))
    height = int(chart.get("height", 320))

    # Toolbar cao khoảng 32px.
    # Bare panel có thêm padding và border tổng cộng khoảng 20px.
    if chart.get("bare"):
        mount_height = height + 52
        return (
            f'<div id="tv-chart-{index}" class="tv-mount tv-bare" '
            f'style="height:{mount_height}px"></div>'
        )

    mount_height = height + 32
    return (
        '<section class="tv-panel">'
        f'<div class="tv-panel-head"><h3>{title}</h3>'
        + (f'<p>{caption}</p>' if caption else "")
        + "</div>"
        f'<div id="tv-chart-{index}" class="tv-mount" '
        f'style="height:{mount_height}px"></div>'
        "</section>"
    )


def build_tv_document(charts: list[dict[str, Any]], rows: list[list[int]] | None = None) -> str:
    """Build one iframe document for one/many synchronized time-series charts."""
    if rows is None:
        rows = [[i] for i in range(len(charts))]
    row_html: list[str] = []
    for indexes in rows:
        cells = "".join(_chart_panel_html(i, charts[i]) for i in indexes)
        row_class = "tv-row tv-row-two" if len(indexes) > 1 else "tv-row"
        row_html.append(f'<div class="{row_class}">{cells}</div>')

    payload = []
    for chart in charts:
        options = dict(chart.get("options", {}))
        options.setdefault("height", int(chart.get("height", 320)))
        options.setdefault("format", chart.get("format", "pct"))
        options.setdefault("digits", int(chart.get("digits", 2)))
        payload.append({"options": options, "series": chart.get("series", [])})

    data_json = _json_for_script(payload)
    lightweight = _lightweight_source()
    tvchart = _tvchart_source()

    return f'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{{--paper:#FBFAF7;--bg:#F3F2EE;--ink:#1D1C1A;--text2:#5F5C56;--text3:#9A968D;--border:#E2DFD7;--grid:#ECEAE4;}}
*{{box-sizing:border-box}}
html,body{{margin:0;padding:0;width:100%;background:transparent;color:var(--ink);font-family:Inter,system-ui,'Segoe UI',Arial,sans-serif}}
.tv-layout{{display:flex;flex-direction:column;gap:12px;width:100%;padding:0 1px 2px}}
.tv-row{{display:block;width:100%}}
.tv-row-two{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px;align-items:stretch}}
.tv-panel{{min-width:0;width:100%;padding:13px 15px 9px;border:1px solid var(--border);border-radius:9px;background:var(--paper);overflow:hidden}}
.tv-bare{{border:1px solid var(--border);border-radius:9px;background:var(--paper);padding:9px 12px;overflow:hidden}}
.tv-panel-head{{margin:0 0 6px}}
.tv-panel-head h3{{margin:0;color:var(--ink);font-size:15px;line-height:1.35;font-weight:650;letter-spacing:0}}
.tv-panel-head p{{margin:3px 0 0;color:var(--text3);font-size:11.5px;line-height:1.45}}
.tv-mount{{width:100%;min-width:0;position:relative}}
.tv{{position:relative;width:100%}}
.tv-toolbar{{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:5px;min-height:27px}}
.tv-ranges,.tv-actions{{display:flex;align-items:center;gap:2px;flex-wrap:wrap}}
.tv-btn{{border:0;background:transparent;font:inherit;font-size:12px;font-weight:550;color:var(--text2);padding:4px 8px;border-radius:5px;cursor:pointer;line-height:1.2}}
.tv-btn:hover{{background:var(--bg);color:var(--ink)}}
.tv-btn.on{{background:var(--ink);color:var(--paper)}}
.tv-btn.icon-only{{padding:4px 7px;display:inline-grid;place-items:center;font-size:14px}}
.tv-hint{{font-size:10px;color:var(--text3);margin-right:6px;white-space:nowrap}}
.tv-holder{{position:relative;width:100%;}}
.tv-legend{{position:absolute;top:3px;left:5px;z-index:3;pointer-events:none;max-width:calc(100% - 90px)}}
.tv-legend.outside{{position:static;max-width:none;margin:0 0 4px;display:flex;gap:8px;align-items:baseline;flex-wrap:wrap}}
.tv-legend.outside .tv-date{{margin:0;min-width:72px}}
.tv-date{{font-size:11px;color:var(--text3);font-variant-numeric:tabular-nums;margin-bottom:2px}}
.tv-items{{display:flex;flex-wrap:wrap;gap:2px 8px}}
.tv-item{{pointer-events:auto;display:inline-flex;align-items:center;gap:5px;border:0;background:rgba(251,250,247,.9);padding:1px 4px;border-radius:4px;font:inherit;font-size:11px;color:var(--ink);cursor:pointer;white-space:nowrap}}
.tv-item:hover{{background:var(--bg)}}
.tv-item .n{{color:var(--text2)}}
.tv-item .v{{font-variant-numeric:tabular-nums;font-weight:650}}
.tv-item.dim{{opacity:.45}}.tv-item.off{{opacity:.35;text-decoration:line-through}}
.tv-sw{{width:8px;height:8px;border-radius:2px;display:inline-block}}
@media(max-width:760px){{.tv-row-two{{grid-template-columns:minmax(0,1fr)}}.tv-hint{{display:none}}.tv-panel{{padding:10px}}}}
</style></head><body>
<div class="tv-layout">{''.join(row_html)}</div>
<script>{lightweight}</script>
<script>
window.VNRISK={{base:""}};
window.VR={{
  fmt:{{
    num:(v,d=2)=>new Intl.NumberFormat('vi-VN',{{minimumFractionDigits:d,maximumFractionDigits:d}}).format(Number(v)),
    pct:(v,d=2)=>new Intl.NumberFormat('vi-VN',{{minimumFractionDigits:d,maximumFractionDigits:d}}).format(Number(v)*100)+'%',
    date:(v)=>{{const s=typeof v==='string'?v:(v&&v.year?`${{v.year}}-${{String(v.month).padStart(2,'0')}}-${{String(v.day).padStart(2,'0')}}`:new Date(v).toISOString().slice(0,10));const d=new Date(s+'T00:00:00Z');return new Intl.DateTimeFormat('vi-VN',{{day:'2-digit',month:'2-digit',year:'numeric',timeZone:'UTC'}}).format(d);}}
  }},
  MODEL_LINE:{_json_for_script(MODEL_LINE)}
}};
</script>
<script>{tvchart}</script>
<script>
const specs={data_json};
const handles=[];
try{{
  specs.forEach((spec,i)=>{{
    const mount=document.getElementById('tv-chart-'+i);
    const opts=Object.assign({{}},spec.options,{{series:spec.series}});
    handles.push(window.VRTV.create(mount,opts));
  }});
  window.__vniCharts=handles;
}}catch(err){{
  document.body.innerHTML='<div style="padding:12px;color:#9b2c2c;font:13px Segoe UI,Arial">Không thể khởi tạo biểu đồ: '+String(err)+'</div>';
}}
</script></body></html>'''


def recommended_tv_iframe_height(
    charts: list[dict[str, Any]],
    rows: list[list[int]] | None = None,
    *,
    safety_px: int = 70,
) -> int:
    """Estimate the full iframe height so the time axis is never clipped.

    Lightweight Charts draws its time axis inside the plot holder. The Streamlit
    iframe must therefore include the panel heading, toolbar, optional external
    legend, plot holder, panel padding and row gaps. Older code used a manually
    chosen fixed height; several pages ended the iframe before the x-axis.
    """
    if rows is None:
        rows = [[i] for i in range(len(charts))]

    row_heights: list[int] = []
    for indexes in rows:
        cell_heights: list[int] = []
        for index in indexes:
            if index < 0 or index >= len(charts):
                raise IndexError(f"Chart index ngoài phạm vi: {index}")
            chart = charts[index]
            options = dict(chart.get("options", {}))
            plot_height = int(options.get("height", chart.get("height", 320)))
            series_count = len(chart.get("series") or [])
            legend_enabled = options.get("legend", True) is not False
            outside_legend = legend_enabled and series_count > 3

            if chart.get("bare"):
                # Bare panels have no title/caption card, only padding + toolbar.
                overhead = 58
            else:
                # Card padding + title/caption + toolbar + a little layout slack.
                overhead = 112
            if outside_legend:
                # 8-model legends can wrap on laptop/mobile widths.
                overhead += 42 if series_count >= 6 else 28
            cell_heights.append(plot_height + overhead)
        row_heights.append(max(cell_heights, default=0))

    if not row_heights:
        return max(int(safety_px), 1)
    row_gaps = 12 * max(0, len(row_heights) - 1)
    return max(int(safety_px), sum(row_heights) + row_gaps + int(safety_px))


def render_tv_charts(
    charts: list[dict[str, Any]],
    *,
    rows: list[list[int]] | None = None,
    height: int = 420,
    key: str | None = None,
) -> None:
    """Render Lightweight Charts without clipping title, legend or time axis.

    `height` remains a minimum for backward compatibility with existing pages;
    the actual iframe height is expanded when chart content requires more room.
    """
    html = build_tv_document(charts, rows)
    import streamlit.components.v1 as components
    actual_height = max(int(height), recommended_tv_iframe_height(charts, rows))
    # Streamlit's built-in components.html does not accept a `key` argument.
    # Keep `key` in this wrapper for backward compatibility with page callers.
    components.html(html, height=actual_height, scrolling=False)


def build_echarts_document(
    labels: list[str],
    values: list[float],
    *,
    orientation: str = "horizontal",
    value_format: str = "number",
    decimals: int = 2,
    colors: list[str] | None = None,
    expected_line: float | None = None,
    axis_suffix: str = "",
) -> str:
    """Build an ECharts bar chart using the original vnindex-main theme."""
    if len(labels) != len(values):
        raise ValueError("labels và values phải có cùng số phần tử")
    clean_values = [float(v) for v in values]
    if any(not __import__("math").isfinite(v) for v in clean_values):
        raise ValueError("Giá trị biểu đồ phải hữu hạn")
    palette = colors or ["#3D5A80"] * len(labels)
    if len(palette) < len(labels):
        palette = (palette * (len(labels) // max(1, len(palette)) + 1))[:len(labels)]
    echarts = _echarts_source()
    payload = _json_for_script({"labels": labels, "values": clean_values, "colors": palette, "expected": expected_line})
    horizontal = orientation == "horizontal"
    template = r'''<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>html,body{margin:0;padding:0;width:100%;height:100%;background:transparent;font-family:Inter,system-ui,'Segoe UI',Arial,sans-serif}#chart{width:100%;height:100%;min-height:240px;border:1px solid #E2DFD7;border-radius:9px;background:#FBFAF7;overflow:hidden}</style></head><body><div id="chart"></div>
<script>__ECHARTS__</script><script>
const d=__PAYLOAD__;
const valueFormat="__VALUE_FORMAT__";
const decimals=__DECIMALS__;
const axisSuffix="__AXIS_SUFFIX__";
const horizontal=__HORIZONTAL__;
echarts.registerTheme('vnrisk',{
 color:['#3D5A80','#2A7F62','#C0662B','#6F88AD','#6FA896','#D58E5C','#9FB0C8','#E4B48E'],
 backgroundColor:'transparent',
 textStyle:{fontFamily:"Inter, system-ui, 'Segoe UI', sans-serif",color:'#5F5C56'},
 title:{textStyle:{color:'#1D1C1A',fontWeight:600,fontSize:14}},
 legend:{textStyle:{color:'#5F5C56',fontSize:12},icon:'roundRect',itemWidth:12,itemHeight:8},
 categoryAxis:{axisLine:{lineStyle:{color:'#CFCBC1'}},axisTick:{show:false},axisLabel:{color:'#5F5C56',fontSize:11},splitLine:{show:false}},
 valueAxis:{axisLine:{show:false},axisTick:{show:false},axisLabel:{color:'#5F5C56',fontSize:11},splitLine:{lineStyle:{color:'#ECEAE4',type:'dashed'}}},
 timeAxis:{axisLine:{lineStyle:{color:'#CFCBC1'}},axisTick:{show:false},axisLabel:{color:'#5F5C56',fontSize:11,hideOverlap:true},splitLine:{show:false}},
 tooltip:{backgroundColor:'#FBFAF7',borderColor:'#E2DFD7',borderWidth:1,padding:[8,12],textStyle:{color:'#1D1C1A',fontSize:12},extraCssText:'box-shadow:0 6px 20px rgba(29,28,26,.10);border-radius:8px;',axisPointer:{lineStyle:{color:'#9A968D',type:'dashed'},crossStyle:{color:'#9A968D'}}},
 dataZoom:{borderColor:'#E2DFD7',fillerColor:'rgba(29,28,26,.06)',handleStyle:{color:'#FBFAF7',borderColor:'#9A968D'},textStyle:{color:'#9A968D',fontSize:10},dataBackground:{lineStyle:{color:'#CFCBC1'},areaStyle:{color:'#ECEAE4'}},moveHandleSize:0,brushSelect:false}
});
const chart=echarts.init(document.getElementById('chart'),'vnrisk',{renderer:'canvas'});
const fmt=(v)=>{
  const x=Number(v);
  if(valueFormat==='pct') return (x*100).toFixed(decimals)+'%';
  if(valueFormat==='pct_points') return x.toFixed(decimals)+'%';
  if(valueFormat==='sci') return x.toExponential(decimals);
  return x.toLocaleString('vi-VN',{minimumFractionDigits:decimals,maximumFractionDigits:decimals})+axisSuffix;
};
let option;
if(horizontal){
 option={animationDuration:350,grid:{left:12,right:112,top:12,bottom:12,containLabel:true},
  tooltip:{trigger:'axis',axisPointer:{type:'shadow'},formatter:(p)=>'<b>'+p[0].name+'</b><br>'+fmt(p[0].value)},
  xAxis:{type:'value',min:0,axisLabel:{formatter:(v)=>valueFormat==='sci'?(v*1e5).toFixed(1)+'e-5':fmt(v)}},
  yAxis:{type:'category',data:d.labels,axisLabel:{color:'#1D1C1A',fontWeight:500},axisTick:{show:false}},
  series:[{type:'bar',barWidth:'58%',data:d.values.map((v,i)=>({value:v,itemStyle:{color:d.colors[i],borderRadius:[0,4,4,0]}})),
    label:{show:true,position:'right',distance:6,color:'#1D1C1A',fontSize:11,formatter:(p)=>fmt(p.value)}}]};
}else{
 const series={type:'bar',barWidth:'52%',data:d.values.map((v,i)=>({value:v,itemStyle:{color:d.colors[i],borderRadius:[4,4,0,0]}})),
   label:{show:true,position:'top',color:'#1D1C1A',fontSize:11,formatter:(p)=>fmt(p.value)}};
 if(d.expected!==null) series.markLine={symbol:'none',data:[{yAxis:d.expected}],lineStyle:{color:'#B23A2E',type:'dashed',width:1.4},label:{formatter:'Mức danh nghĩa '+fmt(d.expected),position:'insideEndTop',color:'#B23A2E'}};
 option={animationDuration:350,grid:{left:28,right:18,top:34,bottom:44,containLabel:true},
  tooltip:{trigger:'axis',axisPointer:{type:'shadow'},formatter:(p)=>'<b>'+p[0].name+'</b><br>'+fmt(p[0].value)},
  xAxis:{type:'category',data:d.labels,axisLabel:{interval:0,color:'#1D1C1A',fontSize:10}},
  yAxis:{type:'value',min:0,axisLabel:{formatter:(v)=>fmt(v)}},
  series:[series]};
}
chart.setOption(option);
if(typeof ResizeObserver!=='undefined') new ResizeObserver(()=>chart.resize()).observe(document.getElementById('chart'));
window.addEventListener('resize',()=>chart.resize());
</script></body></html>'''
    return (template
            .replace("__ECHARTS__", echarts)
            .replace("__PAYLOAD__", payload)
            .replace("__VALUE_FORMAT__", value_format)
            .replace("__DECIMALS__", str(int(decimals)))
            .replace("__AXIS_SUFFIX__", axis_suffix)
            .replace("__HORIZONTAL__", "true" if horizontal else "false"))

def render_echarts_bar(
    labels: list[str],
    values: list[float],
    *,
    orientation: str = "horizontal",
    value_format: str = "number",
    decimals: int = 2,
    colors: list[str] | None = None,
    expected_line: float | None = None,
    height: int = 420,
    key: str | None = None,
    axis_suffix: str = "",
) -> None:
    html = build_echarts_document(
        labels, values, orientation=orientation, value_format=value_format,
        decimals=decimals, colors=colors, expected_line=expected_line,
        axis_suffix=axis_suffix,
    )
    import streamlit.components.v1 as components
    # Streamlit's built-in components.html does not accept a `key` argument.
    # Keep `key` in this wrapper for backward compatibility with page callers,
    # but do not forward it to components.html.
    components.html(html, height=int(height), scrolling=False)
