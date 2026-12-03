import html
import json
from pathlib import Path
import plotly.graph_objects as go
from .data import read_csv


def create_report(directory):
    directory=Path(directory)
    manifest=json.loads((directory/'run_manifest.json').read_text());rows=read_csv(directory/'results.csv')
    standards=[r for r in rows if r['standard_concentration_mM']]
    fig=go.Figure()
    for analyte in ('ethanol','ammonium'):
        valid=[r for r in standards if r['analyte']==analyte and r['tube_mM']]
        fig.add_trace(go.Scatter(x=[float(r['standard_concentration_mM']) for r in valid],y=[float(r['tube_mM']) for r in valid],mode='markers',name=analyte,text=[r['sample_id'] for r in valid]))
    maxc=max([float(r['standard_concentration_mM']) for r in standards if r['tube_mM']]+[1])
    fig.add_trace(go.Scatter(x=[0,maxc],y=[0,maxc],mode='lines',line=dict(dash='dash',color='#a1aab4'),name='100% recovery'))
    fig.update_layout(template='plotly_white',title='Standard recovery · missing estimates are withheld, not zero',xaxis_title='Nominal final-tube concentration (mM)',yaxis_title='Estimated final-tube concentration (mM)')
    fields=['sample_id','analyte','status','tube_mM','recovery_percent','error']
    table='<table><tr>'+''.join('<th>'+k+'</th>' for k in fields)+'</tr>'
    for r in standards:table+='<tr>'+''.join('<td>'+html.escape(r[k])+'</td>' for k in fields)+'</tr>'
    table+='</table>'
    counts='; '.join(f'{k}: {v}' for k,v in manifest['status_counts'].items())
    page=f'<!doctype html><html><head><meta charset="utf-8"><title>NMR analysis review</title><style>body{{font:15px system-ui;margin:40px auto;max-width:1250px;padding:15px;color:#19374b}}table{{border-collapse:collapse;width:100%;font-size:12px}}td,th{{padding:9px;border-bottom:1px solid #dde3e8;text-align:left}}p{{line-height:1.6}}.warning{{background:#fff1cb;padding:18px;border-radius:8px}}</style></head><body><h1>NMR targeted analysis · {html.escape(manifest["mode"])}</h1><p>{manifest["acquisition_count"]} acquisitions; {manifest["result_count"]} analyte records. All results remain unreviewed.</p><p class="warning">Running successfully is a software check. It does not establish concentration accuracy. Inspect standard recovery, phase evidence, overlap, and sample preparation before accepting results. Ammonium requires an applicable calibration; weak or absent standards do not justify reporting zero.</p><p>{html.escape(counts)}</p>'
    page+=fig.to_html(full_html=False,include_plotlyjs=True)+table
    page+='<p><a href="results.csv">All results CSV</a> · <a href="run_manifest.json">Run provenance</a> · <a href="../phase_investigation/phase_comparison.html">Phase investigation</a></p></body></html>'
    (directory/'review_report.html').write_text(page)
