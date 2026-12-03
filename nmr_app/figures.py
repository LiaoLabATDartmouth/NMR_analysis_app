"""Multi-sample spectrum and fixed target figures."""
import html as escape_html
import numpy as np
import plotly.graph_objects as go
from dash import dcc, html
from .preparation import correction_trace, phase_settings, baseline_ready
from .comparison import GROUPS, ordered_peaks, item_status, fit_rejection_summary, display_intensity_range
from .targets import PEAKS
from .phase_quality import METHOD_LABELS

GRAPH_CONFIG=dict(displaylogo=False,displayModeBar=True,scrollZoom=True,doubleClick='reset',
                  modeBarButtonsToRemove=['lasso2d','select2d'])
BASELINE_DASH='3px,2px'


def empty_figure(message='Load samples to view spectra',height=420):
    fig=go.Figure()
    fig.add_annotation(text=message,showarrow=False,font=dict(color='#637988',size=14))
    fig.update_layout(template='plotly_white',height=height,xaxis=dict(visible=False),yaxis=dict(visible=False),margin=dict(l=35,r=20,t=35,b=35))
    return fig


def diagnostic_text(q):
    error=q['reference_phase_error_deg'];negative=q['negative_area_percent']
    phase=f'{error:.2f}°' if error is not None else 'n/a'
    area=f'{negative:.2f}%' if negative is not None else 'n/a'
    return f'phase error {phase} · negative area {area}'


def display_gains(sample_ids,receiver_gains=None):
    """Validate a complete gain map; None retains the original display scale."""
    if receiver_gains is None: return {sid:1. for sid in sample_ids}
    gains={};invalid=[]
    for sid in sample_ids:
        try: gain=float(receiver_gains.get(sid))
        except (TypeError,ValueError): gain=np.nan
        if not np.isfinite(gain) or gain<=0: invalid.append(sid)
        else: gains[sid]=gain
    if invalid:
        raise ValueError('Receiver gain is missing or invalid for '+', '.join(invalid)+
                         '. Turn off gain normalization to view unscaled spectra.')
    return gains


def spectrum_comparison(originals,preparations,items_by_sample,colors,overlays,view,revision,full_intensity=False,manual_preview=None,receiver_gains=None):
    fig=go.Figure();shapes=set();quality_lines=[]
    gains=display_gains(originals,receiver_gains)
    preview=phase_settings('manual',manual_preview['phase0'],manual_preview['phase1'],manual_preview['pivot']) if manual_preview is not None else None
    for sid,original in originals.items():
        color=colors[sid];prepared=preparations.get(sid);gain=gains[sid]
        if 'loaded' in overlays:
            fig.add_trace(go.Scattergl(x=original.ppm,y=original.real/gain,name=sid+' · loaded',legendgroup=sid,
                mode='lines',line=dict(color=color,width=1),opacity=.2 if preview else (.4 if prepared else 1)))
        if prepared and 'phase' in overlays:
            sp=prepared['phased']
            fig.add_trace(go.Scattergl(x=sp.ppm,y=sp.real/gain,name=sid+' · phase',legendgroup=sid,
                mode='lines',line=dict(color=color,width=1.3),opacity=.25 if preview else None))
        seen=set()
        for item in items_by_sample.get(sid,[]):
            shapes.add(tuple(item['window']))
            if not baseline_ready(item): continue
            region=correction_trace(item['part'])
            for key,label in [('corrected','baseline corrected'),('baseline','local baseline fit')]:
                if key not in overlays: continue
                fig.add_trace(go.Scatter(x=region['x'],y=region[key]/gain,mode='lines',name=sid+' · '+label,
                    legendgroup=sid,showlegend=key not in seen,
                    opacity=.25 if preview else None,
                    line=dict(color=color,width=2 if key=='corrected' else 1.5,dash='solid' if key=='corrected' else BASELINE_DASH)))
                seen.add(key)
        if preview:
            angle=preview['phase0']+preview['phase1']*(original.ppm-preview['pivot'])
            trial=(original.signal*np.exp(-1j*np.deg2rad(angle))).real
            fig.add_trace(go.Scattergl(x=original.ppm,y=trial/gain,name=sid+' · manual preview',legendgroup=sid,
                mode='lines',line=dict(color=color,width=1.8,dash='dash')))
        if prepared:
            q=prepared['quality'];label=METHOD_LABELS[prepared['settings']['method']]
            if preview: label='Applied: '+label
            opt=prepared['phased'].processing['review_phase'].get('optimizer')
            quality_lines.append(dict(color=color,sample=escape_html.escape(sid),method=label,
                score=diagnostic_text(q),at_bound=bool(opt and opt['at_bound'])))
    for low,high in sorted(shapes): fig.add_vrect(x0=low,x1=high,fillcolor='#39b7a1',opacity=.07,line_width=0)
    low,high=sorted(view)
    yrange,water_clipped=display_intensity_range([(t.x,t.y) for t in fig.data],view,full_intensity)
    if water_clipped:
        fig.add_annotation(x=0,y=1,xref='paper',yref='paper',yshift=12,
            text='Water peak clipped · smaller peaks enlarged',showarrow=False,
            xanchor='left',yanchor='bottom',font=dict(size=11,color='#637988'))
    # Keep the canvas tall as samples are added. Full diagnostics remain in the
    # comparison table; this compact overlay shares a method heading when possible.
    if quality_lines:
        shared_method=len({line['method'] for line in quality_lines})==1
        lines=[f"<b>{escape_html.escape(quality_lines[0]['method'])}</b>"] if shared_method else []
        for line in quality_lines:
            method='' if shared_method else escape_html.escape(line['method'])+' · '
            bound=' · bound reached' if line['at_bound'] else ''
            lines.append(f"<span style=\"color:{line['color']}\">{line['sample']} · {method}{line['score']}{bound}</span>")
        fig.add_annotation(x=.99,y=.99,xref='paper',yref='paper',text='<br>'.join(lines),
            showarrow=False,xanchor='right',yanchor='top',align='right',font=dict(size=11,color='#385f65'),
            bgcolor='rgba(255,255,255,0.82)',borderpad=6)
    preview_height=26 if preview else 0
    if preview:
        pivot=preview['pivot']
        fig.add_shape(type='line',x0=pivot,x1=pivot,y0=0,y1=1,xref='x',yref='paper',
                      line=dict(color='#728990',width=1,dash='dot'))
        fig.add_annotation(x=pivot,y=0,xref='x',yref='paper',yshift=6,
                           text=f'Pivot {pivot:g} ppm',showarrow=False,xanchor='left',yanchor='bottom',
                           font=dict(size=10,color='#637988'))
        fig.add_annotation(x=0,y=1,xref='paper',yref='paper',yshift=16,
                           text='Manual preview — not applied',showarrow=False,xanchor='left',yanchor='bottom',
                           font=dict(size=12,color='#385f65'))
    top=40+preview_height
    fig.update_layout(template='plotly_white',height=640+preview_height,
        xaxis=dict(title='Chemical shift (ppm)',range=[high,low]),yaxis=dict(title='Intensity / receiver gain (a.u.)' if receiver_gains is not None else 'Intensity (a.u.)',range=yrange),
        dragmode='pan',uirevision=revision,showlegend=False,
        margin=dict(l=65,r=25,t=top,b=55),meta=dict(water_peak_clipped=water_clipped,
            display_normalization='receiver_gain' if receiver_gains is not None else 'none',
            receiver_gains=gains if receiver_gains is not None else None))
    return fig


def measured_display_area(item):
    """Read a measured area without treating a detection-only window as measured."""
    if not item or item.get('stage')!='area' or not item.get('detected') or item.get('failure_kind')=='baseline': return None
    try: value=float(item.get('area'))
    except (TypeError,ValueError): return None
    return value if np.isfinite(value) else None


def region_comparison(signal,items,colors,overlays,receiver_gains=None,reference_items=None):
    fig=go.Figure();bounds=[];legend_rows=[]
    gains=display_gains(items,receiver_gains)
    for index,(sid,item) in enumerate(items.items()):
        color=colors[sid];part=item.get('part');status=item.get('processing_status') or item_status(item);gain=gains[sid]
        if part:
            corrected=correction_trace(part)
            ready=baseline_ready(item)
            key='corrected' if ready and 'corrected' in overlays else 'phased'
            uncorrected=item.get('stage')=='area' and not ready and 'corrected' in overlays
            # A fitted background belongs to the spectrum BEFORE subtraction.
            # Keep that context visible when the corrected trace is also shown;
            # overlaying the original background alone on y - background makes
            # a valid sloping baseline appear displaced from the data it fits.
            if key=='corrected' and 'baseline' in overlays:
                fig.add_trace(go.Scatter(x=corrected['x'],y=corrected['phased']/gain,mode='lines',
                                        name=sid+' · before baseline subtraction',opacity=.3,
                                        line=dict(color=color,width=1)))
            fig.add_trace(go.Scatter(x=corrected['x'],y=corrected[key]/gain,mode='lines',name=sid,
                                    line=dict(color=color,width=1.6,dash='dot' if uncorrected else 'solid')))
            if ready and 'baseline' in overlays:
                fig.add_trace(go.Scatter(x=corrected['x'],y=corrected['baseline']/gain,mode='lines',name=sid+' · local baseline fit',
                                        line=dict(color=color,width=1.1,dash=BASELINE_DASH)))
            bounds.append(item['window'])
        area=measured_display_area(item)
        reference=measured_display_area((reference_items or {}).get(sid))
        ratio=area/reference if area is not None and reference is not None and reference>0 else None
        area_text=f'{area/gain:,.5g}' if area is not None else 'NaN'
        ratio_text=f'{ratio:.5g}' if ratio is not None and np.isfinite(ratio) else 'NaN'
        note=' · '+escape_html.escape(status) if area is None and status else ''
        reason=fit_rejection_summary(item) if area is None else ''
        if reason: note+=' · '+escape_html.escape(reason)
        if part and item.get('stage')=='area' and not baseline_ready(item) and 'corrected' in overlays:
            note+=' · Baseline not applied'
        legend_rows.append(dict(sample_id=sid,color=color,area=area_text,ratio=ratio_text,
            status=status if area is None else '',
            detail=' · '.join(v for v in (status,reason,
                'Baseline not applied' if part and item.get('stage')=='area' and not baseline_ready(item) else '') if v) if area is None else ''))
        fig.add_annotation(x=1,y=1,xref='paper',yref='paper',yshift=5+20*(len(items)-index-1),
            text=escape_html.escape(sid)+f' · Area: {area_text} · Area Ratio: {ratio_text}'+note,
            showarrow=False,xanchor='right',yanchor='bottom',align='right',font=dict(size=10,color=color))
    if not bounds: bounds=[PEAKS[signal]['region']]
    top=30+20*len(items);height=260+20*max(0,len(items)-1)
    fig.update_layout(template='plotly_white',height=height,showlegend=False,
        paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',margin=dict(l=70 if receiver_gains is not None else 48,r=16,t=top,b=45),
        xaxis=dict(title='ppm',range=[max(b[1] for b in bounds),min(b[0] for b in bounds)],fixedrange=True,gridcolor='#edf3f3'),
        yaxis=dict(title=dict(text='Intensity / receiver gain (a.u.)',font=dict(size=10)) if receiver_gains is not None else None,
                   fixedrange=True,gridcolor='#edf3f3',zerolinecolor='#dce8e6'),
        meta=dict(display_normalization='receiver_gain' if receiver_gains is not None else 'none',
                  receiver_gains=gains if receiver_gains is not None else None,legend_rows=legend_rows))
    return fig


def target_groups(items_by_sample,selected,colors,overlays,receiver_gains=None,ratio_reference=None):
    groups=[]
    references={sid:next((item for item in rows if item['signal_id']==ratio_reference),None)
                for sid,rows in items_by_sample.items()}
    for group,signals in GROUPS.items():
        cards=[]
        for signal in signals:
            if signal not in selected: continue
            items={sid:next((i for i in rows if i['signal_id']==signal),
                     dict(signal_id=signal,detected=False,area=None,window=PEAKS[signal]['region'],stage='search',processing_status='Processing unavailable'))
                   for sid,rows in items_by_sample.items()}
            fig=region_comparison(signal,items,colors,overlays,receiver_gains,reference_items=references)
            fig.layout.meta['area_ratio_reference']=ratio_reference
            legends=fig.layout.meta['legend_rows']
            # Responsive HTML legends can wrap within a card; Plotly annotations
            # are retained in the figure data for standalone inspection.
            fig.update_annotations(visible=False)
            fig.update_layout(height=240,margin_t=10)
            content=[html.H3(PEAKS[signal]['label']),dcc.Graph(figure=fig,
                style={'height':f"{fig.layout.height}px",'width':'100%'},
                config=dict(staticPlot=True,displayModeBar=False,responsive=True))]
            content.append(html.Div([
                html.Div([html.Span(row['sample_id'],className='peak-legend-sample'),
                    html.Span('Area: '+row['area']),html.Span('Area Ratio: '+row['ratio']),
                    *([html.Span(row['status'],className='peak-legend-status')] if row['status'] else [])],
                    className='peak-legend-line',style={'color':row['color']})
                for row in legends],className='peak-legend',role='region',tabIndex=0,
                **{'aria-label':PEAKS[signal]['label']+' sample areas'}))
            failed=[row for row in legends if row['detail']]
            if failed:
                content.append(html.Details([html.Summary(f'Fit checks ({len(failed)})'),
                    html.Div([html.Div([html.Strong(row['sample_id'],style={'color':row['color']}),
                        html.Ul([html.Li(check) for check in row['detail'].replace(' · ','; ').split('; ')])],
                        className='fit-check-row') for row in failed],
                        className='fit-check-list')],className='peak-fit-checks'))
            style_key=[]
            if any(baseline_ready(item) for item in items.values()) and 'corrected' in overlays:
                style_key.append('Solid: corrected')
            if any(trace.name.endswith(' · local baseline fit') for trace in fig.data):
                style_key.extend(['Faint: before subtraction' if 'corrected' in overlays else 'Solid: before subtraction',
                                  'Dashed: baseline fit'])
            if any(item.get('part') and item.get('stage')=='area' and not baseline_ready(item) for item in items.values()) and 'corrected' in overlays:
                style_key.append('Dotted: baseline not applied')
            if style_key: content.append(html.Div(' · '.join(style_key),className='small'))
            cards.append(html.Div(content,className='peak-card'))
        if cards:
            groups.append(html.Div([html.H3(group,className='compound-heading'),
                html.Div(cards,className='target-grid')],className='compound-group'))
    return groups


def quality_table(history,loaded):
    if not loaded or not history or history.get('load_id')!=loaded['load_id']: return ''
    if not any(not entry.get('label') for entry in history.get('entries',[])): return ''
    groups=[]
    for sid in loaded['sample_ids']:
        entries=[entry for entry in history.get('entries',[]) if entry['sample_id']==sid]
        rows=[]
        for index,entry in enumerate(entries):
            q=entry['quality'];r=q['reference_phase_error_deg'];n=q['negative_area_percent']
            method=entry.get('label') or METHOD_LABELS[entry['settings']['method']]
            if entry['settings']['method']=='manual' and not entry.get('label'):
                method+=f" ({entry['settings']['phase0']:g}°, {entry['settings']['phase1']:g}°/ppm; pivot {entry['settings'].get('pivot',0.):g} ppm)"
            cells=[html.Td(sid,rowSpan=len(entries),style={'color':loaded['colors'][sid],'verticalAlign':'top'})] if index==0 else []
            cells.extend([html.Td(method),html.Td('N/A' if r is None else f'{r:.2f}°'),html.Td('N/A' if n is None else f'{n:.2f}%'),
                html.Td(', '.join(f"{w['name'].replace('ethanol_','').upper()} ({w['window'][0]:.2f}–{w['window'][1]:.2f} ppm)" for w in q['windows']) or 'None')])
            rows.append(html.Tr(cells))
        if rows: groups.append(html.Tbody(rows))
    if not groups: return ''
    return html.Details([html.Summary('Compare applied phase methods'),html.P(
        'Lower reference phase error means better alignment of the reference peaks. Negative area is the percentage of reference signal below its estimated background; lower is generally better.',className='small'),
        html.Div(html.Table([html.Thead(html.Tr([html.Th(t) for t in ['Sample ID','Method','Reference phase error ↓','Negative area ↓','Scoring windows']])),*groups],className='phase-method-table'),
            className='table-scroll phase-history-scroll',role='region',tabIndex=0,
            **{'aria-label':'Applied phase method comparison'})],open=True)


def concentration_table(rows,colors):
    blocks=[]
    for signal in ordered_peaks([r['signal_id'] for r in rows]):
        selected=[r for r in rows if r['signal_id']==signal]
        body=[html.Tr([html.Td(r['sample_id'],style={'color':colors[r['sample_id']]}),
              html.Td(f"{r['tube_mM']:.5g}" if r.get('tube_mM') is not None else r['status'],title=r.get('reason',''))]) for r in selected]
        blocks.append(html.Div([html.H3(PEAKS[signal]['label']),html.Table([
            html.Thead(html.Tr([html.Th('Sample ID'),html.Th('Concentration (mM)')])),html.Tbody(body)])],className='concentration-group'))
    return blocks


def calibration_figure(rule):
    low,high=rule['range_mM']
    fig=go.Figure(go.Scatter(x=[p['concentration_mM'] for p in rule['points']],y=[p['response'] for p in rule['points']],mode='markers',name='Standards'))
    fig.add_trace(go.Scatter(x=[low,high],y=[rule['slope']*low+rule['intercept'],rule['slope']*high+rule['intercept']],name='Linear fit'))
    fig.update_layout(template='plotly_white',height=280,title=f"Calibration · R² {rule['r_squared']:.4f}",
        xaxis_title='Concentration (mM)',yaxis_title='Target / TSP area',margin=dict(l=60,r=20,t=50,b=45))
    return fig


# Single-window helper retained for scripts and noise-window checks.
def region_figure(item):
    return region_comparison(item['signal_id'],{'sample':item},{'sample':'#147d92'},['corrected'])
