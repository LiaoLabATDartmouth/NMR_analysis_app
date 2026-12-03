from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate
from flask import abort, send_file
from .analysis import SIGNALS
from .data import Study, fingerprint
from .preparation import prepare_phase, phase_settings, phase_algorithm
from .phase_quality import phase_quality, METHOD_LABELS
from .quantification import quantify
from .rule_catalog import (rule_kinds, fixed_equation_text, reconcile_rules, bind_calibration_rule, REFERENCE_LABELS)
from .review_calibration import build_review_calibration
from .targets import (PEAKS, QUANTIFIABLE, locate_peaks, measure_peak_windows,
                      area_settings, compatible_area_methods)
from .comparison import GROUPS, ordered_peaks, sample_colors, combined_range, item_status, peak_group_id
from .navigation import browse_path, folder_entries, samples_in_folder, parent_folder, update_selected_paths
from .baselines import baseline_parameters
from .exports import build_result_export
from .figures import (GRAPH_CONFIG,empty_figure,spectrum_comparison,region_figure,target_groups,
                      quality_table,concentration_table,calibration_figure)

TITLE='Liao lab 1H NMR data analysis app'
BASELINE_OPTIONS=[
    dict(label='None',value='none'),
    dict(label='Constant',value='constant'),
    dict(label='Linear',value='linear'),
    dict(label='AsLS · asymmetric least squares',value='asls'),
    dict(label='airPLS · adaptive penalized least squares',value='airpls'),
    dict(label='Joint peak + linear baseline · default',value='joint_linear'),
]
AREA_OPTIONS=[
    dict(label='Direct integration',value='integration'),
    dict(label='Lorentzian peak fit',value='fit'),
    dict(label='Transition-phase multiplet fit · default',value='transition_fit'),
]


def control(label,component):
    return html.Label([html.Span(label,className='field-label'),component],className='field')


def sample_notice(title,messages,kind='warning'):
    """Keep sample-specific problems visible outside successful-result scrollers."""
    if not messages: return ''
    return html.Div([html.Strong(title),html.Ul([
        html.Li([html.Strong(sid),html.Ul([html.Li(reason) for reason in
            (reasons if isinstance(reasons,list) else [reasons])])])
        for sid,reasons in messages.items()])],className='sample-notice '+kind,role='alert')


def valid_context(loaded,correction):
    return bool(loaded and correction and correction['load_id']==loaded['load_id'] and correction.get('samples'))


def valid_search(loaded,correction,candidates):
    return bool(valid_context(loaded,correction) and candidates and candidates['phase_id']==correction['phase_id'])


def valid_areas(candidates,areas,settings):
    return bool(candidates and areas and areas['search_id']==candidates['search_id'] and areas['settings']==settings)


def create_app(root):
    study=Study(root);app=Dash(__name__,assets_folder=str(Path(__file__).parent/'assets'),title=TITLE)
    first_batch='b02' if 'b02' in study.batches else next(iter(study.batches),None)
    first_folder=str(study.data_root/study.batches[first_batch]['batch_folder']) if first_batch else str(
        study.data_root if study.data_root.is_dir() else study.root)
    initial_samples=samples_in_folder(study,first_folder)
    sample_paths={};sample_ids_by_path={}

    def refresh_sample_paths():
        sample_paths.update({sid:study.sample_path(sid) for sid in study.experiments})
        sample_ids_by_path.update({path:sid for sid,path in sample_paths.items()})
        if len(sample_ids_by_path)!=len(sample_paths): raise ValueError('Each sample must have a distinct folder path.')

    refresh_sample_paths()

    @lru_cache(maxsize=48)
    def prepared(sid,method='reference',phase0=0.,phase1=0.,pivot=0.): return prepare_phase(study,sid,method,phase0,phase1,pivot)

    def prepared_samples(correction,sample_order):
        # JSON object key order is not the user's sample-selection order.
        return {sid:prepared(sid,**correction['settings']) for sid in sample_order
                if sid in correction['samples']} if correction else {}

    def processing_context(areas,signal):
        settings=areas['settings'];method=settings['area_method']
        result=dict(phase=areas['phase_settings'],baseline=settings['baseline'],area_method=method)
        if 'baseline_workflow' in settings: result['baseline_workflow']=settings['baseline_workflow']
        if 'peak_models_revision' in settings: result['peak_models_revision']=settings['peak_models_revision']
        if areas['phase_settings']['method']=='peak_minima': result['phase_algorithm']=phase_algorithm(areas['phase_settings'])
        if 'baseline_parameters' in settings: result['baseline_parameters']=settings['baseline_parameters']
        result['fit_parameters']=settings['fit_parameters']
        return result

    def selected_settings(method,baseline,lam,p,complex_limit=30.,real_limit=12.,
                          min_peak_residual=12.,max_phase_uncertainty=5.,
                          max_area_uncertainty=10.,max_linewidth_spacing=75.,boundary_margin=.5):
        if any(v is None for v in (complex_limit,real_limit,min_peak_residual,max_phase_uncertainty,
                                  max_area_uncertainty,max_linewidth_spacing,boundary_margin)):
            raise ValueError('Enter a value for each fit threshold.')
        return area_settings(method,baseline,baseline_parameters(baseline,lam,p),
            dict(max_complex_relative_residual=float(complex_limit)/100,
                 max_real_normalized_rmse=float(real_limit)/100,
                 min_peak_over_residual_rms=float(min_peak_residual),
                 max_phase_uncertainty_deg=float(max_phase_uncertainty),
                 max_relative_area_uncertainty=float(max_area_uncertainty)/100,
                 max_linewidth_spacing_ratio=float(max_linewidth_spacing)/100,
                 boundary_margin_fraction=float(boundary_margin)/100))

    @app.server.get("/reports/<name>")
    def report_page(name):
        routes={"raw":"automated_raw_fit/review_report.html","processed":"automated_processed_fit/review_report.html",
            "raw-integrals":"automated_raw/review_report.html","processed-integrals":"automated_processed/review_report.html",
            "phase":"phase_investigation/phase_comparison.html","ethanol":"ethanol_investigation/ethanol_recovery_report.html",
            "ethanol-followup":"other_peak_investigation/ethanol_followup_report.html",
            "ethanol-calibration":"ethanol_transition_calibration/report.html",
            "raw-transition":"automated_raw_transition_fit/review_report.html","processed-transition":"automated_processed_transition_fit/review_report.html"}
        report_names=("raw","processed","raw-integrals","processed-integrals","raw-transition","processed-transition")
        for key in report_names:
            folder=str(Path(routes[key]).parent)
            routes[key+"-results"]=folder+"/results.csv";routes[key+"-manifest"]=folder+"/run_manifest.json"
        if name not in routes: abort(404)
        path=study.root/"outputs"/"targeted_nmr"/routes[name]
        if not path.exists(): abort(404)
        if name in report_names:
            return path.read_text().replace('href="results.csv"',f'href="/reports/{name}-results"').replace(
                'href="run_manifest.json"',f'href="/reports/{name}-manifest"').replace(
                'href="../phase_investigation/phase_comparison.html"','href="/reports/phase"')
        return send_file(path)

    def number(id,value,**kw): return dcc.Input(id=id,type='number',value=value,debounce=True,step='any',**kw)
    def peak_group(name,signals):
        return html.Div([html.H3(name),dcc.Checklist(id=peak_group_id(name),options=[dict(label=PEAKS[s]['label'],value=s) for s in signals],
                         value=[s for s in signals if s in ('tsp','ethanol_ch3')])],className='peak-options')

    # One slot per supported quantitative peak. Stable controls let a card keep
    # its choices through measurement changes without creating implicit rules.
    def rule_card(slot):
        key=lambda name:f'rule-{name}-{slot}'
        return html.Div([
            html.Div([html.H3(f'Rule {slot+1}'),html.Button('Remove',id=key('remove'),className='remove-rule')],className='rule-heading'),
            control('Rule for peak',dcc.Dropdown(id=key('peak'),options=[],clearable=False)),
            control('Quantification rule',dcc.Dropdown(id=key('kind'),options=[],clearable=False)),
            control('Reference peak',dcc.Dropdown(id=key('reference'),options=[dict(label=PEAKS[s]['label'],value=s) for s in REFERENCE_LABELS],value='tsp',clearable=False)),
            control('Equation',html.Div(id=key('equation'),className='fixed-equation')),
            html.Div(control('Reference concentration (mM)',number(key('concentration'),study.settings['nmr_preparation']['final_tsp_concentration_mM'],min=.000001)),id=key('concentration-control')),
            html.Div([html.P('Reference concentration is not required for an area-ratio calibration.',className='small'),
                html.Button('Build calibration from study standards',id=key('build'),className='wide')],id=key('calibration-control'),style={'display':'none'}),
            html.Div(id=key('status'),className='small'),
        ],id=key('card'),className='quant-rule-card',style={'display':'none'})

    app.layout=html.Div([
        *[dcc.Store(id=id) for id in ('loaded-sample','correction','candidates','areas','quantification','view-range','phase-history','rule-book')],
        dcc.Store(id='folder',data=first_folder),dcc.Store(id='peak-selection',data=['tsp','ethanol_ch3']),
        dcc.Store(id='selected-sample-paths',data=[]),
        dcc.Store(id='manual-pivot-state',data=0.),
        dcc.Download(id='result-download'),
        html.Header([html.H1(TITLE),html.P('From spectrum to concentration. A guided workspace for targeted NMR analysis.')]),
        html.Div([
            html.Aside([
                html.Section([html.H2('1. Load samples'),
                    html.Div([html.Div('Browse folders',className='field-label'),html.Div(id='folder-path',className='folder-path'),
                        dcc.Input(id='folder-input',type='text',value=first_folder,debounce=True,
                                  placeholder='Absolute path to a Bruker data folder',style={'width':'100%'}),
                        html.Button('Go to path',id='open-folder',className='wide'),
                        dcc.Dropdown(id='child-folder',placeholder='Select a folder'),
                        html.Div('Open a folder containing sample/experiment/fid and acqus. Discovery checks two folder levels; raw files stay unchanged.',className='small'),
                        html.Div(id='folder-message',className='small')],className='folder-browser'),
                    control('Samples',dcc.Dropdown(id='sample',options=[dict(label=study.sample_label(sid),value=sample_paths[sid]) for sid in initial_samples],value=[],multi=True,placeholder='Select samples to compare')),
                    html.Div(html.Div('No samples selected.',className='small'),id='selected-samples',className='selected-samples'),
                    html.Div(id='sample-availability',className='small'),
                    dcc.Checklist(id='normalize-gain',options=[dict(label=html.Span(' Normalize spectra by receiver gain',title='Display only; nominal gain normalization is approximate. Concentration uses within-spectrum target/reference area ratios.'),value='gain')],value=['gain'],className='overlay-controls'),
                    html.Div('Display scaling only; concentration results are unchanged.',className='small'),
                    html.Button('Load samples',id='load-sample',className='primary wide'),
                    dcc.Loading(html.Div(id='load-message',className='step-message'),type='dot'),
                ],className='card step'),
                html.Section([html.H2('2. Phase correction'),
                    control('Phase method',dcc.Dropdown(id='phase-method',options=[
                        dict(label='Reference anchors · default',value='reference'),dict(label='TSP only · zero-order',value='tsp'),
                        dict(label='ACME · bounded entropy optimization',value='acme'),dict(label='Peak minima · zero-order',value='peak_minima'),
                        dict(label='Manual · P0 and P1',value='manual')],value='reference',clearable=False)),
                    html.Div([
                        dcc.Markdown(r'$$S_{\mathrm{new}}(x)=[R(x)+iI(x)]e^{-i\theta(x)}$$'+'\n\n'+r'$$\theta(x)=P_0+P_1(x-x_{\mathrm{pivot}})$$',mathjax=True,className='manual-phase-equations'),
                        control('Pivot (ppm)',number('phase-pivot',0)),
                        dcc.Checklist(id='pick-pivot',options=[dict(label=' Pick pivot by clicking a peak',value='pick')],value=[]),
                        control('P0 at pivot (degrees)',number('phase-zero',0,min=-360,max=360)),
                        dcc.Slider(id='phase-zero-slider',min=-360,max=360,step=.1,value=0,marks={-360:'−360°',0:'0°',360:'360°'},updatemode='drag',tooltip={'placement':'bottom'}),
                        control('P1 (degrees per ppm)',number('phase-slope',0,min=-180,max=180)),
                        dcc.Slider(id='phase-slope-slider',min=-20,max=20,step=.01,value=0,marks={-20:'−20',0:'0',20:'20'},updatemode='drag',tooltip={'placement':'bottom'}),
                        dcc.Checklist(id='manual-preview',options=[dict(label=' Live manual preview',value='preview')],value=['preview']),
                        html.Div(id='manual-preview-message',className='small'),
                    ],id='manual-phase-controls',style={'display':'none'}),
                    html.Div(id='phase-help',className='small'),html.Button('Apply phase correction',id='apply-correction',disabled=True,className='primary wide'),
                    html.Div(id='phase-warning'),
                    html.Div(id='applied-phase',className='step-message'),
                    dcc.Loading(html.Div(id='correction-message',className='step-message phase-result-scroll',
                        role='region',tabIndex=0,**{'aria-label':'Phase correction results'}),type='dot'),
                ],className='card step'),
                html.Section([html.H2('3. Find target compounds'),
                    html.Details([html.Summary('Suggested peaks'),*[peak_group(name,signals) for name,signals in GROUPS.items()]],className='peak-picker',open=True),
                    html.Button('Search targets',id='search-target',disabled=True,className='primary wide'),
                    dcc.Loading(html.Div(id='search-message',className='step-message'),type='dot'),
                ],className='card step'),
                html.Section([html.H2('4. Baseline & peak areas'),
                    control('Baseline method',dcc.Dropdown(id='baseline-method',options=BASELINE_OPTIONS,value='joint_linear',clearable=False)),
                    html.Div([control('Smoothing λ',number('baseline-lambda',1e6,min=1,max=1e12)),
                        html.Div(control('Asymmetry p',number('baseline-p',.01,min=.00001,max=.49)),id='asls-p-control')],id='smoothing-controls',style={'display':'none'}),
                    control('Peak area method',dcc.Dropdown(id='area-method',options=AREA_OPTIONS,value='transition_fit',clearable=False)),
                    html.Details([
                        html.Summary('Fit acceptance thresholds'),
                        html.Div('Every applicable threshold must pass for a fit to be accepted.',className='small'),
                        html.Div([
                            control('Maximum complex relative residual (%)',number('max-complex-residual',30,min=.1,max=100)),
                            html.Div(id='complex-fit-threshold-help',className='small'),
                        ],id='complex-fit-threshold',style={'display':'none'}),
                        html.Div([
                            control('Maximum real normalized RMSE (%)',number('max-real-residual',12,min=.1,max=100)),
                            html.Div('Lorentzian area fit: residual RMS ÷ baseline-corrected signal range. Default 12%.',className='small'),
                        ],id='real-fit-threshold',style={'display':'none'}),
                        html.Div([
                            control('Minimum peak / residual RMS',number('min-fit-peak-residual',12,min=.1,max=1000)),
                            control('Maximum phase uncertainty (degrees)',number('max-fit-phase-uncertainty',5,min=.01,max=180)),
                            control('Maximum relative area uncertainty (%)',number('max-fit-area-uncertainty',10,min=.01,max=100)),
                            control('Maximum linewidth / line spacing (%)',number('max-fit-linewidth-spacing',75,min=.1,max=200)),
                            html.Div('Complex fits only. Uncertainties are estimated standard errors; phase uses the larger of overall-phase and transition-phase uncertainty. Line spacing applies to multiplets.',className='small'),
                        ],id='complex-additional-thresholds'),
                        control('Search-boundary margin (%)',number('fit-boundary-margin',.5,min=0,max=10)),
                        html.Div('Reject fitted parameters this close to their allowed search bounds, as a percentage of each parameter range. Defaults remain unchanged.',className='small'),
                        html.Div('A configured model, optimizer convergence, identifiable parameters, and peaks inside the selected window remain required.',className='small'),
                    ],id='fit-acceptance-thresholds',className='fit-threshold-details',open=True,style={'display':'none'}),
                    control('Area ratio reference',dcc.Dropdown(id='area-ratio-reference',options=[],value=None,clearable=False,disabled=True,placeholder='Search peaks first')),
                    html.Div(id='baseline-help',className='small'),html.Button('Correct baseline & measure areas',id='apply-baseline',disabled=True,className='primary wide'),
                    dcc.Loading(html.Div(id='baseline-message',className='step-message'),type='dot'),
                ],className='card step'),
                html.Section([html.H2('5. Quantification'),
                    html.Button('Add rules',id='add-rules',disabled=True,className='wide'),
                    *[rule_card(slot) for slot in range(len(QUANTIFIABLE))],
                    dcc.Loading(html.Div(id='rule-message',className='step-message'),type='dot'),
                    html.Button('Calculate concentration',id='calculate',disabled=True,className='primary wide'),
                ],className='card step'),
                html.Section([html.H2('6. Export results'),
                    control('File format',dcc.Dropdown(id='export-format',options=[
                        dict(label='CSV (.csv)',value='csv'),dict(label='Excel (.xlsx)',value='xlsx'),
                        dict(label='TSV (.tsv)',value='tsv')],value='csv',clearable=False)),
                    html.Button('Export results',id='export-result',disabled=True,className='primary wide'),
                ],className='card step'),
            ],className='sidebar'),
            html.Main([
                html.Section([html.Div([html.H2('Spectrum'),html.Div(id='loaded-label',className='sample-legend')],className='panel-heading'),
                    dcc.Loading(dcc.Graph(id='full-spectrum',figure=empty_figure(height=640),config=GRAPH_CONFIG),type='dot'),
                    html.Div([
                        dcc.Checklist(id='overlays',options=[dict(label=' Loaded spectrum',value='loaded'),dict(label=' Phase corrected',value='phase'),dict(label=' Baseline-corrected regions',value='corrected'),dict(label=html.Span(' Local baseline fits',title='Baselines fitted within selected peak windows in step 4.'),value='baseline')],value=['loaded','phase','corrected'],inline=True,className='overlay-controls'),
                        html.Div([
                            html.Div([control('From (ppm)',number('view-low',None,placeholder='Auto')),control('To (ppm)',number('view-high',None,placeholder='Auto')),html.Button('View region',id='view-region'),html.Button('Reset view',id='reset-view'),html.Div(id='view-message',className='small')],className='view-controls'),
                            dcc.Checklist(id='full-intensity',options=[dict(label=' Show full intensity range',value='full')],value=[],className='overlay-controls'),
                        ],className='spectrum-view-row'),
                    ],className='spectrum-toolbar'),
                    html.Div(id='phase-comparison'),
                ],className='card spectrum-card'),
                html.Section([html.H2('Target compounds'),dcc.Loading(html.Div(id='target-plots',children=html.P('Select peaks and click Search targets.',className='empty-state')),type='dot')],className='card'),
                html.Section([html.H2('Concentration'),dcc.Loading(html.Div(id='quantification-message',children='Add a rule for each peak you want to quantify.',className='result'),type='dot'),
                    html.Div([dcc.Graph(id='calibration-plot',figure=empty_figure(),config=GRAPH_CONFIG),html.Div(id='calibration-recovery',className='small')],id='calibration-preview',style={'display':'none'})],className='card'),
            ]),
        ],className='workspace'),html.Footer('Liao lab · concentrations in mM'),
    ],className='app-shell')

    @app.callback(Output('folder','data'),Output('child-folder','options'),Output('child-folder','value'),
                  Output('folder-path','children'),Output('sample','options'),Output('sample','value'),
                  Output('sample-availability','children'),Output('folder-message','children'),Output('selected-samples','children'),Output('selected-sample-paths','data'),
                  Input('child-folder','value'),Input('sample','value'),Input('open-folder','n_clicks'),
                  State('folder','data'),State('selected-sample-paths','data'),State('folder-input','value'))
    def browse_folder(child,checked,_open,current,selected,entered):
        # Keep navigation, menu reset, path and samples in one atomic callback.
        # In particular, ../ is an action, never the displayed current path.
        try:
            folder=current
            if ctx.triggered_id=='open-folder':
                if not entered or not Path(entered).expanduser().is_absolute():
                    raise ValueError('Enter an absolute path to a Bruker data folder.')
                folder=entered
            if ctx.triggered_id=='child-folder' and child is not None:
                if child not in [o['value'] for o in folder_entries(study,current)]: raise ValueError('Choose a listed folder.')
                folder=parent_folder(study,current) if child=='..' else child
            path=browse_path(study,folder)
            visible=samples_in_folder(study,folder)
            refresh_sample_paths()
            kept=list(dict.fromkeys(path for path in selected or [] if path in sample_ids_by_path))
            visible_paths=[sample_paths[sid] for sid in visible]
            if ctx.triggered_id=='sample': kept=update_selected_paths(kept,visible_paths,checked)
            options=[dict(label=study.sample_label(sid),value=sample_paths[sid]) for sid in visible]
            local_checked=[path for path in kept if path in visible_paths]
            message=f'{len(visible)} samples available here.' if visible else 'No supported Bruker 1D proton samples found. Open a sample or experiment folder.'
            colors=sample_colors(kept)
            panel=[html.Div(f'Selected samples ({len(kept)})',className='field-label'),
                   html.Ul([html.Li(path,style={'color':colors[path]}) for path in kept]),
                   html.Div('Load samples will check this selection.',className='small')] if kept else html.Div('No samples selected.',className='small')
            # The menu is local to the folder. Only changes to the saved full
            # selection invalidate spectra; navigation/menu refreshes do not.
            value=no_update if local_checked==(checked or []) else local_checked
            saved=no_update if kept==(selected or []) else kept
            return str(path) if str(path)!=current else no_update,folder_entries(study,path),None,str(path),options,value,message,' '.join(study.discovery_messages[:5]),panel,saved
        except Exception as error:
            return no_update,no_update,None,no_update,no_update,no_update,no_update,str(error),no_update,no_update

    @app.callback(Output('loaded-sample','data'),Output('load-message','children'),Input('load-sample','n_clicks'),Input('selected-sample-paths','data'))
    def load_samples(click,paths):
        if ctx.triggered_id!='load-sample' or not paths: return None,'Choose samples, then click Load samples.'
        if any(path not in sample_ids_by_path for path in paths): return None,'Selected acquisition is unavailable. Open its folder and select it again.'
        ids=[sample_ids_by_path[path] for path in dict.fromkeys(paths)]
        spectra={};errors={};warnings={};excluded={}
        for sid in dict.fromkeys(ids):
            try:
                spectrum=study.load(sid,'raw',apply_reference_phase=False)
                overflow=spectrum.processing.get('adc_overflow_log') or {}
                if overflow.get('overflow_events',0)>0:
                    excluded[sid]=[f"Bruker recorded {overflow['overflow_events']} ADC overflow events. Excluded from the spectrum and analysis."]
                    continue
                spectra[sid]=spectrum
                if spectrum.warnings: warnings[sid]=list(dict.fromkeys(spectrum.warnings))
            except Exception as error: errors[sid]=str(error)
        problems=[]
        if errors: problems.append(sample_notice(f'Failed to load ({len(errors)})',errors,'error'))
        if excluded: problems.append(sample_notice(f'Excluded from spectrum ({len(excluded)})',excluded,'error'))
        if not spectra: return None,[html.Div('No usable samples loaded.'),*problems]
        bounds=combined_range(spectra.values())
        if bounds is None:
            return None,sample_notice('No usable spectra loaded',
                {sid:errors.get(sid,'Spectrum contains no nonzero acquired data.') for sid in ids},'error')
        loaded=dict(sample_ids=list(spectra),load_id=fingerprint(dict(click=click,ids=ids,sources={s:p.source_hash for s,p in spectra.items()})),
                    colors={sid:color for sid,color in sample_colors(ids).items() if sid in spectra},
                    bounds=bounds,errors=errors,warnings=warnings,excluded=excluded,
                    sample_paths={sid:sample_paths[sid] for sid in spectra})
        message=[html.Div(f'{len(spectra)} samples loaded.'),*problems]
        if warnings: message.append(sample_notice(f'Loaded with warnings ({len(warnings)})',warnings))
        return loaded,message

    @app.callback(Output('manual-phase-controls','style'),Output('phase-help','children'),Input('phase-method','value'))
    def phase_controls(method):
        descriptions={'reference':'Estimate phase from TSP and accepted ethanol references. Scores assess these same references.',
            'tsp':'One angle from TSP; first-order phase is not estimated.',
            'manual':'Drag P0 to adjust the pivot peak, then P1 to adjust a distant peak. Preview applies to all loaded samples; click Apply to use it for analysis.',
            'acme':'ACME entropy objective; water excluded. Bounded P0 ±180°, P1 ±18°/ppm.',
            'peak_minima':'Balance minima around the strongest non-water peak using one phase angle. P0 ±180°; no phase slope is estimated.'}
        return ({} if method=='manual' else {'display':'none'}),descriptions[method]

    @app.callback(Output('phase-zero','value'),Output('phase-zero-slider','value'),Output('phase-slope','value'),Output('phase-slope-slider','value'),Output('phase-slope-slider','min'),Output('phase-slope-slider','max'),Output('manual-pivot-state','data'),
                  Input('phase-zero','value'),Input('phase-zero-slider','value'),Input('phase-slope','value'),Input('phase-slope-slider','value'),Input('phase-pivot','value'),State('manual-pivot-state','data'))
    def manual_controls(p0,slider0,p1,slider1,pivot,old_pivot):
        trigger=ctx.triggered_id
        zero=slider0 if trigger=='phase-zero-slider' else p0
        slope=slider1 if trigger=='phase-slope-slider' else p1
        saved=no_update
        if trigger=='phase-pivot' and all(v is not None and np.isfinite(v) for v in (zero,slope,pivot,old_pivot)):
            # Moving the pivot changes the parameterization, not the spectrum.
            zero=(zero+slope*(pivot-old_pivot)+180)%360-180
            saved=pivot
        extent=max(20.,abs(slope)) if slope is not None and np.isfinite(slope) else 20.
        return (zero if zero!=p0 else no_update,zero if zero!=slider0 else no_update,
                slope if slope!=p1 else no_update,slope if slope!=slider1 else no_update,-extent,extent,saved)

    @app.callback(Output('phase-pivot','value'),Input('full-spectrum','clickData'),State('pick-pivot','value'),State('phase-method','value'),prevent_initial_call=True)
    def pick_pivot(clicked,pick,method):
        if method!='manual' or 'pick' not in (pick or []) or not clicked: raise PreventUpdate
        point=(clicked.get('points') or [{}])[0].get('x')
        if not isinstance(point,(int,float)) or not np.isfinite(point): raise PreventUpdate
        return round(float(point),5)

    @app.callback(Output('correction','data'),Output('correction-message','children'),Output('phase-warning','children'),Input('apply-correction','n_clicks'),Input('loaded-sample','data'),State('phase-method','value'),State('phase-zero','value'),State('phase-slope','value'),State('phase-pivot','value'))
    def correct(click,loaded,method,p0,p1,pivot):
        if not loaded or ctx.triggered_id=='loaded-sample': return None,'Click Apply phase correction.' if loaded else 'Load samples first.',''
        if ctx.triggered_id!='apply-correction': return no_update,no_update,no_update
        try: settings=phase_settings(method,p0,p1,0. if pivot is None else pivot)
        except Exception as error:
            return no_update,'No new correction applied. '+str(error),sample_notice(
                'No new correction applied',{'Phase settings':str(error)},'error')
        samples={};errors={};messages=[]
        for sid in loaded['sample_ids']:
            try:
                p=prepared(sid,**settings)
                samples[sid]=dict(preparation_id=p['preparation_id'],quality=p['quality'])
                messages.append(html.Div(sid+': '+p['phase_summary']))
                opt=p['phased'].processing['review_phase'].get('optimizer')
                if opt and opt['at_bound']: messages.append(html.Div('Optimizer reached a phase bound; inspect this result.'))
            except Exception as error: errors[sid]=str(error);messages.append(html.Div(sid+': phase not applied.'))
        warning=sample_notice(f'Phase not applied ({len(errors)})',errors,'error')
        if not samples: return no_update,[html.Div('No new correction applied.'),*messages],warning
        return dict(load_id=loaded['load_id'],phase_id=fingerprint(dict(load=loaded['load_id'],settings=settings,click=click)),settings=settings,samples=samples,errors=errors),messages,warning

    @app.callback(Output('applied-phase','children'),Input('correction','data'),Input('loaded-sample','data'))
    def applied_phase(correction,loaded):
        if not valid_context(loaded,correction): return 'No phase correction applied.'
        summary='Applied method: '+METHOD_LABELS[correction['settings']['method']]
        if correction.get('errors'): summary+=f" · {len(correction['samples'])} of {len(loaded['sample_ids'])} samples"
        return summary

    @app.callback(Output('phase-history','data'),Input('correction','data'),Input('loaded-sample','data'),State('phase-history','data'))
    def phase_history(correction,loaded,history):
        if not loaded: return None
        if not history or history['load_id']!=loaded['load_id']:
            history=dict(load_id=loaded['load_id'],entries=[])
        if valid_context(loaded,correction):
            if not history['entries']:
                history['entries']=[dict(sample_id=s,settings=dict(method='manual',phase0=0.,phase1=0.),
                    label='Before correction',quality=phase_quality(study.load(s,'raw',apply_reference_phase=False))) for s in loaded['sample_ids']]
            for sid in loaded['sample_ids']:
                if sid not in correction['samples']: continue
                info=correction['samples'][sid]
                entry=dict(sample_id=sid,settings=correction['settings'],quality=info['quality'])
                history['entries']=[e for e in history['entries'] if not (e['sample_id']==sid and e['settings']==entry['settings'] and not e.get('label'))]+[entry]
        return history

    @app.callback(Output('peak-selection','data'),*[Input(peak_group_id(group),'value') for group in GROUPS])
    def selected_peaks(*groups): return ordered_peaks([p for g in groups for p in (g or [])])

    @app.callback(Output('search-target','children'),Input('peak-selection','data'))
    def search_label(selected): return 'Search target' if len(selected or [])==1 else 'Search targets'

    @app.callback(Output('candidates','data'),Output('search-message','children'),
                  Input('search-target','n_clicks'),Input('loaded-sample','data'),Input('correction','data'),Input('peak-selection','data'))
    def candidates(click,loaded,correction,selected):
        if ctx.triggered_id!='search-target' or not valid_context(loaded,correction): return None,'Apply phase correction, then search.'
        if not selected: return None,'Select at least one peak.'
        samples={};errors=dict(correction['errors'])
        for sid,p in prepared_samples(correction,loaded['sample_ids']).items():
            try: samples[sid]=locate_peaks(p,ordered_peaks(selected),study.samples[sid]['sample_type']=='calibration_standard')
            except Exception as error: errors[sid]=str(error)
        message=f'{len(selected)} peak windows per sample.'+(' DSS windows are diagnostic; identity is unconfirmed.' if any(s.startswith('dss') for s in selected) else '')
        if any(s.startswith('tsp_ch2_') for s in selected):
            message+=' TSP CH₂: model config unavailable; use the 0 ppm signal as the reference.'
        if errors: message+=' Unavailable samples: '+str(errors)
        return dict(phase_id=correction['phase_id'],search_id=fingerprint(dict(phase=correction['phase_id'],selected=selected,click=click)),selected=selected,samples=samples,errors=errors),message

    @app.callback(Output('area-ratio-reference','options'),Output('area-ratio-reference','value'),Output('area-ratio-reference','disabled'),
                  Input('candidates','data'),State('area-ratio-reference','value'))
    def area_ratio_references(candidates,current):
        detected=ordered_peaks({item['signal_id'] for rows in (candidates or {}).get('samples',{}).values()
                                for item in rows if item.get('detected')})
        options=[dict(label=PEAKS[signal]['label'],value=signal) for signal in detected]
        chosen=current if current in detected else ('tsp' if 'tsp' in detected else next(iter(detected),None))
        return options,chosen,not bool(options)

    @app.callback(Output('area-method','options'),Output('area-method','value'),Output('baseline-help','children'),Output('complex-fit-threshold','style'),Output('real-fit-threshold','style'),Output('complex-fit-threshold-help','children'),Output('fit-acceptance-thresholds','style'),Output('complex-additional-thresholds','style'),Input('baseline-method','value'),Input('area-method','value'))
    def area_options(baseline,current):
        supported=set(compatible_area_methods(baseline))
        options=[option for option in AREA_OPTIONS if option['value'] in supported]
        method=current if current in supported else 'integration'
        message='The selected baseline is estimated first and stays fixed during area measurement. '
        if baseline=='joint_linear':
            message+='Uses the configured peak model to estimate a linear background, then holds it fixed. '
        if baseline in ('asls','airpls'):
            message+='Available area methods use the corrected real signal; complex fitting is unavailable with this baseline. '
        if method=='transition_fit':
            message+='Transition-phase multiplet fitting uses the selected peak model and fixed real and imaginary backgrounds.'
        elif method=='fit':
            message+='Lorentzian fitting retains the phase from step 2 and fits only the peak above that baseline.'
        else:
            message+='Direct integration retains the phase from step 2. No area-fit residual threshold.'
        scope=('Joint baseline + transition-phase area fit' if baseline=='joint_linear' and method=='transition_fit'
               else 'Joint baseline fit' if baseline=='joint_linear' else 'Transition-phase area fit')
        complex_help=f'{scope}: complex residual norm ÷ fitted peak norm. Default 30%.'
        if baseline=='joint_linear' or method in ('transition_fit','fit'):
            message+=' Changing an acceptance threshold requires recalculation.'
        complex_fit=baseline=='joint_linear' or method=='transition_fit'
        return options,method,message,({} if complex_fit else {'display':'none'}),({} if method=='fit' else {'display':'none'}),complex_help,({} if complex_fit or method=='fit' else {'display':'none'}),({} if complex_fit else {'display':'none'})

    @app.callback(Output('smoothing-controls','style'),Output('asls-p-control','style'),Input('baseline-method','value'))
    def smoothing_controls(baseline): return ({} if baseline in ('asls','airpls') else {'display':'none'}),({} if baseline=='asls' else {'display':'none'})

    @app.callback(Output('areas','data'),Output('baseline-message','children'),Input('apply-baseline','n_clicks'),Input('loaded-sample','data'),Input('correction','data'),Input('candidates','data'),Input('area-method','value'),Input('baseline-method','value'),Input('baseline-lambda','value'),Input('baseline-p','value'),Input('peak-selection','data'),Input('max-complex-residual','value'),Input('max-real-residual','value'),Input('min-fit-peak-residual','value'),Input('max-fit-phase-uncertainty','value'),Input('max-fit-area-uncertainty','value'),Input('max-fit-linewidth-spacing','value'),Input('fit-boundary-margin','value'))
    def apply_baseline(click,loaded,correction,candidates,method,baseline,lam,p,selected,complex_limit,real_limit,min_peak_residual,max_phase_uncertainty,max_area_uncertainty,max_linewidth_spacing,boundary_margin):
        if ctx.triggered_id!='apply-baseline' or not valid_search(loaded,correction,candidates): return None,'Search peaks, then measure areas.'
        if candidates['selected']!=selected: return None,'Search the current peak selection first.'
        try: settings=selected_settings(method,baseline,lam,p,complex_limit,real_limit,min_peak_residual,max_phase_uncertainty,max_area_uncertainty,max_linewidth_spacing,boundary_margin)
        except Exception as error: return None,str(error)
        samples={};errors=dict(candidates['errors'])
        for sid in loaded['sample_ids']:
            if sid not in candidates['samples']: continue
            found=candidates['samples'][sid]
            try: samples[sid]=measure_peak_windows(prepared(sid,**correction['settings']),found,method,baseline,settings.get('baseline_parameters'),settings['fit_parameters'])
            except Exception as error: errors[sid]=str(error)
        return dict(search_id=candidates['search_id'],area_id=fingerprint(dict(search=candidates['search_id'],settings=settings,click=click)),settings=settings,
                    phase_settings=correction['settings'],samples=samples,errors=errors,selected=selected), 'Baseline overlays and areas updated. Failed measurements remain withheld.'+(' '+str(errors) if errors else '')

    @app.callback(Output('overlays','value'),Input('areas','data'),State('overlays','value'))
    def reveal_baseline(areas,current):
        return list(dict.fromkeys((current or [])+['corrected','baseline'])) if areas else no_update

    @app.callback(Output('view-range','data'),Output('view-message','children'),Output('view-low','value'),Output('view-high','value'),Input('view-region','n_clicks'),Input('reset-view','n_clicks'),Input('loaded-sample','data'),State('view-low','value'),State('view-high','value'))
    def view_region(view,reset,loaded,low,high):
        if not loaded: return None,'',None,None
        if ctx.triggered_id!='view-region': low,high=loaded['bounds']
        if low is None or high is None or not np.isfinite([low,high]).all() or low==high: return no_update,'Enter two different ppm values.',no_update,no_update
        low,high=sorted([low,high]);revision=f'{ctx.triggered_id}:{view}:{reset}'
        return dict(load_id=loaded['load_id'],bounds=[low,high],revision=revision),('Auto range' if ctx.triggered_id!='view-region' else ''),low,high

    @app.callback(Output('full-spectrum','figure'),Output('target-plots','children'),Output('loaded-label','children'),Output('phase-comparison','children'),Output('manual-preview-message','children'),
                  Input('loaded-sample','data'),Input('correction','data'),Input('candidates','data'),Input('areas','data'),Input('overlays','value'),Input('view-range','data'),Input('phase-history','data'),Input('full-intensity','value'),Input('phase-method','value'),Input('phase-zero','value'),Input('phase-slope','value'),Input('phase-pivot','value'),Input('manual-preview','value'),Input('normalize-gain','value'),Input('area-ratio-reference','value'))
    def plots(loaded,correction,candidates,areas,overlays,view,history,full_intensity,method,p0,p1,pivot,preview,normalize_gain,ratio_reference):
        placeholder=html.P('Select peaks and click Search targets.',className='empty-state')
        if not loaded: return empty_figure(height=640),placeholder,'No samples loaded','','Load samples to preview manual phase.'
        originals={s:study.load(s,'raw',apply_reference_phase=False) for s in loaded['sample_ids']}
        ps=prepared_samples(correction,loaded['sample_ids']) if valid_context(loaded,correction) else {}
        found=valid_search(loaded,correction,candidates)
        measured=found and areas and areas['search_id']==candidates['search_id']
        # Include unavailable samples in their original position too.
        stored_items=(areas if measured else candidates)['samples'] if found else {}
        items={sid:stored_items.get(sid,[]) for sid in loaded['sample_ids']} if found else {}
        bounds=view['bounds'] if view and view['load_id']==loaded['load_id'] else loaded['bounds']
        normalize='gain' in (normalize_gain or [])
        gains={sid:study.experiments[sid].get('receiver_gain') for sid in loaded['sample_ids']} if normalize else None
        revision=loaded['load_id']+str(view.get('revision') if view else None)+str(bool(full_intensity))+str(normalize)
        manual=None;preview_message=''
        if method=='manual' and 'preview' in (preview or []):
            try:
                manual=phase_settings('manual',p0,p1,pivot)
                preview_message='Dashed line: manual preview. Analysis still uses the applied method.'
                if valid_context(loaded,correction) and correction['settings']==manual and len(correction['samples'])==len(originals):
                    manual=None;preview_message='These manual settings are applied.'
            except (TypeError,ValueError) as error: preview_message='Preview unavailable: '+str(error)
        phase_errors=correction.get('errors',{}) if correction and correction['load_id']==loaded['load_id'] else {}
        legend=[html.Span(s+(' · phase not applied' if s in phase_errors else ''),
            style={'color':loaded['colors'][s]},className='sample-chip'+(' sample-chip-warning' if s in phase_errors else ''),
            title=phase_errors.get(s,'')) for s in loaded['sample_ids']]
        try:
            fig=spectrum_comparison(originals,ps,items,loaded['colors'],overlays or [],bounds,revision,bool(full_intensity),manual_preview=manual,receiver_gains=gains)
            targets=target_groups(items,candidates['selected'],loaded['colors'],overlays or [],receiver_gains=gains,ratio_reference=ratio_reference) if found else placeholder
        except ValueError as error:
            fig=empty_figure(str(error),height=640)
            targets=html.P(str(error),className='empty-state')
        return fig,targets,legend,quality_table(history,loaded),preview_message

    rule_outputs=[Output('rule-book','data'),Output('rule-message','children'),Output('add-rules','disabled')]
    rule_inputs=[Input('areas','data'),Input('candidates','data'),Input('add-rules','n_clicks')]
    for slot in range(len(QUANTIFIABLE)):
        rule_outputs += [Output(f'rule-{name}-{slot}',prop) for name,prop in (
            ('card','style'),('peak','options'),('peak','value'),('kind','options'),('kind','value'),
            ('reference','value'),('concentration','value'),('equation','children'),
            ('concentration-control','style'),('calibration-control','style'),('build','disabled'),('status','children'))]
        rule_inputs += [Input(f'rule-{name}-{slot}',prop) for name,prop in (
            ('peak','value'),('kind','value'),('reference','value'),('concentration','value'),('build','n_clicks'),('remove','n_clicks'))]

    @app.callback(*rule_outputs,*rule_inputs,State('rule-book','data'),State('loaded-sample','data'))
    def make_rule(areas,candidates,_add,*values):
        old=values[-2] or {}; loaded=values[-1] or {}; controls=values[:-2]; trigger=ctx.triggered_id
        configs=[dict(c) for c in old.get('configs',[])]
        sample_ids=set(loaded.get('sample_ids',[])) | set((candidates or {}).get('samples',{})) | set((areas or {}).get('samples',{}))
        default_reference=study.reference_concentration_for(sample_ids)
        for config in configs:
            if sample_ids and config.get('reference_source')=='study_settings' and config['kind']=='equation':
                config['reference_mM']=default_reference
        saved=dict(old.get('saved',{})); active=old.get('active'); message=''
        available=[s for s in (candidates or {}).get('selected',[]) if s in QUANTIFIABLE]
        taken={c['signal_id'] for c in configs}
        remaining=[s for s in ordered_peaks(available) if s not in taken]
        if trigger=='add-rules' and remaining:
            slot=next(i for i in range(len(QUANTIFIABLE)) if i not in {c['slot'] for c in configs})
            signal=remaining[0]; kind=rule_kinds(signal)[0]
            configs.append(dict(slot=slot,signal_id=signal,kind=kind,reference_signal_id='tsp',
                reference_mM=default_reference if kind=='equation' else None,reference_source='study_settings'))
            active=signal
        elif isinstance(trigger,str) and trigger.startswith('rule-'):
            _,field,slot_text=trigger.split('-'); slot=int(slot_text)
            config=next((c for c in configs if c['slot']==slot),None)
            if config:
                signal=config['signal_id']; active=signal
                peak,kind,ref,concentration,build,remove=controls[slot*6:slot*6+6]
                if field=='remove':
                    configs.remove(config); saved.pop(signal,None)
                elif field=='peak' and peak in available and peak not in {c['signal_id'] for c in configs if c is not config}:
                    saved.pop(signal,None); config['signal_id']=peak; active=peak
                    if config['kind'] not in rule_kinds(peak): config['kind']=rule_kinds(peak)[0]
                    config['reference_mM']=default_reference if config['kind']=='equation' else None
                    config['reference_source']='study_settings'
                elif field=='kind' and kind in rule_kinds(signal):
                    config['kind']=kind
                    config['reference_mM']=default_reference if kind=='equation' else None
                    config['reference_source']='study_settings'
                elif field=='reference' and ref in REFERENCE_LABELS:
                    config['reference_signal_id']=ref
                elif field=='concentration' and config['kind']=='equation':
                    config['reference_mM']=concentration
                    config['reference_source']='user'
                elif field=='build' and config['kind']=='calibration' and areas and signal in areas['selected']:
                    try:
                        context=processing_context(areas,signal)
                        rule,audit=build_review_calibration(study,signal,context)
                        if not audit: raise ValueError('Fewer than three distinct standards are configured. Open a standards folder with metadata.csv columns acquisition_path, standard_analyte, and standard_concentration_mM (final NMR-tube concentration). At least three distinct concentrations are required.')
                        if not rule: raise ValueError('Fewer than three distinct standards passed the measurement checks.')
                        saved[signal]=bind_calibration_rule(rule,config,context)
                        message=f"{sum(r['included'] for r in audit)}/{len(audit)} standards included for {PEAKS[signal]['label']}. Inspect the curve and recovery."
                    except Exception as error:
                        saved.pop(signal,None); message='Calibration unavailable: '+str(error)
        active_configs=[c for c in configs if areas and c['signal_id'] in areas['selected'] and c['signal_id'] in available]
        if areas:
            context=processing_context(areas,None)
            reconciled=reconcile_rules(active_configs,context,saved)
        else: reconciled=dict(rules={},pending={})
        book=dict(configs=configs,saved=saved,rules=reconciled['rules'],pending=reconciled['pending'],
                  area_id=areas['area_id'] if areas else None,active=active)
        if not message:
            message=('No rules added.' if not configs else 'Each rule applies only to its selected peak.')
        remaining=[s for s in available if s not in {c['signal_id'] for c in configs}]
        results=[book,message,not bool(remaining)]
        for slot in range(len(QUANTIFIABLE)):
            config=next((c for c in configs if c['slot']==slot),None)
            if not config:
                results += [{'display':'none'},[],None,[],None,'tsp',None,'',{}, {'display':'none'},True,'']
                continue
            signal=config['signal_id']; kind=config['kind']; ref=config['reference_signal_id']
            options=[s for s in ordered_peaks(set(available+[signal])) if s==signal or s not in {c['signal_id'] for c in configs}]
            kinds=[dict(label='Mathematical equation' if k=='equation' else 'Calibration curve',value=k) for k in rule_kinds(signal)]
            rule=book['rules'].get(signal)
            if kind=='equation': equation=fixed_equation_text(signal,ref)
            elif rule:
                equation=f"Concentration (mM) = (area / reference area − {rule['intercept']:.6g}) / {rule['slope']:.6g}"
            else: equation='Concentration (mM) = (area / reference area − intercept) / slope'
            status=book['pending'].get(signal,'Ready.' if rule else 'Complete step 4 for this peak.')
            if signal not in available: status='Search this peak in step 3 to use its rule.'
            if ref!='tsp': status+=' TSP-d₄, TSP and DSS share the observed 0 ppm peak; select the reagent actually used.'
            results += [{},[dict(label=PEAKS[s]['label'],value=s) for s in options],signal,kinds,kind,ref,
                config.get('reference_mM'),equation,{} if kind=='equation' else {'display':'none'},
                {} if kind=='calibration' else {'display':'none'},not bool(areas and signal in available and signal in areas['selected']),status]
        return results

    @app.callback(Output('calibration-plot','figure'),Output('calibration-recovery','children'),Output('calibration-preview','style'),Input('rule-book','data'))
    def calibration_preview(book):
        rule=(book or {}).get('rules',{}).get((book or {}).get('active'))
        if not rule or rule['kind']!='calibration': return empty_figure(),'',{'display':'none'}
        recovery='; '.join(f"{p['concentration_mM']:g} mM → {p['recovery_percent']:.1f}%" for p in rule['points'] if p['recovery_percent'] is not None)
        return calibration_figure(rule),f"Slope {rule['slope']:.5g}; intercept {rule['intercept']:.5g}. Back-calculated recovery: "+recovery,{}

    @app.callback(Output('quantification','data'),Output('quantification-message','children'),Input('calculate','n_clicks'),Input('areas','data'),Input('rule-book','data'),Input('loaded-sample','data'),Input('correction','data'),Input('candidates','data'),Input('peak-selection','data'),Input('area-method','value'),Input('baseline-method','value'),Input('baseline-lambda','value'),Input('baseline-p','value'),Input('max-complex-residual','value'),Input('max-real-residual','value'),Input('min-fit-peak-residual','value'),Input('max-fit-phase-uncertainty','value'),Input('max-fit-area-uncertainty','value'),Input('max-fit-linewidth-spacing','value'),Input('fit-boundary-margin','value'))
    def calculate(click,areas,book,loaded,correction,candidates,selected,method,baseline,lam,p,complex_limit,real_limit,min_peak_residual,max_phase_uncertainty,max_area_uncertainty,max_linewidth_spacing,boundary_margin):
        if ctx.triggered_id!='calculate': return None,'Add rules, then click Calculate concentration.'
        try:
            settings=selected_settings(method,baseline,lam,p,complex_limit,real_limit,min_peak_residual,max_phase_uncertainty,max_area_uncertainty,max_linewidth_spacing,boundary_margin)
            if not valid_search(loaded,correction,candidates) or candidates['selected']!=selected: raise ValueError('Load, phase, and search the current samples first.')
            if not valid_areas(candidates,areas,settings) or not book or book['area_id']!=areas['area_id']: raise ValueError('Apply the current baseline settings in step 4 first.')
            rows=[]
            configured={c['signal_id']:c for c in book.get('configs',[])}
            for signal in ordered_peaks(selected):
                if signal not in QUANTIFIABLE or signal not in configured: continue
                for sid in loaded['sample_ids']:
                    config=configured[signal]
                    row=dict(sample_id=sid,signal_id=signal,tube_mM=None,status='',reason='',
                        reference_signal_id=config['reference_signal_id'],reference_mM=config.get('reference_mM'))
                    item=next((i for i in areas['samples'].get(sid,[]) if i['signal_id']==signal),None)
                    try:
                        if not item: raise ValueError(areas['errors'].get(sid,'Measurement unavailable.'))
                        if not item.get('measurement'): raise ValueError(item_status(item) or 'Measurement unavailable.')
                        rule=book['rules'].get(signal)
                        if not rule: raise ValueError(book.get('pending',{}).get(signal,'Complete the rule for this peak.'))
                        ref=rule.get('reference_mM')
                        q=quantify(item['measurement'],rule,ref,study.samples[sid],study.settings)
                        applied=item['measurement']['processing']['review_phase']
                        row.update(q,status='Calculated',concentration_basis=rule['concentration_basis'],
                                   phase_applied_P0_deg=applied['applied_phase0'],phase_applied_P1_deg_per_ppm=applied['applied_phase1'],phase_pivot_ppm=applied['pivot_ppm'])
                    except Exception as error:
                        row.update(status=(item_status(item) if item else 'Processing unavailable') or 'Not calculated',reason=str(error))
                        if item and item.get('measurement'): row['flags']=item['measurement']['flags']
                    rows.append(row)
            if not rows: raise ValueError('Add a rule for a selected ethanol or ammonium peak.')
            return dict(area_id=areas['area_id'],phase_id=correction['phase_id'],rows=rows,processing=settings,phase=areas['phase_settings']),concentration_table(rows,loaded['colors'])
        except Exception as error: return None,str(error)

    @app.callback(Output('apply-correction','disabled'),Output('search-target','disabled'),Output('apply-baseline','disabled'),Output('calculate','disabled'),Output('export-result','disabled'),
        Input('loaded-sample','data'),Input('correction','data'),Input('candidates','data'),Input('peak-selection','data'),Input('areas','data'),Input('rule-book','data'),Input('quantification','data'),Input('area-method','value'),Input('baseline-method','value'),Input('baseline-lambda','value'),Input('baseline-p','value'),Input('max-complex-residual','value'),Input('max-real-residual','value'),Input('min-fit-peak-residual','value'),Input('max-fit-phase-uncertainty','value'),Input('max-fit-area-uncertainty','value'),Input('max-fit-linewidth-spacing','value'),Input('fit-boundary-margin','value'))
    def buttons(loaded,correction,candidates,selected,areas,book,q,method,baseline,lam,p,complex_limit,real_limit,min_peak_residual,max_phase_uncertainty,max_area_uncertainty,max_linewidth_spacing,boundary_margin):
        found=valid_search(loaded,correction,candidates) and candidates['selected']==selected
        try: measured=found and valid_areas(candidates,areas,selected_settings(method,baseline,lam,p,complex_limit,real_limit,min_peak_residual,max_phase_uncertainty,max_area_uncertainty,max_linewidth_spacing,boundary_margin))
        except Exception: measured=False
        ready=measured and book and book['area_id']==areas['area_id'] and bool(book['rules'])
        current_result=ready and q and q.get('phase_id')==correction['phase_id'] and q['area_id']==areas['area_id']
        return not bool(loaded),not valid_context(loaded,correction),not found,not ready,not bool(current_result)

    @app.callback(Output('result-download','data'),Input('export-result','n_clicks'),State('quantification','data'),State('loaded-sample','data'),State('correction','data'),State('candidates','data'),State('areas','data'),State('export-format','value'),prevent_initial_call=True)
    def export_result(click,q,loaded,correction,candidates,areas,file_format):
        if (not q or not valid_search(loaded,correction,candidates) or not areas or
            areas['search_id']!=candidates['search_id'] or q['area_id']!=areas['area_id'] or
            q.get('phase_id')!=correction['phase_id']): raise PreventUpdate
        payload,filename,mime=build_result_export(q,file_format)
        return dcc.send_bytes(payload,filename,type=mime)

    return app
