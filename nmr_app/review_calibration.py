"""Build calibration standards with the same explicit processing as the sample."""
from .data import finite_number
from .preparation import prepare_phase
from .targets import locate_peaks, measure_peak_windows
from .quantification import area_response, calibration_rule
from .fixed_baseline import BASELINE_WORKFLOW
from .peak_models import PEAK_MODELS_REVISION, normalize_fit_parameters


def build_review_calibration(study, signal_id, processing):
    processing=dict(processing)
    if processing.get('baseline_workflow',BASELINE_WORKFLOW)!=BASELINE_WORKFLOW:
        raise ValueError('Calibration baseline workflow is outdated; rebuild with current settings.')
    processing['baseline_workflow']=BASELINE_WORKFLOW
    if processing.get('peak_models_revision',PEAK_MODELS_REVISION)!=PEAK_MODELS_REVISION:
        raise ValueError('Calibration peak models have changed; rebuild with current models.')
    processing['peak_models_revision']=PEAK_MODELS_REVISION
    processing['fit_parameters']=normalize_fit_parameters(processing.get('fit_parameters'))
    analyte='ammonium' if signal_id.startswith('ammonium') else 'ethanol'
    phase=processing['phase'];method=processing['area_method'];baseline=processing['baseline']
    points=[];audit=[]
    for sid,sample in study.samples.items():
        if study.batch_for(sid)['standard_analyte']!=analyte: continue
        row=dict(sample_id=sid,concentration_mM=finite_number(sample['standard_concentration_mM']),
                 response=None,included=False,reason='')
        try:
            prepared=prepare_phase(study,sid,**phase)
            found=locate_peaks(prepared,[signal_id],calibration_standard=True)
            if not found[0]['detected'] or found[0]['candidate']['status']!='likely':
                raise ValueError('Multiplet pattern does not meet calibration criteria.')
            item=measure_peak_windows(prepared,found,method,baseline,processing.get('baseline_parameters'),processing['fit_parameters'])[0]
            if not item.get('measurement'): raise ValueError(item['notice'])
            m=item['measurement'];_,_,row['response']=area_response(m,method)
            if method!='transition_fit' and any(f in m['flags'] for f in
                ('negative_lobes_or_baseline','tsp_negative_lobes_or_baseline','signal_at_window_edge','tsp_signal_at_window_edge')):
                raise ValueError('Phase, baseline or window needs review.')
            row['measurement_id']=m['measurement_id'];row['included']=True
            points.append({k:row[k] for k in ('sample_id','concentration_mM','response','measurement_id')})
        except Exception as error: row['reason']=str(error)
        audit.append(row)
    try:
        rule=calibration_rule(points,signal_id,method,'Study standards with matching processing')
        rule['processing_context']=processing
    except ValueError: rule=None
    return rule,audit
