import numpy as np
import pytest
from scipy.integrate import trapezoid
from nmr_app.data import Spectrum
from nmr_app.phasing import complex_lineshape, complex_anchor
from nmr_app.phase_quality import phase_quality
from nmr_app.automatic_phase import automatic_phase
from nmr_app.baselines import smooth_baseline, BaselineError
from nmr_app.comparison import useful_range, display_intensity_range


def test_phase_metric_recovers_known_error_without_changing_windows():
    x=np.linspace(-.1,.1,2000);y=complex_lineshape(x,0,1.5,0,700,(1,))*np.exp(1j*np.deg2rad(35))
    a=dict(name='tsp',**complex_anchor(x,y,(-.08,.08),700))
    sp=Spectrum('test',x,y,700,'synthetic','test',processing={'phase_evidence':{'anchors':[a]}})
    before=phase_quality(sp);after=phase_quality(sp,35,0);wrong=phase_quality(sp,215,0)
    assert before['reference_phase_error_deg']==pytest.approx(35,abs=.02)
    assert after['reference_phase_error_deg']<.02
    assert wrong['reference_phase_error_deg']>179
    assert wrong['negative_area_percent']>90
    assert before['comparison_id']==after['comparison_id']
    assert before['windows'][0]['window']==after['windows'][0]['window']
    assert 'One window' in after['coverage']
    # Correct imaginary dispersion is substantial and must NOT be scored as error.
    assert np.linalg.norm((y*np.exp(-1j*np.deg2rad(35))).imag)>.9*np.linalg.norm(y.real)
    empty=Spectrum('none',x,y,700,'synthetic','none',processing={})
    assert phase_quality(empty)['reference_phase_error_deg'] is None


def test_bounded_automatic_phase_and_noise_rejection():
    x=np.linspace(-.2,10,10000)
    good=complex_lineshape(x,0,1.8,0,700,(1,))+complex_lineshape(x,1.17,2,7,700,(1,2,1))*.3
    sp=Spectrum('test',x,good*np.exp(1j*np.deg2rad(30+3*x)),700,'synthetic','auto')
    p0,p1,info=automatic_phase(sp,'acme')
    assert info['converged'] and abs(p0)<=180 and abs(p1)<=18
    assert abs(p0-30)<5 and abs((p0+1.17*p1)-(30+1.17*3))<10
    a,b,info=automatic_phase(sp,'peak_minima')
    assert info['converged'] and abs(a-30)<5 and b==0
    assert info['phase1_bounds']==[0,0] and info['estimated_parameters']==['P0']
    # Moving a single isolated reference must not manufacture a global slope.
    one=complex_lineshape(x,3.7,1.8,0,700,(1,))*np.exp(1j*np.deg2rad(35))
    a,b,info=automatic_phase(Spectrum('single',x,one,700,'synthetic','single'),'peak_minima')
    assert abs(a-35)<5 and b==0 and abs(info['selected_peak_ppm']-3.7)<.01
    rng=np.random.default_rng(5);noise=Spectrum('noise',x,rng.normal(size=len(x))+1j*rng.normal(size=len(x)),700,'synthetic','noise')
    with pytest.raises(ValueError,match='resolved signal'): automatic_phase(noise,'acme')


def test_smoothing_baselines_recover_known_area_and_scale_invariance():
    x=np.linspace(0,1,1000);base=.15+.12*x
    peak=np.exp(-((x-.5)/.015)**2);y=base+peak
    for method in ('asls','airpls'):
        fitted=smooth_baseline(x,y,method)
        assert np.sqrt(np.mean((fitted-base)**2))<.005
        assert trapezoid(y-fitted,x=x)==pytest.approx(trapezoid(peak,x=x),rel=.04)
        assert np.allclose(smooth_baseline(x,y*1e7,method),fitted*1e7,rtol=1e-6,atol=.01)
    with pytest.raises(BaselineError): smooth_baseline(x,y,'asls',{'lam':-1})

def test_auto_display_keeps_distant_and_negative_peaks_with_dominant_water():
    x=np.linspace(-2,12,20000);rng=np.random.default_rng(25)
    y=10*np.exp(-((x-1.2)/.02)**2)-4*np.exp(-((x-7)/.02)**2)
    y+=1e5*np.exp(-((x-4.76)/.02)**2)+rng.normal(0,.001,len(x))
    original=y.copy();traces=[(x,y)]
    sp=Spectrum('test',x,y.astype(complex),700,'synthetic','test')
    lo,hi=useful_range(sp)
    assert 0<lo<1.2<4.76<7<hi<8
    limits,clipped=display_intensity_range(traces,[lo,hi])
    assert clipped and limits[0]<-4 and 10<limits[1]<12
    full,clipped=display_intensity_range(traces,[lo,hi],full=True)
    assert not clipped and full[1]>1e5
    water,clipped=display_intensity_range(traces,[4.5,5.])
    assert not clipped and water[1]>1e5  # manual water view is not clipped
    noise=rng.normal(0,.001,len(x));noise+=(1e5*np.exp(-((x-4.76)/.02)**2))
    assert not display_intensity_range([(x,noise)],[-2,12])[1]
    assert np.array_equal(y,original)
