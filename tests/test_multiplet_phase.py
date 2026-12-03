import numpy as np
import pytest
from nmr_app.multiplet_phase import fit_multiplet_phase, phased_multiplet_lineshape


@pytest.mark.parametrize('weights,increment,phase', [((1,2,1),30,71),((1,3,3,1),-30,-153),((1,2,1),0,169)])
def test_known_area_with_transition_phases_and_complex_baseline(weights,increment,phase):
    x=np.linspace(1.10,1.24,801);rng=np.random.default_rng(419)
    a=2.5
    y=a*np.exp(1j*np.deg2rad(phase))*phased_multiplet_lineshape(x,1.171,1.5,7.02,700,weights,increment)
    y+=(2+3j)+(18-7j)*(x-1.171)
    y+=rng.normal(0,.15,len(x))+1j*rng.normal(0,.15,len(x))
    f=fit_multiplet_phase(x,y,(1.11,1.23),700,weights,center_guess_ppm=1.171)
    assert f['accepted'],f['reasons']
    assert f['area']==pytest.approx(a,rel=.002)
    assert f['phase_increment_deg']==pytest.approx(increment,abs=.1)
    assert f['j_hz']==pytest.approx(7.02,abs=.01)
    assert f['relative_area_se_conditional']<.01


def test_noise_is_rejected_not_quantified():
    x=np.linspace(1.11,1.23,401);rng=np.random.default_rng(12)
    f=fit_multiplet_phase(x,rng.normal(size=len(x))+1j*rng.normal(size=len(x)),(1.11,1.23),700)
    assert not f['accepted']
    assert f['reasons']


def test_unresolved_multiplet_rejected():
    x=np.linspace(1.08,1.26,801)
    y=phased_multiplet_lineshape(x,1.171,15,7,700,(1,2,1),30)
    f=fit_multiplet_phase(x,y,(1.08,1.26),700,center_guess_ppm=1.171)
    assert not f['accepted']
    assert 'multiplet_not_sufficiently_resolved' in f['reasons']


def test_singlet_and_scale_invariance():
    x=np.linspace(-.06,.06,401)
    y=.3573*np.exp(1j*.6)*phased_multiplet_lineshape(x,0,1.5,0,700,(1,),0)+.4-1j*.3
    a=fit_multiplet_phase(x,y,(-.04,.04),700,(1,),center_guess_ppm=0)
    b=fit_multiplet_phase(x,y*1e8,(-.04,.04),700,(1,),center_guess_ppm=0)
    assert a['accepted'] and b['accepted']
    assert a['area']==pytest.approx(.3573,rel=1e-7)
    assert b['area']/a['area']==pytest.approx(1e8,rel=1e-7)
    assert a['effective_evolution_ms'] is None


def test_independent_time_domain_fid_recovers_transition_area():
    # Generate a time-domain FID and Fourier transform it independently of the
    # fitted lineshape function. The first point is half weighted for one-sided
    # quadrature. Long acquisition makes truncation negligible here.
    frequency=700.;center=1.171;area=3.21;phase=-1.1;increment=np.deg2rad(28)
    points=65536;sw_hz=10000.;dt=1/sw_hz;t=np.arange(points)*dt
    offsets=np.array([-1.,0.,1.]);weights=np.array([.25,.5,.25])
    fid=area*np.exp(-np.pi*1.4*t)*np.exp(1j*phase)*sum(w*np.exp(1j*(2*np.pi*o*7.03*t+o*increment)) for o,w in zip(offsets,weights))
    fid[0]*=.5
    y=np.fft.fftshift(np.fft.fft(fid))*dt*2*frequency
    x=center+np.fft.fftshift(np.fft.fftfreq(points,dt))/frequency
    fit=fit_multiplet_phase(x,y,(center-.05,center+.05),frequency,center_guess_ppm=center)
    assert fit['accepted'],fit['reasons']
    assert fit['area']==pytest.approx(area,rel=.001)
    assert fit['phase_increment_deg']==pytest.approx(28,abs=.1)
    assert fit['j_hz']==pytest.approx(7.03,abs=.01)
