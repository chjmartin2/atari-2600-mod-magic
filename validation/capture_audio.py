"""Capture timing helpers: normalized correlations and explicit reference tests.

Never identify a loop from the tallest unrestricted autocorrelation peak:
integer multiples of the actual period can produce taller peaks.
"""
import numpy as np


def repeat_period(samples,rate,lower,upper):
    x=np.asarray(samples,dtype=float).copy();x-=x.mean();n=len(x)
    size=1<<(2*n-1).bit_length()
    f=np.fft.rfft(x,size)
    cross=np.fft.irfft(f*f.conj(),size)[:n]
    s=np.r_[0,np.cumsum(x)];q=np.r_[0,np.cumsum(x*x)]
    k=np.arange(max(1,int(lower*rate)),min(n-2,int(upper*rate)))
    count=n-k
    left=s[n-k];right=s[n]-s[k]
    numerator=cross[k]-left*right/count
    power1=q[n-k]-left*left/count
    power2=q[n]-q[k]-right*right/count
    c=numerator/np.sqrt(np.maximum(power1*power2,1e-20))
    j=int(np.argmax(c));delta=0.
    if 0<j<len(c)-1:
        delta=.5*(c[j-1]-c[j+1])/(c[j-1]-2*c[j]+c[j+1])
    return dict(seconds=float((k[j]+delta)/rate),correlation=float(c[j]))


def match_reference(samples,reference,reference_rate,stretch,capture_rate=8000):
    """Best signed Pearson match; analog capture may invert signal polarity.

Zero-order-held reference represents the DAC. No analog response is modeled;
this tests time-scale hypotheses, not bit-exact analog fidelity.
"""
    n=int(len(reference)/reference_rate*stretch*capture_rate)
    x=np.asarray(samples,dtype=float).copy()
    if n>=len(x):raise ValueError('Capture window shorter than reference hypothesis')
    y=reference[np.minimum((np.arange(n)*reference_rate/(capture_rate*stretch)).astype(int),len(reference)-1)].astype(float)
    y-=y.mean();x-=x.mean()
    size=1<<(len(x)+n-2).bit_length()
    c=np.fft.irfft(np.fft.rfft(x,size)*np.fft.rfft(y[::-1],size),size)[n-1:len(x)]
    s=np.r_[0,np.cumsum(x)];q=np.r_[0,np.cumsum(x*x)]
    power=q[n:]-q[:-n]-(s[n:]-s[:-n])**2/n
    c/=np.sqrt(np.maximum(power,1e-12)*np.sum(y*y))
    k=int(np.argmax(abs(c)))
    return dict(correlation=float(c[k]),offset_seconds=k/capture_rate,stretch=stretch)
