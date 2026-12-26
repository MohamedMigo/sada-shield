"""Shared test-file pins and telephone channel simulation."""
import numpy as np

PINS=(
    "40d979a6239fc08951f387c671fb5fc46fffdc5df823ed1dbdb809bc75e26620",
    "318e95704f15e5050d5f3703172415c5e9d7f83495c3589590e8c4ca8b2628f6",
    "cca59df14be2fc8fd0f064dd7ad524878db5e976b03634db7833f0268e18a058",
)


def telephone_channel(audio):
    # Controlled telephone-like bandwidth plus 8-bit mu-law. No new speech.
    from scipy.signal import resample_poly, butter, sosfilt
    band=butter(4,[300,3400],fs=16000,btype="bandpass",output="sos")
    x=resample_poly(sosfilt(band,audio),1,2)
    y=np.sign(x)*np.log1p(255*np.minimum(1,np.abs(x)))/np.log(256)
    quantized=np.rint((y+1)*127.5)/127.5-1
    decoded=np.sign(quantized)*np.expm1(np.abs(quantized)*np.log(256))/255
    return np.clip(resample_poly(decoded,2,1)[:len(audio)],-1,1)
