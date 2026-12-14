from pathlib import Path
import sys
import numpy as np
import soundfile as sf
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from avescopio.audio import decode,windows,RATE,WINDOW

def test_tail_preserved_with_real_end_time():
    signal=np.ones(RATE*4,dtype='float32')
    frames=list(windows(signal))
    assert len(frames)==2
    assert frames[-1][0]==1.5 and frames[-1][1]==4
    assert frames[-1][2].shape==(WINDOW,)
    assert np.all(frames[-1][2][int(2.5*RATE):]==0)

def test_resampling_stereo_to_mono(tmp_path):
    rate=32000;time=np.arange(rate)/rate
    tone=np.sin(2*np.pi*1000*time).astype('float32')
    path=tmp_path/'tone.wav';sf.write(path,np.column_stack([tone,tone]),rate,subtype='FLOAT')
    result=decode(path)
    assert len(result)==RATE
    frequency=np.fft.rfftfreq(len(result),1/RATE)[np.abs(np.fft.rfft(result)).argmax()]
    assert frequency==1000

def test_duration_limit_before_read(tmp_path):
    path=tmp_path/'long.wav';sf.write(path,np.zeros(RATE*2),RATE)
    with pytest.raises(ValueError,match='excede'):decode(path,max_seconds=1)

def test_nonfinite_audio_rejected(tmp_path):
    path=tmp_path/'bad.wav';sf.write(path,np.array([0,np.nan,1],dtype='float32'),RATE,subtype='FLOAT')
    with pytest.raises(ValueError,match='inválidos'):decode(path)
