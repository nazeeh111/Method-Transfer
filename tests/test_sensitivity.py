import numpy as np
from mt.sensitivity import at_dose,MANY
from mt.budget import plan


def test_predictor_quota():
    toy=np.broadcast_to(np.arange(1,MANY+1)[:,None,None,None],(MANY,8,6,32))
    for model in ('gru','attention'):
        for h in [2048,4096,8192,16384,32768,65536]:
            n=plan(model,0,h)['extra']
            recovered=at_dose(toy,n)
            assert recovered.shape==(8,6,32)
            assert (recovered.sum((1,2))==192+n).all()
