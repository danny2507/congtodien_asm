import numpy as np
import pytest
from meterread.evaluation.pilot import make_cases, representation, validate_calibration


def test_history_scenarios_share_crop_degradation_and_restoration_seed():
    cases=list(make_cases(100,1,[2],['clean','missing','wrong_digit','none'],{'image_hw':[32,128]}))
    for case in cases[1:]:
        assert case['truth']==cases[0]['truth']
        assert np.array_equal(case['clean'],cases[0]['clean'])
        assert np.array_equal(case['image'],cases[0]['image'])
        assert case['image_seed']==cases[0]['image_seed']


def test_calibration_rejects_k_and_checkpoint_mismatch():
    config={'data':{'n_int':5,'n_dec':1,'image_hw':[32,128]}}
    calibration={'representation':representation(config),'checkpoint_sha256':{'recognizer.pt':'abc'},
                 'k':4,'aggregation':'original_plus_k_v1'}
    validate_calibration(calibration,config,4,{'recognizer.pt':'abc'})
    with pytest.raises(ValueError,match='K=4'):
        validate_calibration(calibration,config,8,{'recognizer.pt':'abc'})
    with pytest.raises(ValueError,match='hash mismatch'):
        validate_calibration(calibration,config,4,{'recognizer.pt':'changed'})
