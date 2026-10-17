import numpy as np
import pytest
from meterread.evaluation.real_attacks import attack_case,attack_seed
from meterread.evaluation.super_resolution import adapt_counter_crop


def source(label):
    return {'image':np.random.default_rng(37).integers(0,256,size=(65,237,3),dtype='uint8'),
            'truth':label,'source_id':'test:0001','dataset':'test','source_index':1}


@pytest.mark.parametrize('label',['00012','000856'])
def test_real_attack_baseline_matches_old_native_crop_resize_and_mask(label):
    original=source(label)
    case,native,frames=attack_case(original,'baseline',0,5)
    assert case['truth']==label and case['label_length']==len(label)
    np.testing.assert_array_equal(native[0],original['image'])
    for f in frames:np.testing.assert_array_equal(f,adapt_counter_crop(original['image'],label,(24,96)))
    assert all(f.shape==(24,96,3) for f in frames)


def test_real_attack_is_reproducible_and_single_frame_matches_burst_first():
    original=source('000856')
    a,na,fa=attack_case(original,'combined',4,5)
    b,nb,fb=attack_case(original,'combined',4,1)
    assert a['plan']==b['plan'];np.testing.assert_array_equal(fa[0],fb[0])
    assert not np.array_equal(na[0],original['image'])
    assert attack_seed('test:0001','combined')!=attack_seed('test:0002','combined')
    assert len({x.tobytes() for x in fa})>1
    with pytest.raises(ValueError):attack_case(original,'baseline',3)


def test_isolated_attack_has_only_requested_operation():
    case,_,_=attack_case(source('00012'),'motion_blur',3)
    assert [step['op'] for step in case['plan']['steps']]==['motion_blur']
